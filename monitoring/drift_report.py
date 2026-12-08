import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from heart_risk.data import FEATURES, TARGET, validate_features
from heart_risk.explain import OUTPUT_SPACE, explain
from heart_risk.tracking import DEMO_CSV, REFERENCE_CSV, REFERENCE_SHAP, ModelBundle, load_bundle, run_artifact


PSI_THRESHOLD = 0.25
KS_ALPHA = 0.05
MIN_WINDOW_ROWS = 20


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    quantiles = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    # Separate observations outside the reference range, including for a constant feature.
    edges = np.r_[-np.inf, quantiles, np.nextafter(quantiles[-1], np.inf), np.inf]
    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]
    # A half-observation per bin avoids infinite PSI from empty bins at small sample sizes.
    ref_share = (ref_counts + 0.5) / (ref_counts.sum() + 0.5 * len(ref_counts))
    cur_share = (cur_counts + 0.5) / (cur_counts.sum() + 0.5 * len(cur_counts))
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def shap_drift(reference: np.ndarray, current: np.ndarray) -> list[dict]:
    results = []
    for index, feature in enumerate(FEATURES):
        before, after = reference[:, index], current[:, index]
        ks = ks_2samp(before, after)
        results.append({
            "feature": feature,
            "psi": population_stability_index(before, after),
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "reference_mean_abs_shap": float(np.abs(before).mean()),
            "current_mean_abs_shap": float(np.abs(after).mean()),
        })

    # Holm correction is valid when feature tests are dependent.
    max_adjusted_p = 0.0
    enough_rows = min(len(reference), len(current)) >= MIN_WINDOW_ROWS
    for index, result in enumerate(sorted(results, key=lambda item: item["ks_pvalue"])):
        max_adjusted_p = max(max_adjusted_p, min(1.0, (len(results) - index) * result["ks_pvalue"]))
        result["ks_pvalue_holm"] = max_adjusted_p
        result["alert"] = bool(enough_rows and result["psi"] >= PSI_THRESHOLD and max_adjusted_p < KS_ALPHA)
    return sorted(results, key=lambda item: item["psi"], reverse=True)


def read_current(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, na_values="?", dtype="float64")
    if frame.empty or set(frame.columns) not in (set(FEATURES), {*FEATURES, TARGET}):
        raise ValueError("current CSV needs the 13 Cleveland feature columns and optional target")
    if TARGET in frame and not frame[TARGET].dropna().isin([0, 1]).all():
        raise ValueError("current CSV target, when present, must be 0 or 1")
    validate_features(frame)
    return frame


def labeled_predictions(frame: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> pd.DataFrame:
    if TARGET not in frame:
        return pd.DataFrame(columns=[TARGET, "probability", "prediction"])
    results = pd.DataFrame({
        TARGET: frame[TARGET].to_numpy(),
        "probability": probabilities,
        "prediction": (probabilities >= threshold).astype(int),
    }).dropna(subset=[TARGET])
    return results.astype({TARGET: int})


def performance(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"labeled_rows": 0}
    return {
        "labeled_rows": len(frame),
        "accuracy": accuracy_score(frame[TARGET], frame["prediction"]),
        "brier": brier_score_loss(frame[TARGET], frame["probability"], pos_label=1),
        "roc_auc": roc_auc_score(frame[TARGET], frame["probability"]) if frame[TARGET].nunique() == 2 else None,
    }


def write_evidently(reference: pd.DataFrame, current: pd.DataFrame, path: Path) -> bool:
    if current[TARGET].nunique() < 2:
        return False
    definition = DataDefinition(classification=[BinaryClassification(
        target=TARGET, prediction_labels="prediction", prediction_probas="probability", pos_label=1,
    )])
    snapshot = Report([ClassificationPreset()]).run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )
    snapshot.save_html(str(path))
    return True


def generate_report(bundle: ModelBundle, current: pd.DataFrame, output_dir: Path, window: str) -> dict:
    reference_path = mlflow.artifacts.download_artifacts(artifact_uri=run_artifact(bundle.run_id, REFERENCE_CSV))
    reference = pd.read_csv(reference_path)
    baseline = mlflow.artifacts.load_dict(run_artifact(bundle.run_id, REFERENCE_SHAP))
    current_features = current[FEATURES]
    values, _ = explain(bundle.explainer, current_features)
    probabilities = bundle.model.predict_proba(current_features)[:, 1]
    features = shap_drift(np.asarray(baseline["values"]), values)
    ref_labeled = labeled_predictions(reference, np.asarray(baseline["probabilities"]), bundle.decision_threshold)
    cur_labeled = labeled_predictions(current, probabilities, bundle.decision_threshold)

    output_dir.mkdir(parents=True, exist_ok=True)
    performance_path = output_dir / "performance.html"
    has_html = write_evidently(ref_labeled, cur_labeled, performance_path)
    if not has_html:
        performance_path.unlink(missing_ok=True)
    report = {
        "run_id": bundle.run_id,
        "model_id": bundle.model_id,
        "explainer_id": bundle.explainer_id,
        "shap_output": OUTPUT_SPACE,
        "window": window,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "status": "insufficient_sample" if min(len(reference), len(current)) < MIN_WINDOW_ROWS else "evaluated",
        "thresholds": {"psi": PSI_THRESHOLD, "ks_alpha_holm": KS_ALPHA, "min_window_rows": MIN_WINDOW_ROWS},
        "alerts": [feature["feature"] for feature in features if feature["alert"]],
        "features": features,
        "performance": {"reference": performance(ref_labeled), "current": performance(cur_labeled)},
        "evidently_report": performance_path.name if has_html else None,
    }
    with (output_dir / "shap_drift.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a Cleveland data window with the logged SHAP reference.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--current", type=Path, help="CSV containing the 13 feature columns and optional target")
    source.add_argument("--demo", action="store_true", help="Use a disjoint Cleveland cohort enriched for cp=4")
    parser.add_argument("--with-demo-labels", action="store_true", help="Reveal the outcomes for the demo cohort")
    parser.add_argument("--run-id", help="MLflow training run to monitor")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.with_demo_labels and not args.demo:
        parser.error("--with-demo-labels requires --demo")

    bundle = load_bundle(args.run_id)
    if args.demo:
        path = mlflow.artifacts.download_artifacts(artifact_uri=run_artifact(bundle.run_id, DEMO_CSV))
        cohort = read_current(Path(path))
        current = cohort.loc[cohort["cp"].eq(4)]
        if current.empty:
            parser.error("the demo cohort contains no rows with cp=4")
        if not args.with_demo_labels:
            current = current[FEATURES]
        window = "cleveland_demo_cp4"
    else:
        current = read_current(args.current)
        window = "current_csv"
    report = generate_report(bundle, current, args.output_dir, window)
    print(f"Report: {args.output_dir / 'shap_drift.json'}")
    print(f"Window: {report['current_rows']} rows | {report['status']} | alerts: {', '.join(report['alerts']) or 'none'}")
    if report["evidently_report"]:
        print(f"Evidently: {args.output_dir / report['evidently_report']}")


if __name__ == "__main__":
    main()
