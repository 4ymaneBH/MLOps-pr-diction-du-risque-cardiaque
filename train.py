import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import mlflow
import mlflow.pyfunc
import mlflow.xgboost
import numpy as np
import shap
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from heart_risk.data import DATASET_PATH, FEATURES, TARGET, load_cleveland
from heart_risk.explain import DECISION_THRESHOLD, OUTPUT_SPACE, TreeShapModel, explain, rank_features
from heart_risk.tracking import DEMO_CSV, EXPERIMENT, MANIFEST, REFERENCE_CSV, REFERENCE_SHAP, configure_tracking

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SEED = 42
HELD_OUT_FRACTION = 0.4


def log_csv(frame, artifact: str) -> None:
    destination = Path(artifact)
    with TemporaryDirectory() as directory:
        local_path = Path(directory) / destination.name
        frame.to_csv(local_path, index=False)
        mlflow.log_artifact(str(local_path), artifact_path=destination.parent.as_posix())


def log_reference(holdout, values, base_values, probabilities) -> None:
    ranks = rank_features(values)
    importance = np.abs(values).mean(axis=0)
    ordered = rank_features(importance)
    mlflow.log_dict(
        {
            "features": FEATURES,
            "values": values.tolist(),
            "base_values": base_values.tolist(),
            "probabilities": probabilities.tolist(),
            "rankings": np.asarray(FEATURES)[ranks].tolist(),
            "global_importance": [
                {"feature": FEATURES[index], "mean_abs_shap": float(importance[index])}
                for index in ordered
            ],
        },
        REFERENCE_SHAP,
    )

    log_csv(holdout, REFERENCE_CSV)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(np.asarray(FEATURES)[ordered][::-1], importance[ordered][::-1], color="#28666e")
    ax.set(xlabel="Mean absolute SHAP value (log-odds)", title="Cleveland holdout feature importance")
    fig.tight_layout()
    try:
        mlflow.log_figure(fig, "reference/shap_importance.png")
    finally:
        plt.close(fig)


def train(data_path: Path = DATASET_PATH) -> str:
    dataset = load_cleveland(data_path)
    training, held_out = train_test_split(
        dataset, test_size=HELD_OUT_FRACTION, stratify=dataset[TARGET], random_state=SEED
    )
    holdout, demo = train_test_split(
        held_out, test_size=0.5, stratify=held_out[TARGET], random_state=SEED
    )
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        tree_method="hist",
        n_jobs=1,
        random_state=SEED,
    )
    model.fit(training[FEATURES], training[TARGET])
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw")
    features = holdout[FEATURES]
    probabilities = model.predict_proba(features)[:, 1]
    values, base_values = explain(explainer, features)
    actual = holdout[TARGET]

    configure_tracking()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_params({
            "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "seed": SEED,
            "training_rows": len(training),
            "holdout_rows": len(holdout),
            "demo_rows": len(demo),
            "n_estimators": model.n_estimators,
            "decision_threshold": DECISION_THRESHOLD,
            "shap_output": OUTPUT_SPACE,
            "tree_perturbation": "tree_path_dependent",
            **{name: value for name, value in model.get_xgb_params().items() if value is not None},
        })
        mlflow.log_metrics({
            "holdout_roc_auc": roc_auc_score(actual, probabilities),
            "holdout_accuracy": accuracy_score(actual, probabilities >= DECISION_THRESHOLD),
            "holdout_brier": brier_score_loss(actual, probabilities),
        })
        model_info = mlflow.xgboost.log_model(
            model,
            name="classifier",
            signature=infer_signature(features, model.predict(features)),
            pip_requirements=[f"{package}=={version(package)}" for package in ("mlflow", "xgboost", "pandas")],
        )
        # The native SHAP serializer cannot round-trip this TreeEnsemble (SHAP #2122).
        shap_model = TreeShapModel(explainer)
        explainer_info = mlflow.pyfunc.log_model(
            name="tree-explainer",
            python_model=shap_model,
            code_paths=[str(Path(__file__).resolve().parent / "src" / "heart_risk")],
            signature=infer_signature(features, shap_model.predict(features)),
            pip_requirements=[
                f"{package}=={version(package)}" for package in ("mlflow", "shap", "xgboost", "pandas")
            ],
        )
        log_reference(holdout, values, base_values, probabilities)
        log_csv(demo, DEMO_CSV)
        mlflow.log_dict({
            "features": FEATURES,
            "decision_threshold": DECISION_THRESHOLD,
            "shap_output": OUTPUT_SPACE,
            "model_uri": model_info.model_uri,
            "model_id": model_info.model_id,
            "explainer_uri": explainer_info.model_uri,
            "explainer_id": explainer_info.model_id,
        }, MANIFEST)
        mlflow.set_tag("bundle_ready", "true")
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and log a Cleveland model bundle.")
    parser.add_argument("--data", type=Path, default=DATASET_PATH)
    args = parser.parse_args()
    run_id = train(args.data)
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
