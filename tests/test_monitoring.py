import json
from pathlib import Path

import mlflow
import numpy as np

from heart_risk.data import FEATURES
from heart_risk.tracking import DEMO_CSV, load_bundle, run_artifact
from monitoring.drift_report import generate_report, population_stability_index, read_current, shap_drift


def test_psi_handles_constant_values_and_out_of_range_shift():
    baseline = np.zeros(40)
    assert population_stability_index(baseline, baseline) == 0
    assert population_stability_index(baseline, np.ones(40)) > 0.25
    assert population_stability_index(baseline, -np.ones(40)) > 0.25


def test_shap_alert_requires_a_large_enough_window():
    baseline = np.zeros((40, len(FEATURES)))
    shifted = baseline.copy()
    shifted[:, 0] = 1.0
    assert [row["feature"] for row in shap_drift(baseline, shifted) if row["alert"]] == [FEATURES[0]]
    assert not any(row["alert"] for row in shap_drift(baseline, shifted[:5]))


def test_monitoring_before_and_after_labels(training_run, tmp_path):
    bundle = load_bundle(training_run)
    path = mlflow.artifacts.download_artifacts(artifact_uri=run_artifact(training_run, DEMO_CSV))
    cohort = read_current(Path(path))
    shifted = cohort.loc[cohort["cp"].eq(4)]

    early = generate_report(bundle, shifted[FEATURES], tmp_path / "early", "demo")
    labeled = generate_report(bundle, shifted, tmp_path / "labeled", "demo")

    assert early["status"] == "evaluated"
    assert "cp" in early["alerts"]
    assert early["performance"]["current"] == {"labeled_rows": 0}
    assert early["evidently_report"] is None
    assert early["features"] == labeled["features"]
    assert labeled["performance"]["current"]["labeled_rows"] == len(shifted)
    assert 0 <= labeled["performance"]["current"]["roc_auc"] <= 1
    assert (tmp_path / "labeled" / "performance.html").stat().st_size > 0
    assert json.loads((tmp_path / "labeled" / "shap_drift.json").read_text())["explainer_id"] == bundle.explainer_id
