import os
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.pyfunc
import mlflow.xgboost
import shap
from xgboost import XGBClassifier

from heart_risk.data import FEATURES
from heart_risk.explain import OUTPUT_SPACE


EXPERIMENT = "cleveland-heart-risk"
MANIFEST = "bundle.json"
REFERENCE_CSV = "reference/holdout.csv"
REFERENCE_SHAP = "reference/explanations.json"
DEMO_CSV = "demo/cohort.csv"
STATE_DIR = Path(__file__).resolve().parents[2] / ".mlops"


@dataclass(frozen=True)
class ModelBundle:
    run_id: str
    model_id: str
    explainer_id: str
    decision_threshold: float
    model: XGBClassifier
    explainer: shap.TreeExplainer


def configure_tracking() -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        STATE_DIR.mkdir(exist_ok=True)
        uri = f"sqlite:///{(STATE_DIR / 'tracking.db').as_posix()}"
    mlflow.set_tracking_uri(uri)


def run_artifact(run_id: str, path: str) -> str:
    return f"runs:/{run_id}/{path}"


def load_bundle(run_id: str | None = None) -> ModelBundle:
    configure_tracking()
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise RuntimeError("No Cleveland training experiment found. Run `uv run python train.py`.")

    run_id = run_id or os.environ.get("HEART_RISK_RUN_ID")
    if run_id is None:
        runs = client.search_runs(
            [experiment.experiment_id],
            filter_string="attributes.status = 'FINISHED' AND tags.bundle_ready = 'true'",
            max_results=1,
            order_by=["attributes.start_time DESC", "attributes.run_id ASC"],
        )
        if not runs:
            raise RuntimeError("No completed model bundle found. Run `uv run python train.py`.")
        run_id = runs[0].info.run_id

    run = client.get_run(run_id)
    if (
        run.info.experiment_id != experiment.experiment_id
        or run.info.status != "FINISHED"
        or run.info.lifecycle_stage != "active"
        or run.data.tags.get("bundle_ready") != "true"
    ):
        raise ValueError(f"Run {run_id} is not a completed Cleveland model bundle")

    manifest = mlflow.artifacts.load_dict(run_artifact(run_id, MANIFEST))
    if manifest["features"] != FEATURES or manifest["shap_output"] != OUTPUT_SPACE:
        raise ValueError(f"Run {run_id} uses an incompatible explanation schema")
    model = mlflow.xgboost.load_model(manifest["model_uri"])
    explainer = mlflow.pyfunc.load_model(manifest["explainer_uri"]).unwrap_python_model().explainer
    return ModelBundle(
        run_id=run_id,
        model_id=manifest["model_id"],
        explainer_id=manifest["explainer_id"],
        decision_threshold=manifest["decision_threshold"],
        model=model,
        explainer=explainer,
    )
