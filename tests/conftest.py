import mlflow
import pytest

from train import train


@pytest.fixture(scope="session")
def training_run(tmp_path_factory):
    with pytest.MonkeyPatch.context() as environment:
        directory = tmp_path_factory.mktemp("tracking")
        environment.chdir(directory)
        environment.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(directory / 'test.db').as_posix()}")
        environment.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "true")
        environment.delenv("HEART_RISK_RUN_ID", raising=False)
        yield train()


@pytest.fixture(scope="session")
def reference(training_run):
    from heart_risk.tracking import REFERENCE_CSV, REFERENCE_SHAP, run_artifact

    csv = mlflow.artifacts.download_artifacts(artifact_uri=run_artifact(training_run, REFERENCE_CSV))
    return csv, mlflow.artifacts.load_dict(run_artifact(training_run, REFERENCE_SHAP))
