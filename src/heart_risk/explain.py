from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from mlflow.pyfunc import PythonModel


OUTPUT_SPACE = "log_odds"
DECISION_THRESHOLD = 0.5


def explain(explainer: shap.TreeExplainer, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    explanation = explainer(features)
    return np.asarray(explanation.values), np.asarray(explanation.base_values)


def rank_features(values: np.ndarray) -> np.ndarray:
    """Rank absolute contributions, resolving ties in feature-column order."""
    return np.argsort(-np.abs(values), axis=-1, kind="stable")


@dataclass
class TreeShapModel(PythonModel):
    """Persist the fitted TreeExplainer through MLflow's PythonModel flavor."""

    explainer: shap.TreeExplainer

    def predict(self, model_input: pd.DataFrame) -> pd.DataFrame:
        values, base_values = explain(self.explainer, model_input)
        attributions = pd.DataFrame(values, columns=model_input.columns, index=model_input.index)
        return attributions.assign(base_value=base_values)
