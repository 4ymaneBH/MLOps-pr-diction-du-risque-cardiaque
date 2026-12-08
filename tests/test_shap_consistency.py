import numpy as np
import pandas as pd
from scipy.special import expit

from heart_risk.data import FEATURES
from heart_risk.explain import explain, rank_features
from heart_risk.tracking import load_bundle


def test_loaded_explainer_preserves_shap_values_and_rankings(training_run, reference):
    csv, expected = reference
    features = pd.read_csv(csv)[FEATURES]
    bundle = load_bundle(training_run)
    values, base_values = explain(bundle.explainer, features)
    probabilities = bundle.model.predict_proba(features)[:, 1]

    assert expected["features"] == FEATURES
    np.testing.assert_allclose(values, expected["values"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(base_values, expected["base_values"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(probabilities, expected["probabilities"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(expit(base_values + values.sum(axis=1)), probabilities, atol=1e-6)

    actual_rankings = np.asarray(FEATURES)[rank_features(values)]
    np.testing.assert_array_equal(actual_rankings, expected["rankings"])
    # Independently verify that the saved ranking really orders the attributions by |SHAP|.
    absolute = np.take_along_axis(np.abs(values), rank_features(values), axis=1)
    assert (np.diff(absolute, axis=1) <= 0).all()
    global_names = np.asarray(FEATURES)[rank_features(np.abs(values).mean(axis=0))]
    np.testing.assert_array_equal(global_names, [row["feature"] for row in expected["global_importance"]])


def test_equal_magnitudes_keep_feature_order():
    np.testing.assert_array_equal(rank_features(np.array([0.0, -2.0, 2.0, 1.0])), [1, 2, 3, 0])
