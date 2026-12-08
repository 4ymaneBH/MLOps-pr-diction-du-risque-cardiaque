import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import create_app
from heart_risk.data import FEATURES, INTEGER_FEATURES


def make_payload(row):
    return {
        name: None if pd.isna(row[name]) else int(row[name]) if name in INTEGER_FEATURES else float(row[name])
        for name in FEATURES
    }


def test_predict_matches_training_artifact(training_run, reference):
    csv, expected = reference
    holdout = pd.read_csv(csv)
    # Exercise both a complete sample and the missing-value path.
    cases = [0, holdout.loc[holdout[["ca", "thal"]].isna().any(axis=1)].index[0]]
    with TestClient(create_app()) as client:
        health = client.get("/health").json()
        assert health["run_id"] == training_run
        assert health["model_id"] != health["explainer_id"]
        for index in cases:
            response = client.post("/predict", json=make_payload(holdout.loc[index]))
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["run_id"] == training_run
            assert result["model_id"] == health["model_id"]
            assert result["explainer_id"] == health["explainer_id"]
            assert result["probability"] == pytest.approx(expected["probabilities"][index])
            assert result["prediction"] == int(result["probability"] >= result["decision_threshold"])
            assert result["shap_output"] == "log_odds"
            top = result["top_factors"]
            assert [factor["feature"] for factor in top] == expected["rankings"][index][:3]
            for factor in top:
                column = FEATURES.index(factor["feature"])
                assert factor["shap_value"] == pytest.approx(expected["values"][index][column], abs=1e-6)


def test_predict_rejects_unknown_feature_and_invalid_category(training_run, reference):
    csv, _ = reference
    payload = make_payload(pd.read_csv(csv).iloc[0])
    with TestClient(create_app(training_run)) as client:
        assert client.post("/predict", json={**payload, "thal": 5}).status_code == 422
        assert client.post("/predict", json={**payload, "sex": True}).status_code == 422
        assert client.post("/predict", json={**payload, "target": 0}).status_code == 422
