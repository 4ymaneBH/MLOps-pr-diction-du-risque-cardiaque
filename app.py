from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from heart_risk.data import FEATURES, HeartFeatures
from heart_risk.explain import OUTPUT_SPACE, explain, rank_features
from heart_risk.tracking import ModelBundle, load_bundle


class BundleIdentity(BaseModel):
    run_id: str
    model_id: str
    explainer_id: str


class ShapFactor(BaseModel):
    feature: str
    shap_value: float


class Prediction(BundleIdentity):
    probability: float = Field(ge=0, le=1)
    prediction: Literal[0, 1]
    decision_threshold: float
    shap_output: Literal["log_odds"] = OUTPUT_SPACE
    base_value: float
    top_factors: list[ShapFactor] = Field(min_length=3, max_length=3)


def identity(bundle: ModelBundle) -> BundleIdentity:
    return BundleIdentity(
        run_id=bundle.run_id, model_id=bundle.model_id, explainer_id=bundle.explainer_id
    )


def create_app(run_id: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.bundle = load_bundle(run_id)
        yield

    application = FastAPI(
        title="Cleveland Heart Risk",
        description="Educational model for the UCI Cleveland dataset. For research and teaching only.",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=BundleIdentity)
    def health(request: Request) -> BundleIdentity:
        return identity(request.app.state.bundle)

    @application.post("/predict", response_model=Prediction)
    def predict(patient: HeartFeatures, request: Request) -> Prediction:
        bundle: ModelBundle = request.app.state.bundle
        frame = patient.as_frame()
        probability = float(bundle.model.predict_proba(frame)[0, 1])
        values, base_values = explain(bundle.explainer, frame)
        top_factors = [
            ShapFactor(feature=FEATURES[index], shap_value=float(values[0, index]))
            for index in rank_features(values[0])[:3]
        ]
        return Prediction(
            **identity(bundle).model_dump(),
            probability=probability,
            prediction=int(probability >= bundle.decision_threshold),
            decision_threshold=bundle.decision_threshold,
            base_value=float(base_values[0]),
            top_factors=top_factors,
        )

    return application


app = create_app()
