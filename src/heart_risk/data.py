from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator


class HeartFeatures(BaseModel):
    """The 13 attributes, using the original Cleveland column names and codes."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    age: int = Field(gt=0)
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: float = Field(gt=0)
    chol: float = Field(gt=0)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: float = Field(gt=0)
    exang: Literal[0, 1]
    oldpeak: float
    slope: Literal[1, 2, 3]
    ca: Literal[0, 1, 2, 3] | None
    thal: Literal[3, 6, 7] | None

    @field_validator("sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", mode="before")
    @classmethod
    def require_integer_code(cls, value):
        if value is not None and type(value) is not int:
            raise ValueError("expected an integer Cleveland code")
        return value

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()], columns=FEATURES, dtype="float64")


FEATURES = list(HeartFeatures.model_fields)
INTEGER_FEATURES = {"age", "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"}
TARGET = "target"
DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "processed.cleveland.data"


def load_cleveland(path: Path = DATASET_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path, header=None, na_values="?", dtype="float64")
    if frame.shape[1] != len(FEATURES) + 1 or frame.empty:
        raise ValueError("expected a nonempty Cleveland file with 13 features and a diagnosis")
    frame.columns = [*FEATURES, TARGET]
    if not frame[TARGET].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Cleveland diagnoses must be coded from 0 to 4")
    frame[TARGET] = frame[TARGET].gt(0).astype(int)
    validate_features(frame)
    return frame


def validate_features(frame: pd.DataFrame) -> None:
    for row_number, row in enumerate(frame[FEATURES].to_dict("records"), 1):
        for name, value in row.items():
            if pd.isna(value):
                row[name] = None
            elif name in INTEGER_FEATURES and float(value).is_integer():
                row[name] = int(value)
        try:
            HeartFeatures.model_validate(row)
        except ValueError as error:
            raise ValueError(f"Invalid Cleveland features at row {row_number}: {error}") from error
