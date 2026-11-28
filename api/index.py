"""HeartCare AI - prediction API (FastAPI on Vercel). No authentication."""
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_heart_disease_model.joblib"

# Same feature names and order the model was trained with.
NUMERIC = ["age", "blood_pressure", "cholesterol", "bmi", "physical_activity", "stress_level"]
CATEGORICAL = ["sex", "smoker", "diabetes", "family_history"]

app = FastAPI(title="HeartCare AI")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


class Patient(BaseModel):
    age: float = Field(gt=0, le=120)
    blood_pressure: float = Field(gt=0, le=300)
    cholesterol: float = Field(gt=0, le=700)
    bmi: float = Field(gt=0, le=80)
    physical_activity: float = Field(ge=0, le=100)
    stress_level: float = Field(ge=0, le=100)
    sex: Literal["Male", "Female"]
    smoker: Literal["Yes", "No"]
    diabetes: Literal["Yes", "No"]
    family_history: Literal["Yes", "No"]


@app.get("/api/health")
def health():
    get_model()
    return {"status": "ok"}


@app.post("/api/predict")
def predict(patient: Patient):
    row = patient.model_dump()
    df = pd.DataFrame([row], columns=NUMERIC + CATEGORICAL)
    model = get_model()
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    return {
        "prediction": prediction,
        "result": "HEART DISEASE: POSITIVE" if prediction == 1 else "HEART DISEASE: NEGATIVE",
        "probability": probability,
    }
