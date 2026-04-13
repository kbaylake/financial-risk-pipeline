"""Model inference logic — loads the trained artifact and exposes a predict function."""

import os
import numpy as np
import joblib
from app.schemas import BorrowerFeatures, RiskPrediction

MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")

LOAN_PURPOSE_MAP = {
    "mortgage": 0,
    "personal": 1,
    "auto": 2,
    "education": 3,
    "business": 4,
}

# Thresholds for converting probability to risk label
THRESHOLD_MEDIUM = 0.35
THRESHOLD_HIGH = 0.60


def _load_bundle():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}'. "
            "Run `python train.py` to train and save the model first."
        )
    return joblib.load(MODEL_PATH)


# Load once at import time (module-level singleton)
_bundle = _load_bundle()
_model = _bundle["model"]
_scaler = _bundle["scaler"]


def predict(features: BorrowerFeatures) -> RiskPrediction:
    purpose_enc = LOAN_PURPOSE_MAP[features.loan_purpose]
    X = np.array([[
        features.loan_amount,
        features.income,
        features.credit_score,
        features.employment_years,
        features.debt_to_income,
        purpose_enc,
    ]])
    X_scaled = _scaler.transform(X)

    # Probability of default (class 1)
    proba = float(_model.predict_proba(X_scaled)[0][1])

    # Confidence: how far the prediction is from the 0.5 decision boundary
    confidence = round(abs(proba - 0.5) * 2, 4)

    if proba < THRESHOLD_MEDIUM:
        label = "low"
    elif proba < THRESHOLD_HIGH:
        label = "medium"
    else:
        label = "high"

    return RiskPrediction(
        risk_label=label,
        default_probability=round(proba, 4),
        confidence=confidence,
    )
