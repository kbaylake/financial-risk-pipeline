"""
Model inference logic.

Loads the trained artifact and maps the 6 API input fields to the
German Credit feature space used during training.

Feature mapping (API input → German Credit):
  loan_amount      → credit_amount          (direct)
  credit_score     → checking_status        (300-850 → categorical bucket)
                   → credit_history         (300-850 → categorical bucket)
  income           → savings_status         (USD income → savings tier proxy)
  employment_years → employment             (years → categorical bucket)
  debt_to_income   → installment_commitment (0-1 → integer 1-4)
  loan_purpose     → purpose                (categorical mapping)
  [derived]        → credit_to_income       (credit_amount / median_duration)
"""

import os
import numpy as np
import pandas as pd
import joblib
from app.schemas import BorrowerFeatures, RiskPrediction

MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")

THRESHOLD_MEDIUM = 0.35
THRESHOLD_HIGH   = 0.60

# loan_purpose (API) → German Credit 'purpose' category
LOAN_PURPOSE_TO_GERMAN: dict[str, str] = {
    "mortgage":  "furniture/equipment",   # closest to housing / domestic
    "personal":  "radio/tv",
    "auto":      "car",
    "education": "education",
    "business":  "business",
}


# ── Category mapping helpers ───────────────────────────────────────────────

def _credit_score_to_checking(cs: float) -> str:
    """Map credit score (300-850) to German Credit checking_status bucket."""
    if cs >= 750:
        return ">=200"
    elif cs >= 600:
        return "0<=X<200"
    elif cs >= 450:
        return "<0"
    else:
        return "<0"


def _credit_score_to_history(cs: float) -> str:
    """Map credit score (300-850) to German Credit credit_history bucket."""
    if cs >= 780:
        return "all paid"
    elif cs >= 680:
        return "existing paid"
    elif cs >= 580:
        return "delayed previously"
    else:
        return "critical/other existing credit"


def _income_to_savings(income: float) -> str:
    """
    Map USD annual income to German Credit savings_status tier.
    Higher income implies larger savings capacity.
    """
    if income >= 150_000:
        return ">=1000"
    elif income >= 75_000:
        return "500<=X<1000"
    elif income >= 45_000:
        return "100<=X<500"
    elif income >= 25_000:
        return "<100"
    else:
        return "no known savings"


def _years_to_employment(years: float) -> str:
    """Map employment years (float) to German Credit employment bucket."""
    if years == 0:
        return "unemployed"
    elif years < 1:
        return "<1"
    elif years < 4:
        return "1<=X<4"
    elif years < 7:
        return "4<=X<7"
    else:
        return ">=7"


def _dti_to_installment(dti: float) -> int:
    """Map debt-to-income ratio (0–1) to German Credit installment_commitment (1–4)."""
    if dti <= 0.15:
        return 1
    elif dti <= 0.35:
        return 2
    elif dti <= 0.55:
        return 3
    else:
        return 4


def _encode_category(encoders: dict, col: str, value: str) -> int:
    """Encode a category, falling back to class index 0 for unseen values."""
    le = encoders[col]
    if value in set(le.classes_):
        return int(le.transform([value])[0])
    return 0


# ── Bundle loading ─────────────────────────────────────────────────────────

def _load_bundle():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}'. "
            "Run `python train.py` to train and save the model first."
        )
    return joblib.load(MODEL_PATH)


# Module-level singleton — loaded once at import time
_bundle          = _load_bundle()
_model           = _bundle["model"]
_scaler          = _bundle["scaler"]
_encoders        = _bundle["encoders"]
_median_duration = _bundle["median_duration"]
_feature_order   = _bundle["feature_order"]


# ── Prediction ─────────────────────────────────────────────────────────────

def predict(features: BorrowerFeatures) -> RiskPrediction:
    """
    Map API inputs to German Credit features, scale, and return a RiskPrediction.
    """
    # Derived values
    duration      = _median_duration
    credit_amount = features.loan_amount
    credit_to_income = credit_amount / max(duration, 1)

    # Categorical encodings
    checking_enc  = _encode_category(_encoders, "checking_status",
                                     _credit_score_to_checking(features.credit_score))
    history_enc   = _encode_category(_encoders, "credit_history",
                                     _credit_score_to_history(features.credit_score))
    savings_enc   = _encode_category(_encoders, "savings_status",
                                     _income_to_savings(features.income))
    employment_enc = _encode_category(_encoders, "employment",
                                      _years_to_employment(features.employment_years))
    purpose_str   = LOAN_PURPOSE_TO_GERMAN.get(features.loan_purpose, "radio/tv")
    purpose_enc   = _encode_category(_encoders, "purpose", purpose_str)
    installment   = _dti_to_installment(features.debt_to_income)

    # Build feature vector — order must match feature_order from training
    # ['checking_status', 'duration', 'credit_history', 'purpose', 'credit_amount',
    #  'savings_status', 'employment', 'installment_commitment', 'credit_to_income']
    row = {
        "checking_status":        checking_enc,
        "duration":               duration,
        "credit_history":         history_enc,
        "purpose":                purpose_enc,
        "credit_amount":          credit_amount,
        "savings_status":         savings_enc,
        "employment":             employment_enc,
        "installment_commitment": installment,
        "credit_to_income":       credit_to_income,
    }
    X = np.array([[row[f] for f in _feature_order]], dtype=float)
    X_scaled = _scaler.transform(X)

    proba      = float(_model.predict_proba(X_scaled)[0][1])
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
