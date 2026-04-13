"""
Train an XGBoost loan-default classifier on the UCI German Credit dataset.
Saves {model, scaler, encoders, median_duration, feature_order} to model.pkl.

Feature mapping (API input → German Credit feature):
  loan_amount      → credit_amount          (direct, DM scale)
  debt_to_income   → installment_commitment  (0-1 → integer 1-4 bracket)
  employment_years → employment             (years → categorical ordinal bucket)
  credit_score     → checking_status        (300-850 → checking account status proxy)
                   → credit_history         (300-850 → repayment behaviour proxy)
  income           → savings_status         (USD income → savings account tier proxy)
  loan_purpose     → purpose                (direct categorical mapping)
  [derived]        → credit_to_income       (credit_amount / duration)

Usage:
    python train.py
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
from ucimlrepo import fetch_ucirepo
import joblib

RANDOM_STATE = 42
MODEL_OUTPUT = "model.pkl"

# Subset of German Credit features that map directly to API input fields
SELECTED_FEATURES = [
    "checking_status",        # → credit_score proxy (account health)
    "duration",               # → used only in derived feature
    "credit_history",         # → credit_score proxy (repayment behaviour)
    "purpose",                # → loan_purpose
    "credit_amount",          # → loan_amount
    "savings_status",         # → income proxy (savings tier)
    "employment",             # → employment_years
    "installment_commitment", # → debt_to_income
]

CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
]


def load_and_prepare():
    """Fetch UCI German Credit dataset and return (X, y) with remapped target."""
    print("Fetching UCI German Credit dataset (id=144) …")
    dataset = fetch_ucirepo(id=144)
    X = dataset.data.features.copy()
    y = dataset.data.targets.squeeze().copy()

    # Remap: 1 (good credit → no default) = 0, 2 (bad credit → default) = 1
    y = (y == 2).astype(int)

    default_rate = float(y.mean())
    print(f"  Samples: {len(X):,}  |  Default rate: {default_rate:.1%}")
    return X, y


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Select relevant columns and add derived credit-to-income ratio."""
    X = X[SELECTED_FEATURES].copy()
    # Derived feature: credit amount per month — approximates credit-to-income
    X["credit_to_income"] = X["credit_amount"] / X["duration"].replace(0, 1)
    return X


def encode_categoricals(X: pd.DataFrame, encoders: dict | None = None):
    """
    Label-encode all categorical columns.
    Fits new LabelEncoders when encoders=None; otherwise uses pre-fitted ones.
    Returns (encoded_df, encoders_dict).
    """
    X = X.copy()
    fit_mode = encoders is None
    if fit_mode:
        encoders = {}

    for col in CATEGORICAL_FEATURES:
        if col not in X.columns:
            continue
        if fit_mode:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            known = set(le.classes_)
            X[col] = X[col].astype(str).apply(
                lambda v: v if v in known else le.classes_[0]
            )
            X[col] = le.transform(X[col])

    return X, encoders


def _build_raw_row(
    checking: str,
    duration: float,
    history: str,
    purpose: str,
    credit_amount: float,
    savings: str,
    employment: str,
    installment: int,
) -> pd.DataFrame:
    """Construct a single raw feature row (before encoding / scaling)."""
    credit_to_income = credit_amount / max(duration, 1)
    return pd.DataFrame([{
        "checking_status":        checking,
        "duration":               duration,
        "credit_history":         history,
        "purpose":                purpose,
        "credit_amount":          credit_amount,
        "savings_status":         savings,
        "employment":             employment,
        "installment_commitment": installment,
        "credit_to_income":       credit_to_income,
    }])


def sanity_checks(model, scaler, encoders) -> None:
    """
    Two explicit sanity checks against known extreme profiles.

    HIGH RISK profile:
        no checking account, critical credit history, high credit amount,
        unemployed, maximum installment rate → must return probability > 0.60

    LOW RISK profile:
        healthy checking (≥200 DM), all credits paid duly, low credit amount,
        long employment (≥7 yr), minimal installment rate → must return probability < 0.35
    """
    print("\n── Sanity checks ───────────────────────────────────────────────────")

    def score_row(row_df: pd.DataFrame) -> float:
        row_enc, _ = encode_categoricals(row_df, encoders)
        return float(model.predict_proba(scaler.transform(row_enc.values))[0][1])

    # HIGH-RISK: no checking, critical history, large loan, no employment, max installment
    high_prob = score_row(_build_raw_row(
        checking="<0",
        duration=6,
        history="critical/other existing credit",
        purpose="business",
        credit_amount=15000,
        savings="no known savings",
        employment="unemployed",
        installment=4,
    ))
    high_ok = high_prob > 0.60
    print(f"  HIGH-RISK profile → prob={high_prob:.3f}  "
          f"{'✓ PASS' if high_ok else '✗ FAIL'}  (target: >0.60)")

    # LOW-RISK: healthy account, all paid, small loan, long employment, low installment
    low_prob = score_row(_build_raw_row(
        checking=">=200",
        duration=24,
        history="all paid",
        purpose="car",
        credit_amount=1500,
        savings=">=1000",
        employment=">=7",
        installment=1,
    ))
    low_ok = low_prob < 0.35
    print(f"  LOW-RISK profile  → prob={low_prob:.3f}  "
          f"{'✓ PASS' if low_ok else '✗ FAIL'}  (target: <0.35)")


def train() -> None:
    # ── Load data ──────────────────────────────────────────────────────────
    X_raw, y = load_and_prepare()

    # ── Feature engineering ────────────────────────────────────────────────
    X_eng = engineer_features(X_raw)
    median_duration = float(X_eng["duration"].median())
    print(f"  Median loan duration: {median_duration:.0f} months")

    # ── Encode categoricals ────────────────────────────────────────────────
    X_enc, encoders = encode_categoricals(X_eng)
    feature_order = list(X_enc.columns)
    print(f"  Features ({len(feature_order)}): {feature_order}")

    # ── Train / test split ─────────────────────────────────────────────────
    X_arr = X_enc.values
    y_arr = y.values
    X_train, X_test, y_train, y_test = train_test_split(
        X_arr, y_arr, test_size=0.2, random_state=RANDOM_STATE, stratify=y_arr
    )

    # ── Scale ──────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ── SMOTE oversampling ─────────────────────────────────────────────────
    print("\nApplying SMOTE to balance class distribution …")
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"  Resampled training set: {len(X_res):,} samples (balanced)")

    # ── XGBoost hyperparameters ────────────────────────────────────────────
    xgb_params = dict(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # ── Stratified 5-fold cross-validation (on SMOTE training data) ────────
    print("\nRunning 5-fold stratified cross-validation …")
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        XGBClassifier(**xgb_params),
        X_res, y_res,
        cv=cv_splitter,
        scoring="roc_auc",
    )
    print(f"  CV AUC-ROC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Calibrated classifier (sigmoid Platt scaling, internal 5-fold CV) ──
    print("\nFitting CalibratedClassifierCV (sigmoid, cv=5) …")
    model = CalibratedClassifierCV(
        XGBClassifier(**xgb_params), method="sigmoid", cv=5
    )
    model.fit(X_res, y_res)

    # ── Evaluation on held-out test set ────────────────────────────────────
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = model.predict(X_test_scaled)
    auc = roc_auc_score(y_test, y_proba)
    auc_flag = "✓ target met" if auc >= 0.72 else "✗ below 0.72 target"
    print(f"\nTest-set results:")
    print(f"  AUC-ROC : {auc:.4f}  ({auc_flag})")
    print(classification_report(y_test, y_pred, target_names=["no_default", "default"]))

    # ── Sanity checks ──────────────────────────────────────────────────────
    sanity_checks(model, scaler, encoders)

    # ── Persist artifact ───────────────────────────────────────────────────
    bundle = {
        "model":           model,
        "scaler":          scaler,
        "encoders":        encoders,
        "median_duration": median_duration,
        "feature_order":   feature_order,
    }
    joblib.dump(bundle, MODEL_OUTPUT)
    print(f"\nModel bundle saved → {MODEL_OUTPUT}")


if __name__ == "__main__":
    train()
