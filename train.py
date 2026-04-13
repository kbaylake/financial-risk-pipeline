"""
Train a Random Forest loan-default classifier on a synthetic but realistic dataset.
Saves a bundle {model, scaler} to model.pkl.

Usage:
    python train.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
import joblib

RANDOM_STATE = 42
N_SAMPLES = 6000
MODEL_OUTPUT = "model.pkl"

np.random.seed(RANDOM_STATE)


def generate_loan_dataset(n: int = N_SAMPLES) -> pd.DataFrame:
    """
    Generate a synthetic but financially realistic loan dataset.

    Feature distributions are calibrated to approximate real-world lending data:
    - Credit scores: normal around 680 (US consumer average ~714)
    - Income: log-normal, median ~$54k
    - Loan amount: 0.5–5× annual income
    - Employment: exponential, capped at 40 years
    - Debt-to-income: beta(2,5) concentrated below 0.5
    - Loan purpose: categorical (mortgage/personal/auto/education/business)

    Default probability is a non-linear function of these features, producing
    a realistic ~18% overall default rate with significant class imbalance.
    """
    credit_scores = np.clip(np.random.normal(680, 85, n), 300, 850)
    incomes = np.random.lognormal(10.9, 0.55, n)          # median ~$55k
    loan_amounts = incomes * np.random.uniform(0.4, 5.5, n)
    emp_years = np.clip(np.random.exponential(5.5, n), 0, 40)
    dti = np.clip(np.random.beta(2, 5, n) * 0.85, 0, 0.85)
    purposes = np.random.choice([0, 1, 2, 3, 4], n)      # mortgage/personal/auto/education/business

    records = []
    for i in range(n):
        cs = credit_scores[i]
        inc = incomes[i]
        la = loan_amounts[i]
        ey = emp_years[i]
        d = dti[i]
        p = purposes[i]

        # Base default probability derived from feature interactions
        base = 0.08
        base -= (cs - 300) / 550 * 0.18        # better credit → less risk
        base += d * 0.35                         # higher DTI → more risk
        base += max(0, (3 - ey) / 3) * 0.12    # low employment → more risk
        base += max(0, (la / inc - 2) / 3) * 0.10  # high loan-to-income → more risk

        # Purpose adjustments
        if p == 1:   # personal
            base += 0.05
        elif p == 4: # business
            base += 0.09
        elif p == 0: # mortgage
            base -= 0.03

        base = float(np.clip(base, 0.02, 0.88))
        default = int(np.random.random() < base)

        records.append({
            "loan_amount": la,
            "income": inc,
            "credit_score": cs,
            "employment_years": ey,
            "debt_to_income": d,
            "loan_purpose": p,
            "default": default,
        })

    return pd.DataFrame(records)


def train():
    print("Generating synthetic loan dataset …")
    df = generate_loan_dataset()
    default_rate = df["default"].mean()
    print(f"  Samples: {len(df):,}  |  Default rate: {default_rate:.1%}")

    X = df.drop("default", axis=1).values
    y = df["default"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Apply SMOTE to rebalance training set
    print("Applying SMOTE to balance class distribution …")
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_resampled, y_resampled = smote.fit_resample(X_train_scaled, y_train)
    print(f"  Resampled training set: {len(X_resampled):,} samples (balanced)")

    # Train Random Forest
    print("Training Random Forest …")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_resampled, y_resampled)

    # Evaluate on held-out test set
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = model.predict(X_test_scaled)
    auc = roc_auc_score(y_test, y_proba)
    print(f"\nTest-set results:")
    print(f"  AUC-ROC : {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["no_default", "default"]))

    # Persist artifact
    bundle = {"model": model, "scaler": scaler}
    joblib.dump(bundle, MODEL_OUTPUT)
    print(f"Model bundle saved → {MODEL_OUTPUT}")


if __name__ == "__main__":
    train()
