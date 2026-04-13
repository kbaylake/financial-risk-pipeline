from pydantic import BaseModel, Field
from typing import Literal


LOAN_PURPOSE_OPTIONS = Literal["mortgage", "personal", "auto", "education", "business"]


class BorrowerFeatures(BaseModel):
    loan_amount: float = Field(..., gt=0, le=2_000_000, description="Loan amount in USD")
    income: float = Field(..., gt=0, le=1_000_000, description="Annual income in USD")
    credit_score: float = Field(..., ge=300, le=850, description="FICO credit score (300–850)")
    employment_years: float = Field(..., ge=0, le=50, description="Years in current employment")
    debt_to_income: float = Field(..., ge=0.0, le=1.0, description="Debt-to-income ratio (0–1)")
    loan_purpose: LOAN_PURPOSE_OPTIONS = Field(..., description="Purpose of the loan")

    model_config = {
        "json_schema_extra": {
            "example": {
                "loan_amount": 25000,
                "income": 65000,
                "credit_score": 680,
                "employment_years": 4,
                "debt_to_income": 0.32,
                "loan_purpose": "personal"
            }
        }
    }


class RiskPrediction(BaseModel):
    risk_label: Literal["low", "medium", "high"]
    default_probability: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
