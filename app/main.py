from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import BorrowerFeatures, RiskPrediction
from app import model as model_module

app = FastAPI(
    title="Financial Risk Pipeline API",
    description=(
        "Production-grade loan default prediction service. "
        "Accepts borrower features and returns a risk label (low / medium / high), "
        "default probability, and confidence score."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", tags=["ops"])
def health_check():
    return {"status": "healthy", "model": "random_forest_v1"}


@app.post("/predict", response_model=RiskPrediction, tags=["inference"])
def predict_default_risk(features: BorrowerFeatures):
    """
    Predict loan default risk for a borrower.

    Returns:
    - **risk_label**: `low` (< 35% probability), `medium` (35–60%), or `high` (> 60%)
    - **default_probability**: calibrated probability of default (0–1)
    - **confidence**: how far the prediction is from the 50% decision boundary (0–1)
    """
    try:
        return model_module.predict(features)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")
