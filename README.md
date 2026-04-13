# Financial Risk Pipeline

A production-grade loan default prediction microservice built with FastAPI and scikit-learn.
A Random Forest classifier trained on a synthetic but realistic lending dataset predicts
whether a borrower is likely to default, returning a risk label, probability, and confidence score.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Client / Website                          │
│          POST /predict  { loan_amount, income, … }              │
└────────────────────────────┬────────────────────────────────────┘
                             │  HTTP / JSON
┌────────────────────────────▼────────────────────────────────────┐
│                    FastAPI Application                           │
│                                                                  │
│   ┌──────────────┐    ┌──────────────┐    ┌─────────────────┐  │
│   │  /predict    │───▶│  Pydantic    │───▶│  Inference      │  │
│   │  POST route  │    │  validation  │    │  (model.py)     │  │
│   └──────────────┘    └──────────────┘    └────────┬────────┘  │
│                                                     │           │
│   ┌─────────────────────────────────────────────────▼────────┐ │
│   │          Model Bundle (model.pkl)                         │ │
│   │                                                           │ │
│   │   StandardScaler  →  RandomForestClassifier (300 trees)  │ │
│   │        ↑ trained with SMOTE-rebalanced dataset           │ │
│   └───────────────────────────────────────────────────────── ┘ │
└─────────────────────────────────────────────────────────────────┘

Training pipeline (train.py):
  Synthetic dataset (6 000 samples)
        │
        ▼
  Feature engineering + StandardScaler
        │
        ▼
  SMOTE  (fixes class imbalance ~18 % default rate)
        │
        ▼
  RandomForestClassifier (n_estimators=300, max_depth=12)
        │
        ▼
  model.pkl  (baked into Docker image at build time)
```

---

## Endpoint

### `POST /predict`

**Request body**

| Field              | Type    | Range         | Description                                     |
|--------------------|---------|---------------|-------------------------------------------------|
| `loan_amount`      | float   | 0 – 2 000 000 | Loan amount in USD                              |
| `income`           | float   | 0 – 1 000 000 | Annual income in USD                            |
| `credit_score`     | float   | 300 – 850     | FICO credit score                               |
| `employment_years` | float   | 0 – 50        | Years in current employment                     |
| `debt_to_income`   | float   | 0.0 – 1.0     | Total monthly debt ÷ gross monthly income       |
| `loan_purpose`     | string  | see below     | `mortgage` / `personal` / `auto` / `education` / `business` |

**Response**

| Field                 | Type   | Description                                          |
|-----------------------|--------|------------------------------------------------------|
| `risk_label`          | string | `low` (< 35 %), `medium` (35–60 %), `high` (> 60 %) |
| `default_probability` | float  | Calibrated probability of default (0–1)              |
| `confidence`          | float  | Distance from 0.5 decision boundary, mapped to 0–1   |

---

## Sample request

```bash
curl -X POST https://<your-railway-url>/predict \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amount": 25000,
    "income": 65000,
    "credit_score": 680,
    "employment_years": 4,
    "debt_to_income": 0.32,
    "loan_purpose": "personal"
  }'
```

**Sample response**

```json
{
  "risk_label": "medium",
  "default_probability": 0.4123,
  "confidence": 0.7531
}
```

---

## Local development

### Prerequisites
- Python 3.11+
- pip

### Setup

```bash
# 1. Clone the repo
git clone https://github.com/kbaylake/financial-risk-pipeline.git
cd financial-risk-pipeline

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (creates model.pkl)
python train.py

# 5. Start the API server
uvicorn app.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.  
Interactive docs at `http://localhost:8000/docs`.

---

## Docker

```bash
# Build (trains the model during the build)
docker build -t financial-risk-pipeline .

# Run
docker run -p 8000:8000 financial-risk-pipeline
```

---

## Railway deployment

1. Push this repo to GitHub (see below).
2. Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo**.
3. Select `kbaylake/financial-risk-pipeline`.
4. Railway auto-detects the `Dockerfile` and deploys.
5. Copy the generated Railway domain (e.g. `https://financial-risk-pipeline-production.up.railway.app`).
6. In your Next.js website repo, set the environment variable:
   ```
   NEXT_PUBLIC_RISK_API_URL=https://<your-railway-domain>
   ```

### Push to GitHub

```bash
# Create the repo at github.com/kbaylake/financial-risk-pipeline first, then:
git remote add origin https://github.com/kbaylake/financial-risk-pipeline.git
git push -u origin main
```

---

## Model details

| Parameter          | Value                        |
|--------------------|------------------------------|
| Algorithm          | Random Forest Classifier     |
| n_estimators       | 300                          |
| max_depth          | 12                           |
| Class imbalance    | SMOTE (k_neighbors=5)        |
| Training samples   | ~6 000 synthetic (post-SMOTE)|
| Features           | 6 (5 numeric + 1 categorical)|
| Risk thresholds    | low < 0.35 ≤ medium < 0.60 ≤ high |

---

## Tech stack

- **FastAPI** — async REST framework
- **scikit-learn** — Random Forest, StandardScaler
- **imbalanced-learn** — SMOTE oversampling
- **Pydantic v2** — request/response validation
- **Docker** — multi-stage build; model baked in at build time
- **Railway** — zero-config cloud deployment
