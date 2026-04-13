# ── Stage 1: build & train ───────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps for scikit-learn / numpy compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

COPY . .

# Bake the trained model into the image at build time
RUN python train.py


# ── Stage 2: lean runtime image ──────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Only copy what the running server needs
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin/uvicorn   /usr/local/bin/uvicorn
COPY --from=builder /build/app               ./app
COPY --from=builder /build/model.pkl         ./model.pkl

ENV MODEL_PATH=model.pkl
ENV PORT=8000

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
