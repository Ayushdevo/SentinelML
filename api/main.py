from pathlib import Path
import json
import logging
from functools import lru_cache
from numbers import Real

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from src.config import load_config
from src.model_contracts import model_feature_order, positive_class_index


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_CONFIG = load_config()
API_CONFIG = APP_CONFIG.api
MODEL_PATH = PROJECT_ROOT / "models" / "baseline_model.joblib"
HEALTH_PATH = PROJECT_ROOT / "models" / "model_health_report.json"
METRICS_PATH = PROJECT_ROOT / "models" / "baseline_metrics.json"
BASELINE_METRIC_NAMES = {"accuracy", "precision", "recall", "f1", "roc_auc"}

app = FastAPI(
    title=API_CONFIG.title,
    description=API_CONFIG.description,
    version=API_CONFIG.version,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Baseline model is not available")
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        logger.exception("Unable to load the baseline model")
        raise HTTPException(status_code=503, detail="Baseline model is unreadable") from exc
    if not callable(getattr(model, "predict_proba", None)):
        raise HTTPException(status_code=503, detail="Baseline model does not support prediction")
    return model


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tenure: float
    monthly_charges: float
    usage_hours: float
    support_calls: float
    late_payments: float
    contract_score: float
    engagement_score: float
    service_count: float


class PredictionBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    predictions: list[PredictionRequest] = Field(
        min_length=API_CONFIG.min_batch_size,
        max_length=API_CONFIG.max_batch_size,
    )


@app.get("/")
def root():
    return {
        "service": "SentinelML",
        "status": "running",
    }


@app.get("/health")
def model_health():
    if not HEALTH_PATH.exists():
        raise HTTPException(status_code=503, detail="Model health report is not available")
    try:
        with open(HEALTH_PATH, "r", encoding="utf-8") as file:
            health = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=503, detail="Model health report is unreadable"
        ) from exc
    if not isinstance(health, dict):
        raise HTTPException(status_code=503, detail="Invalid model health report")

    return health


@app.get("/metrics")
def baseline_metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail="Baseline metrics are not available")
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            metrics = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=503, detail="Baseline metrics are unreadable"
        ) from exc

    if (
        not isinstance(metrics, dict)
        or set(metrics) != BASELINE_METRIC_NAMES
        or any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or not 0 <= value <= 1
            for value in metrics.values()
        )
    ):
        raise HTTPException(status_code=503, detail="Invalid baseline metrics report")
    return metrics


@app.get("/ready")
def readiness():
    missing = [str(path) for path in (MODEL_PATH, HEALTH_PATH) if not path.exists()]
    if missing:
        raise HTTPException(status_code=503, detail={"missing_artifacts": missing})
    try:
        with open(HEALTH_PATH, "r", encoding="utf-8") as file:
            report = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=503, detail="Model health report is unreadable"
        ) from exc
    if not isinstance(report, dict):
        raise HTTPException(status_code=503, detail="Invalid model health report")
    load_model()
    return {"status": "ready"}


@app.post("/predict")
def predict(data: PredictionRequest):
    return _predict_records([data])[0]


@app.post("/predict/batch")
def predict_batch(data: PredictionBatchRequest):
    return {"predictions": _predict_records(data.predictions)}


def _predict_records(records: list[PredictionRequest]):
    model = load_model()

    input_df = pd.DataFrame([record.model_dump() for record in records])
    try:
        input_df = input_df[model_feature_order(model, input_df.columns)]
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Predictors may expose class probabilities in a nonstandard order.
    try:
        positive_index = positive_class_index(model)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        probabilities = np.asarray(model.predict_proba(input_df), dtype=float)
    except Exception as exc:
        logger.exception("Model prediction failed")
        raise HTTPException(status_code=503, detail="Model prediction failed") from exc
    if (
        probabilities.shape != (len(records), 2)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            rtol=0,
            atol=API_CONFIG.probability_tolerance,
        )
    ):
        raise HTTPException(
            status_code=503, detail="Model returned invalid probabilities"
        )
    results = []
    for probability in probabilities[:, positive_index]:
        probability = float(probability)
        prediction = int(probability >= API_CONFIG.decision_threshold)
        uncertainty = float(1 - abs(probability - 0.5) * 2)
        results.append(
            {
                "prediction": prediction,
                "churn_probability": round(probability, 4),
                "uncertainty": round(uncertainty, 4),
                "prediction_risk": (
                    "HIGH_UNCERTAINTY"
                    if uncertainty >= API_CONFIG.high_uncertainty_threshold
                    else "NORMAL"
                ),
            }
        )
    return results
