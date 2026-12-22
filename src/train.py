from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from src.drift_detector import read_drift_inputs

from src.artifacts import write_json_atomic


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "reference.csv"
MODEL_DIR = PROJECT_ROOT / "models"

TARGET = "churn"


def XGBClassifier(**kwargs):
    """Load the training dependency only when fitting is required."""
    from xgboost import XGBClassifier as classifier
    return classifier(**kwargs)


def train():
    df = read_drift_inputs(DATA_PATH)
    if TARGET not in df:
        raise ValueError(f"Training data is missing target column: {TARGET}")
    if (not pd.api.types.is_numeric_dtype(df[TARGET])
            or pd.api.types.is_bool_dtype(df[TARGET]) or pd.api.types.is_complex_dtype(df[TARGET])
            or df[TARGET].isna().any() or set(df[TARGET].unique()) != {0, 1}):
        raise ValueError("Training target must contain both binary classes without missing values")
    if df.empty or df.isna().any().any():
        raise ValueError("Training features must contain nonempty, complete data")
    if df[TARGET].value_counts().min() < 2 or len(df) < 10:
        raise ValueError("Training requires at least 10 rows and two examples per class")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    if X.shape[1] == 0 or not all(pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("Training features must be numeric and nonempty")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Training features must be finite")


    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    if set(y_train.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise ValueError("Both training and evaluation splits must contain both binary classes")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=MODEL_DIR, prefix=".baseline-") as staging:
        checkpoint = Path(staging) / "baseline_model.joblib"
        booster = Path(staging) / "baseline_model.json"
        joblib.dump(model, checkpoint)
        model.get_booster().save_model(booster)
        booster.replace(MODEL_DIR / booster.name)
        checkpoint.replace(MODEL_DIR / checkpoint.name)
    write_json_atomic(MODEL_DIR / "baseline_metrics.json", metrics)

    print("\nSentinelML baseline model trained\n")

    for metric, value in metrics.items():
        print(f"{metric:10s}: {value:.4f}")

    print("\nSaved → models/baseline_model.joblib")


if __name__ == "__main__":
    train()
