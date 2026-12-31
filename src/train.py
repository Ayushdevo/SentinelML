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


def train(config=None):
    tr = config.training if config is not None else None
    xgb = tr.xgboost if tr is not None else None
    target = tr.target_column if tr is not None else TARGET
    min_rows = tr.min_rows if tr is not None else 10
    min_per_class = tr.min_examples_per_class if tr is not None else 2
    test_size = tr.test_size if tr is not None else 0.20
    stratify = tr.stratify if tr is not None else True
    split_seed = tr.random_state if tr is not None else 42
    save_joblib = tr.save_joblib if tr is not None else True
    save_json_booster = tr.save_json_booster if tr is not None else True
    save_metrics_report = tr.save_metrics_report if tr is not None else True
    enabled_metrics = (
        set(tr.enabled_metrics)
        if tr is not None
        else {"accuracy", "precision", "recall", "f1", "roc_auc"}
    )

    df = read_drift_inputs(DATA_PATH)
    if target not in df:
        raise ValueError(f"Training data is missing target column: {target}")
    if (not pd.api.types.is_numeric_dtype(df[target])
            or pd.api.types.is_bool_dtype(df[target]) or pd.api.types.is_complex_dtype(df[target])
            or df[target].isna().any() or set(df[target].unique()) != {0, 1}):
        raise ValueError("Training target must contain both binary classes without missing values")
    if df.empty or df.isna().any().any():
        raise ValueError("Training features must contain nonempty, complete data")
    if df[target].value_counts().min() < min_per_class or len(df) < min_rows:
        raise ValueError(
            f"Training requires at least {min_rows} rows and {min_per_class} examples per class"
        )

    X = df.drop(columns=[target])
    y = df[target]
    if X.shape[1] == 0 or not all(pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("Training features must be numeric and nonempty")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Training features must be finite")


    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y if stratify else None,
        random_state=split_seed,
    )

    if set(y_train.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise ValueError("Both training and evaluation splits must contain both binary classes")

    model = XGBClassifier(
        n_estimators=xgb.n_estimators if xgb is not None else 300,
        max_depth=xgb.max_depth if xgb is not None else 5,
        learning_rate=xgb.learning_rate if xgb is not None else 0.05,
        subsample=xgb.subsample if xgb is not None else 0.85,
        colsample_bytree=xgb.colsample_bytree if xgb is not None else 0.85,
        min_child_weight=xgb.min_child_weight if xgb is not None else 1.0,
        gamma=xgb.gamma if xgb is not None else 0.0,
        reg_alpha=xgb.reg_alpha if xgb is not None else 0.0,
        reg_lambda=xgb.reg_lambda if xgb is not None else 1.0,
        scale_pos_weight=xgb.scale_pos_weight if xgb is not None else 1.0,
        eval_metric=xgb.eval_metric if xgb is not None else "logloss",
        tree_method=xgb.tree_method if xgb is not None else "hist",
        max_bin=xgb.max_bin if xgb is not None else 256,
        n_jobs=xgb.n_jobs if xgb is not None else -1,
        random_state=xgb.random_state if xgb is not None else 42,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    all_metrics = {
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
    metrics = {k: v for k, v in all_metrics.items() if k in enabled_metrics}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=MODEL_DIR, prefix=".baseline-") as staging:
        checkpoint = Path(staging) / "baseline_model.joblib"
        booster = Path(staging) / "baseline_model.json"
        if save_joblib:
            joblib.dump(model, checkpoint)
        if save_json_booster:
            model.get_booster().save_model(booster)
        if save_json_booster:
            booster.replace(MODEL_DIR / booster.name)
        if save_joblib:
            checkpoint.replace(MODEL_DIR / checkpoint.name)
    if save_metrics_report:
        write_json_atomic(MODEL_DIR / "baseline_metrics.json", metrics)

    print("\nSentinelML baseline model trained\n")

    for metric, value in metrics.items():
        print(f"{metric:10s}: {value:.4f}")

    print("\nSaved → models/baseline_model.joblib")


if __name__ == "__main__":
    train()
