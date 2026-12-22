import argparse
from numbers import Integral

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import make_classification
from src.artifacts import write_csv_atomic


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def build_dataset(n_samples=10000, *, seed=RANDOM_STATE):
    if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples < 10:
        raise ValueError("n_samples must be an integer of at least 10")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 through 4294967295")
    X, y = make_classification(
        n_samples=int(n_samples),
        n_features=8,
        n_informative=6,
        n_redundant=1,
        n_clusters_per_class=2,
        weights=[0.72, 0.28],
        class_sep=1.2,
        random_state=int(seed),
    )

    columns = [
        "tenure",
        "monthly_charges",
        "usage_hours",
        "support_calls",
        "late_payments",
        "contract_score",
        "engagement_score",
        "service_count",
    ]

    df = pd.DataFrame(X, columns=columns)

    # Convert synthetic features into more interpretable ranges.
    df["tenure"] = np.clip(
        36 + df["tenure"] * 15, 1, 72
    ).round(0)

    df["monthly_charges"] = np.clip(
        70 + df["monthly_charges"] * 20, 15, 160
    ).round(2)

    df["usage_hours"] = np.clip(
        45 + df["usage_hours"] * 12, 0, 100
    ).round(2)

    df["support_calls"] = np.clip(
        2 + df["support_calls"] * 1.5, 0, 10
    ).round(0)

    df["late_payments"] = np.clip(
        1 + df["late_payments"], 0, 8
    ).round(0)

    df["contract_score"] = np.clip(
        50 + df["contract_score"] * 15, 0, 100
    ).round(2)

    df["engagement_score"] = np.clip(
        60 + df["engagement_score"] * 15, 0, 100
    ).round(2)

    df["service_count"] = np.clip(
        3 + df["service_count"], 1, 8
    ).round(0)

    df["churn"] = y

    return df


def create_production_data(reference, *, n_samples=2500, seed=100):
    """
    Simulate a future production population where customer
    behaviour has changed.
    """

    if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples <= 0:
        raise ValueError("production n_samples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 through 4294967295")
    if reference.empty:
        raise ValueError("Cannot simulate production data from an empty reference frame")
    if not reference.columns.is_unique:
        raise ValueError("Production source columns must be unique")
    required = {"monthly_charges", "usage_hours", "support_calls", "engagement_score"}
    missing = sorted(required - set(reference.columns))
    if missing:
        raise ValueError(f"Production simulation is missing features: {', '.join(missing)}")
    # Every retained feature, not only the shifted subset, must remain usable.
    for feature in reference.columns:
        values = reference[feature]
        if (not pd.api.types.is_numeric_dtype(values.dtype)
                or pd.api.types.is_bool_dtype(values.dtype)
                or pd.api.types.is_complex_dtype(values.dtype)
                or not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all()):
            raise ValueError(f"Production source feature {feature} must be finite and real numeric")
    production = reference.sample(
        n=int(n_samples),
        replace=True,
        random_state=int(seed),
    ).reset_index(drop=True).copy()

    rng = np.random.default_rng(int(seed))
    # Nullable integer inputs are valid, but simulated deltas can be fractional.
    for feature in required:
        production[feature] = production[feature].astype(float)

    # Intentional distribution shifts.
    production["monthly_charges"] += rng.normal(
        loc=18,
        scale=7,
        size=len(production),
    )

    production["usage_hours"] *= rng.normal(
        loc=0.78,
        scale=0.08,
        size=len(production),
    )

    production["support_calls"] += rng.poisson(
        lam=1.2,
        size=len(production),
    )

    production["engagement_score"] -= rng.normal(
        loc=12,
        scale=5,
        size=len(production),
    )

    # Preserve meaningful physical ranges after applying the synthetic shifts.
    production["monthly_charges"] = production["monthly_charges"].clip(lower=0)
    production["usage_hours"] = production["usage_hours"].clip(lower=0)
    production["support_calls"] = production["support_calls"].clip(lower=0)
    production["engagement_score"] = production["engagement_score"].clip(0, 100)
    if not np.isfinite(production.to_numpy(dtype=float)).all():
        raise ValueError("Production simulation generated nonfinite observations")
    return production


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate synthetic monitoring demo inputs.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing reference and production CSV files")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--population", type=int, default=10000)
    parser.add_argument("--reference-size", type=int, default=7500)
    parser.add_argument("--production-size", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--production-seed", type=int, default=100)
    args = parser.parse_args(argv)
    if not args.overwrite and any((args.output_dir / name).exists()
                                  for name in ("reference.csv", "production.csv")):
        parser.error("Dataset output already exists; use --overwrite to replace it")
    if not 0 < args.reference_size < args.population:
        parser.error("--reference-size must be positive and smaller than --population")
    try:
        dataset = build_dataset(args.population, seed=args.seed)
        reference = dataset.iloc[:args.reference_size].copy()
        production = create_production_data(dataset.iloc[args.reference_size:],
                                            n_samples=args.production_size, seed=args.production_seed)
    except ValueError as exc:
        parser.error(str(exc))

    write_csv_atomic(args.output_dir / "reference.csv", reference)
    write_csv_atomic(args.output_dir / "production.csv", production)

    print("SentinelML datasets generated.")
    print(f"Reference samples:  {len(reference)}")
    print(f"Production samples: {len(production)}")
    print(f"Churn rate: {reference['churn'].mean():.2%}")


if __name__ == "__main__":
    main()
