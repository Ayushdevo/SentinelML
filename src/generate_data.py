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


def build_dataset(n_samples=None, *, seed=None, config=None):
    dg = config.data_generation if config is not None else None
    if n_samples is None:
        n_samples = dg.n_samples if dg is not None else 10000
    if seed is None:
        seed = dg.random_state if dg is not None else RANDOM_STATE
    if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples < 10:
        raise ValueError("n_samples must be an integer of at least 10")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 through 4294967295")

    n_features = dg.n_features if dg is not None else 8
    n_informative = dg.n_informative if dg is not None else 6
    n_redundant = dg.n_redundant if dg is not None else 1
    n_clusters_per_class = dg.n_clusters_per_class if dg is not None else 2
    class_weights = list(dg.class_weights) if dg is not None else [0.72, 0.28]
    class_sep = dg.class_sep if dg is not None else 1.2
    target = config.training.target_column if config is not None else "churn"

    X, y = make_classification(
        n_samples=int(n_samples),
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_clusters_per_class=n_clusters_per_class,
        weights=class_weights,
        class_sep=class_sep,
        random_state=int(seed),
    )

    if config is not None and len(config.features) == n_features:
        columns = list(config.features.keys())
        df = pd.DataFrame(X, columns=columns)
        for name, spec in config.features.items():
            df[name] = np.clip(
                spec.base_mean + df[name] * spec.base_std,
                spec.min_value,
                spec.max_value,
            ).round(spec.round_digits)
        df[target] = y
        return df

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

    df[target] = y

    return df


def create_production_data(reference, *, n_samples=None, seed=None, config=None):
    """
    Simulate a future production population where customer
    behaviour has changed.
    """

    dg = config.data_generation if config is not None else None
    sample_size = (
        n_samples
        if n_samples is not None
        else (dg.production_sample_size if dg is not None else 2500)
    )
    prod_seed = (
        seed
        if seed is not None
        else (dg.production_random_state if dg is not None else 100)
    )
    replace = dg.sample_with_replacement if dg is not None else True

    if isinstance(sample_size, bool) or not isinstance(sample_size, Integral) or sample_size <= 0:
        raise ValueError("production n_samples must be a positive integer")
    if isinstance(prod_seed, bool) or not isinstance(prod_seed, Integral) or not 0 <= prod_seed < 2**32:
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
        n=int(sample_size),
        replace=replace,
        random_state=int(prod_seed),
    ).reset_index(drop=True).copy()

    rng = np.random.default_rng(int(prod_seed))
    # Nullable integer inputs are valid, but simulated deltas can be fractional.
    for feature in required:
        production[feature] = production[feature].astype(float)

    if config is not None:
        for name, spec in config.features.items():
            if name not in production.columns:
                continue
            shift = spec.shift
            if shift.kind == "additive_normal":
                production[name] = production[name].astype(float) + rng.normal(
                    loc=shift.loc, scale=shift.scale, size=len(production)
                )
            elif shift.kind == "multiplicative_normal":
                production[name] = production[name].astype(float) * rng.normal(
                    loc=shift.loc, scale=shift.scale, size=len(production)
                )
            elif shift.kind == "additive_poisson":
                production[name] = production[name].astype(float) + rng.poisson(
                    lam=shift.lam, size=len(production)
                )
        return production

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
