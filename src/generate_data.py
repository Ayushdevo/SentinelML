import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import make_classification


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def build_dataset(n_samples=None, config=None):
    dg = config.data_generation if config is not None else None
    if n_samples is None:
        n_samples = dg.n_samples if dg is not None else 10000
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 10:
        raise ValueError("n_samples must be an integer of at least 10")

    n_features = dg.n_features if dg is not None else 8
    n_informative = dg.n_informative if dg is not None else 6
    n_redundant = dg.n_redundant if dg is not None else 1
    n_clusters_per_class = dg.n_clusters_per_class if dg is not None else 2
    class_weights = list(dg.class_weights) if dg is not None else [0.72, 0.28]
    class_sep = dg.class_sep if dg is not None else 1.2
    random_state = dg.random_state if dg is not None else RANDOM_STATE
    target = config.training.target_column if config is not None else "churn"

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_clusters_per_class=n_clusters_per_class,
        weights=class_weights,
        class_sep=class_sep,
        random_state=random_state,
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


def create_production_data(reference, config=None):
    """
    Simulate a future production population where customer
    behaviour has changed.
    """

    if reference.empty:
        raise ValueError("Cannot simulate production data from an empty reference frame")
    dg = config.data_generation if config is not None else None
    sample_size = dg.production_sample_size if dg is not None else 2500
    replace = dg.sample_with_replacement if dg is not None else True
    prod_seed = dg.production_random_state if dg is not None else 100

    production = reference.sample(
        n=sample_size,
        replace=replace,
        random_state=prod_seed,
    ).copy()

    rng = np.random.default_rng(prod_seed)

    if config is not None:
        for name, spec in config.features.items():
            if name not in production.columns:
                continue
            shift = spec.shift
            if shift.kind == "additive_normal":
                production[name] += rng.normal(
                    loc=shift.loc, scale=shift.scale, size=len(production)
                )
            elif shift.kind == "multiplicative_normal":
                production[name] *= rng.normal(
                    loc=shift.loc, scale=shift.scale, size=len(production)
                )
            elif shift.kind == "additive_poisson":
                production[name] += rng.poisson(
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

    return production


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)

    dataset = build_dataset()

    reference = dataset.iloc[:7500].copy()
    production = create_production_data(dataset.iloc[7500:])

    reference.to_csv(DATA_DIR / "reference.csv", index=False)
    production.to_csv(DATA_DIR / "production.csv", index=False)

    print("SentinelML datasets generated.")
    print(f"Reference samples:  {len(reference)}")
    print(f"Production samples: {len(production)}")
    print(f"Churn rate: {reference['churn'].mean():.2%}")
