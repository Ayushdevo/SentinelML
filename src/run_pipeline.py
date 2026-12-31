"""End-to-end SentinelML monitoring pipeline with centralized configuration support."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from src.anomaly_detector import analyze_production
from src.artifacts import write_json_atomic
from src.config import SentinelMLConfig, load_config
from src.drift_detector import detect_drift
from src.generate_data import build_dataset, create_production_data
from src.retraining_engine import calculate_health
from src.root_cause import analyze_root_causes
from src.train import train
from src.artifacts import write_csv_atomic


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the SentinelML monitoring pipeline.")
    parser.add_argument("--config", type=Path, help="Optional JSON/YAML/TOML config file path.")
    parser.add_argument("--profile", help="Optional built-in profile name.")
    parser.add_argument("--dry-run", action="store_true", help="Print active config plan and exit.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    config: SentinelMLConfig = load_config(config_path=args.config, profile=args.profile)

    print("\n" + "=" * 60)
    print(f"SENTINELML — MONITORING PIPELINE (profile: {config.profile})")
    print("=" * 60)

    project_root = Path(__file__).resolve().parents[1]
    reference_path = config.paths.resolve("reference_csv", root=project_root)
    production_path = config.paths.resolve("production_csv", root=project_root)
    model_path = config.paths.resolve("baseline_model_joblib", root=project_root)
    manifest_path = config.paths.resolve("pipeline_manifest_json", root=project_root)

    if args.dry_run or config.pipeline.dry_run:
        print(f"Dry run active for profile={config.profile!r}")
        print(f"  Reference : {reference_path}")
        print(f"  Production: {production_path}")
        print(f"  Model     : {model_path}")
        return

    if reference_path.exists() != production_path.exists():
        raise FileNotFoundError(
            "Only one dataset exists; restore its matching dataset or remove both to regenerate"
        )

    executed_stages = []

    if not reference_path.exists() and config.pipeline.auto_generate_data:
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        dataset = build_dataset(n_samples=config.data_generation.n_samples, config=config)
        split = config.data_generation.train_split_rows
        reference = dataset.iloc[:split].copy()
        production = create_production_data(dataset.iloc[split:], config=config)
        write_csv_atomic(reference_path, reference)
        write_csv_atomic(production_path, production)
        executed_stages.append("generate_data")
        print("Datasets generated.")

    if not model_path.exists() and config.pipeline.auto_train_model:
        print("\n[setup] Training baseline model...")
        train(config=config)
        executed_stages.append("train")

    if not config.pipeline.skip_drift and config.drift.enabled:
        print("\n[1/4] Detecting drift...")
        detect_drift(config=config)
        executed_stages.append("drift")

    if not config.pipeline.skip_anomaly and config.anomaly.enabled:
        print("\n[2/4] Detecting anomalies...")
        analyze_production(config=config)
        executed_stages.append("anomaly")

    if not config.pipeline.skip_explainability and config.explainability.enabled:
        print("\n[3/4] Running SHAP analysis...")
        analyze_root_causes(config=config)
        executed_stages.append("explainability")

    if not config.pipeline.skip_health:
        print("\n[4/4] Calculating model health...")
        calculate_health(config=config)
        executed_stages.append("health")

    if config.pipeline.save_run_manifest:
        write_json_atomic(
            manifest_path,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "profile": config.profile,
                "schema_version": config.schema_version,
                "executed_stages": executed_stages,
            },
        )

    print("\n" + "=" * 60)
    print("SENTINELML PIPELINE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
