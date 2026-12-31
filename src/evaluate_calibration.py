"""Evaluate saved labeled probabilities, without loading or training a model."""
import argparse
import json
from pathlib import Path

from sentinelml.calibration import calibration_report
from src.drift_detector import read_drift_inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--label-column", default="churn")
    parser.add_argument("--probability-column", default="churn_probability")
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args(argv)
    if args.label_column == args.probability_column:
        parser.error("Label and probability columns must be distinct")
    try:
        table = read_drift_inputs(args.csv)
        if not {args.label_column, args.probability_column}.issubset(table.columns):
            raise ValueError("Input CSV must include the requested label and probability columns")
        report = calibration_report(table[args.label_column].to_numpy(),
                                    table[args.probability_column].to_numpy(), bins=args.bins)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
