"""Evaluate saved labeled predictions at a fixed threshold, without retraining."""
import argparse
import json
from pathlib import Path

from sentinelml.performance import compare_performance, performance_report
from src.drift_detector import read_drift_inputs


def read_predictions(path, label_column, probability_column):
    table = read_drift_inputs(path)
    if not {label_column, probability_column}.issubset(table.columns):
        raise ValueError("Input CSV must include the requested label and probability columns")
    return table[label_column].to_numpy(), table[probability_column].to_numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--reference-csv", type=Path, help="Compare against a separately labeled reference window")
    parser.add_argument("--label-column", default="churn")
    parser.add_argument("--probability-column", default="churn_probability")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.label_column == args.probability_column:
        parser.error("Label and probability columns must be distinct")
    try:
        current = read_predictions(args.csv, args.label_column, args.probability_column)
        if args.reference_csv is None:
            report = performance_report(*current, threshold=args.threshold)
        else:
            reference = read_predictions(args.reference_csv, args.label_column, args.probability_column)
            report = compare_performance(*reference, *current, threshold=args.threshold)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
