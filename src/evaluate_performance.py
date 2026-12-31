"""Evaluate saved labeled predictions at a fixed threshold, without retraining."""
import argparse
import json
from pathlib import Path

from sentinelml.performance import cohort_performance_report, compare_performance, performance_report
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
    parser.add_argument("--group-column", help="Report metrics by a non-sensitive categorical cohort column")
    parser.add_argument("--min-group-size", type=int, default=20, help="Suppress individual cohorts below this count")
    args = parser.parse_args(argv)
    if args.label_column == args.probability_column:
        parser.error("Label and probability columns must be distinct")
    if args.group_column is not None and (args.reference_csv is not None or args.group_column in (args.label_column, args.probability_column)):
        parser.error("--group-column requires a separate cohort column and cannot be combined with --reference-csv")
    try:
        if args.group_column is not None:
            table = read_drift_inputs(args.csv, dtype={args.group_column: str})
            if not {args.label_column, args.probability_column, args.group_column}.issubset(table.columns):
                raise ValueError("Input CSV must include label, probability, and cohort columns")
            report = cohort_performance_report(table[args.label_column].to_numpy(),
                table[args.probability_column].to_numpy(), table[args.group_column].to_numpy(),
                threshold=args.threshold, min_group_size=args.min_group_size)
        elif args.reference_csv is None:
            current = read_predictions(args.csv, args.label_column, args.probability_column)
            report = performance_report(*current, threshold=args.threshold)
        else:
            current = read_predictions(args.csv, args.label_column, args.probability_column)
            reference = read_predictions(args.reference_csv, args.label_column, args.probability_column)
            report = compare_performance(*reference, *current, threshold=args.threshold)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
