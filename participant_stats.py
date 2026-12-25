"""Participant-level uncertainty and paired accuracy tests for held-out predictions."""

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest


def accuracy_interval(correct, n):
    """Two-sided 95% Clopper–Pearson interval, on the fraction scale."""
    ci = binomtest(correct, n).proportion_ci(confidence_level=0.95, method="exact")
    return [float(ci.low), float(ci.high)]


def read_predictions(path):
    table = pd.read_csv(
        path, dtype={"PTID": str}, usecols=["PTID", "label", "prediction"]
    )
    if table.empty or table.isna().any().any():
        raise ValueError("Expected one complete row per participant")
    ids = table["PTID"].str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Expected unique, nonempty participant IDs")
    if not table[["label", "prediction"]].isin([0, 1]).all().all():
        raise ValueError("Expected binary labels and predictions")
    return table.set_index(ids).sort_index()


def compare(first, second):
    """Exact two-sided McNemar test, using only discordant correctness pairs."""
    a, b = read_predictions(first), read_predictions(second)
    if not a.index.equals(b.index) or not a.label.eq(b.label).all():
        raise ValueError("Paired predictions require identical participants and labels")
    left, right = a.prediction.eq(a.label), b.prediction.eq(b.label)
    x, y = int((left & ~right).sum()), int((right & ~left).sum())
    return {
        "n": len(a),
        "first_only_correct": x,
        "second_only_correct": y,
        "accuracy_difference_pp": 100 * (x - y) / len(a),
        "mcnemar_exact_p": float(binomtest(x, x + y).pvalue) if x + y else 1.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    interval = commands.add_parser(
        "interval", help="Exact 95 percent interval for one accuracy"
    )
    interval.add_argument("correct", type=int)
    interval.add_argument("n", type=int)
    paired = commands.add_parser("paired", help="Compare two matched prediction files")
    paired.add_argument("first", type=Path)
    paired.add_argument("second", type=Path)
    args = parser.parse_args()
    if args.command == "interval":
        result = {"accuracy_ci95": accuracy_interval(args.correct, args.n)}
    else:
        result = compare(args.first, args.second)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
