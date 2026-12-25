"""Summarize independently run metrics without pooling participant logits across runs."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from participant_stats import read_predictions


def check_training_runs(paths):
    """Only pool independent fits of the same model and training protocol."""
    reference = None
    seeds = set()
    for path in paths:
        settings_path = path / "settings.json"
        if not settings_path.is_file():
            raise ValueError("Supply training runs, not checkpoint evaluations")
        settings = json.loads(settings_path.read_text())
        args = settings["args"]
        seed = args["seed"]
        protocol = (
            settings["config"],
            {
                k: args.get(k)
                for k in (
                    "mode",
                    "rank",
                    "batch_size",
                    "lr",
                    "weight_decay",
                    "epochs",
                    "patience",
                    "no_smote",
                )
            },
        )
        if reference is not None and protocol != reference:
            raise ValueError("Cannot combine different models or training settings")
        if seed in seeds:
            raise ValueError("Each training run must have a distinct training seed")
        reference = protocol
        seeds.add(seed)


def summarize(paths):
    if len(paths) < 2 or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Supply distinct run directories")
    results = []
    reference = None
    for path in paths:
        split = json.loads((path / "split.json").read_text())
        labels = read_predictions(path / "predictions.csv").label.to_dict()
        result = json.loads((path / "metrics.json").read_text())["test"]
        if set(split) != {"train", "validation", "test"} or not all(split.values()):
            raise ValueError("Expected nonempty train, validation and test partitions")
        ids = [pid for group in split.values() for pid in group]
        if len(set(ids)) != len(ids):
            raise ValueError("Each run must have disjoint participant partitions")
        if set(split["test"]) != set(labels) or result["n"] != len(labels):
            raise ValueError("Predictions and test split do not agree")
        current = (
            {key: sorted(split[key]) for key in ("train", "validation", "test")},
            labels,
        )
        if reference is not None and current != reference:
            raise ValueError(
                "Repeated runs require the same participant split and test labels"
            )
        reference = current
        results.append(result)
    check_training_runs(paths)
    stats = {}
    for metric in ["accuracy", "precision", "recall", "f1"]:
        if any(row[metric] is None for row in results):
            raise ValueError(f"Undefined {metric} in at least one run")
        values = [100 * row[metric] for row in results]
        stats[metric] = {"mean_pct": mean(values), "sd_pct": stdev(values)}
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    print(json.dumps(summarize(parser.parse_args().runs), indent=2))
