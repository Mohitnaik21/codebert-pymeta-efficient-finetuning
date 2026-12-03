"""Recalculate public descriptive summaries from safe aggregate CSVs."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ("full", "last4", "last2")
SEEDS = (20261124, 20261125, 20261126)


def rows(path):
    with (ROOT / path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def describe(values):
    return {"values": values, "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values)}


def summarize():
    runs = rows("results/confirmation/confirmation_runs.csv")
    targets = rows("results/confirmation/targets.csv")
    baseline = json.loads((ROOT / "results/confirmation/majority_baseline.json").read_text(encoding="utf-8"))
    by_mode = {}
    for mode in MODES:
        subset = sorted((r for r in runs if r["mode"] == mode), key=lambda r: int(r["seed"]))
        assert [int(r["seed"]) for r in subset] == list(SEEDS)
        by_mode[mode] = {
            "test_macro_f1": describe([float(r["test_macro_f1"]) for r in subset]),
            "test_accuracy": describe([float(r["test_accuracy"]) for r in subset]),
            "train_peak_allocated_gib": describe(
                [int(r["train_peak_allocated_bytes"]) / 1024 ** 3 for r in subset]),
            "compute_seconds_per_update": describe(
                [float(r["compute_seconds_per_update"]) for r in subset]),
            "committed_history_minutes": describe(
                [float(r["committed_history_seconds"]) / 60 for r in subset]),
            "trainable_parameters": int(subset[0]["trainable_parameters"]),
        }
    paired = {}
    for a, b in (("full", "last4"), ("full", "last2"), ("last4", "last2")):
        paired[f"{a}_minus_{b}"] = describe([
            by_mode[a]["test_macro_f1"]["values"][i] - by_mode[b]["test_macro_f1"]["values"][i]
            for i in range(3)
        ])
    reach = {}
    for target in ("0.2", "0.3", "0.4", "0.5"):
        reach[target] = {}
        for mode in MODES:
            subset = sorted((r for r in targets if r["mode"] == mode
                             and float(r["target"]) == float(target)),
                            key=lambda r: int(r["seed"]))
            assert len(subset) == 3
            reached = [float(r["operational_seconds"]) / 60 for r in subset
                       if r["status"] == "reached"]
            reach[target][mode] = {
                "reached_seeds": len(reached),
                "seed_outcomes": [{"seed": int(r["seed"]), "status": r["status"],
                                   "minutes": float(r["operational_seconds"]) / 60
                                   if r["status"] == "reached" else None}
                                  for r in subset],
                "median_minutes_among_reached_if_at_least_two":
                    statistics.median(reached) if len(reached) >= 2 else None,
            }
    return {"confirmation_only": by_mode, "paired_test_macro_f1": paired,
            "time_to_target": reach, "train_majority_baseline": baseline}


if __name__ == "__main__":
    output = ROOT / "results/public_summary.json"
    output.write_bytes((json.dumps(summarize(), indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(output)

