"""Check the aggregate public evidence without accessing student records."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATES = {"1e-5", "2e-5", "5e-5", "1e-4", "2e-4", "4e-4"}
MODES = {"full", "last4", "last2"}
SEEDS = {20261124, 20261125, 20261126}
EXPECTED_MEAN_TEST_F1 = {"full": 0.322903, "last4": 0.293187, "last2": 0.248759}


def read(relative):
    with (ROOT / relative).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify():
    tuning = read("results/tuning/tuning_only.csv")
    confirmation = read("results/confirmation/confirmation_runs.csv")
    curves = read("results/validation_curves.csv")
    targets = read("results/confirmation/targets.csv")
    provenance = json.loads((ROOT / "results/provenance.json").read_text(encoding="utf-8"))

    assert len(tuning) == 18 and len(confirmation) == 9
    assert {(r["mode"], r["learning_rate"]) for r in tuning} == {
        (m, rate) for m in MODES for rate in RATES}
    assert all(r["status"] == "transferred_verified" for r in tuning)
    assert sum(r["finite_loss_prediction_collapse"] == "true" for r in tuning) == 5
    assert {(r["mode"], int(r["seed"])) for r in confirmation} == {
        (m, seed) for m in MODES for seed in SEEDS}
    assert all(int(r["committed_updates"]) == 6050 for r in confirmation)
    for mode in MODES:
        scores = [float(r["test_macro_f1"]) for r in confirmation if r["mode"] == mode]
        assert math.isclose(sum(scores) / 3, EXPECTED_MEAN_TEST_F1[mode], abs_tol=5e-7)

    by_run = defaultdict(list)
    for row in curves:
        by_run[row["run_id"]].append(int(row["update"]))
        assert row["stage"] in {"tuning", "confirmation"}
        assert 0 <= float(row["macro_f1"]) <= 1
    assert len(by_run) == 27
    assert all(len(steps) == 65 and len(set(steps)) == 65 and max(steps) == 6050
               for steps in by_run.values())

    assert len(targets) == 36
    reaches = Counter((r["mode"], float(r["target"])) for r in targets
                      if r["status"] == "reached")
    assert {m: reaches[m, .2] for m in MODES} == {"full": 3, "last4": 3, "last2": 2}
    assert {m: reaches[m, .3] for m in MODES} == {"full": 3, "last4": 0, "last2": 0}
    assert all(reaches[m, target] == 0 for m in MODES for target in (.4, .5))

    baseline = json.loads((ROOT / "results/confirmation/majority_baseline.json").read_text(encoding="utf-8"))
    assert baseline["eligible_test_rows"] == 4853
    assert baseline["fixed_class_count"] == 14

    assert provenance["approved_data_manifest_sha256"] == (
        "91815252d97463050c6cf7e08f4ba91a9bb22527a7189100747f077addeea6bc")
    assert len(provenance["tuning_status_corrections"]) == 3
    return {"tuning_runs": 18, "confirmation_runs": 9, "validation_points": len(curves),
            "protected_test_rows_per_run": 4853, "finite_loss_collapses": 5,
            "corrected_tuning_statuses": 3}


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True))

