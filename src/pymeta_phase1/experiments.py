"""Locked Phase 5 matrix, selection, and a small sequential run registry."""

import json
import os
from pathlib import Path

from .pipeline import sha256
from .training import planned_evaluation_steps


MODES = ("full", "last4", "last2")
RATES = ("1e-5", "2e-5", "5e-5", "1e-4", "2e-4", "4e-4")
SEEDS = (20261124, 20261125, 20261126)
STATES = ("planned", "running", "completed", "diverged", "interrupted", "transferred_verified")


def locked_config(root):
    root = Path(root)
    config = json.loads((root / "config_p5.json").read_text(encoding="utf-8"))
    expected = {"source_config": "config_p2.json", "modes": list(MODES), "learning_rates": list(RATES),
                "tuning_seed": 20261123, "confirmation_seeds": list(SEEDS), "planned_epochs": 5,
                "exact_update_cap": 6050, "scheduler_total_steps": 6050, "micro_batch_size": 8,
                "gradient_accumulation_steps": 4, "evaluation_interval_steps": 100,
                "weight_decay": 0.01, "schedule": "linear", "warmup_steps": 0,
                "validation_targets": [0.2, 0.3, 0.4, 0.5], "precision": "float32", "tf32": False}
    if config != expected:
        raise ValueError("Phase 5 protocol configuration differs from approved Option B")
    schedule = planned_evaluation_steps(38877, 8, 4, 5, 6050, 100)
    if len(schedule) != 65 or schedule[-1] != 6050:
        raise ValueError("unexpected Phase 5 validation schedule")
    return config


def matrix(root):
    locked_config(root)
    tuning = [{"run_id": f"tune_{mode}_lr{rate}_s20261123", "stage": "tuning", "mode": mode,
               "learning_rate": rate, "seed": 20261123}
              for mode in MODES for rate in RATES]
    confirmation = [{"run_id": f"confirm_{mode}_s{seed}", "stage": "confirmation", "mode": mode,
                     "learning_rate": None, "seed": seed}
                    for mode in MODES for seed in SEEDS]
    return {"protocol": "P5-B Option B", "config_sha256": sha256(Path(root) / "config_p5.json"),
            "tuning": tuning, "confirmation": confirmation}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def init_registry(root):
    root = Path(root)
    frozen = matrix(root)
    path = root / "audit/p5_matrix.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != frozen:
            raise ValueError("frozen experiment matrix differs from configuration")
    else:
        atomic_json(path, frozen)
    registry_path = root / "runs/p5_registry.json"
    if not registry_path.exists():
        atomic_json(registry_path, {r["run_id"]: {**r, "status": "planned"}
                                    for r in frozen["tuning"] + frozen["confirmation"]})
    return path, registry_path


def transition(registry_path, run_id, expected, new_status, **details):
    if new_status not in STATES:
        raise ValueError("invalid experiment state")
    path = Path(registry_path)
    registry = json.loads(path.read_text(encoding="utf-8"))
    entry = registry[run_id]
    if entry["status"] != expected:
        raise ValueError("unexpected prior experiment state")
    if new_status == "completed" and (details.get("global_step") != 6050 or
                                       not details.get("best_checkpoint_sha256")):
        raise ValueError("completed run needs 6050 updates and verified best checkpoint")
    entry.update(details)
    entry["status"] = new_status
    atomic_json(path, registry)
    return entry


def select_rates(root, registry_path):
    frozen = matrix(root)
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    selected = {}
    for mode in MODES:
        candidates = []
        diverged = []
        for row in frozen["tuning"]:
            if row["mode"] != mode:
                continue
            entry = registry[row["run_id"]]
            if entry["status"] == "diverged":
                diverged.append({"run_id": row["run_id"], "error_type": entry.get("error_type"),
                                 "error": entry.get("error"),
                                 "last_validation": entry.get("last_validation"),
                                 "validation_history": entry.get("validation_history", []),
                                 "consumed_resources": entry.get("consumed_resources"),
                                 "immutable_log_paths": entry.get("immutable_log_paths", [])})
            elif entry["status"] in ("completed", "transferred_verified"):
                candidates.append((round(entry["best_macro_f1"], 6), -float(row["learning_rate"]), row))
            else:
                raise ValueError("all tuning runs must have a terminal outcome before selection")
        if not candidates:
            raise ValueError(f"no completed tuning candidate for {mode}; coordinator review required")
        score, _, row = max(candidates)
        selected[mode] = {"learning_rate": row["learning_rate"], "rounded_macro_f1": score,
                          "tuning_run_id": row["run_id"], "diverged_runs": diverged}
    return selected


def freeze_tuning_selection(root, registry_path):
    root = Path(root)
    selected = select_rates(root, registry_path)
    path = root / "audit/p5_tuning_selection.json"
    value = {"protocol": "P5-B Option B", "matrix_sha256": sha256(root / "audit/p5_matrix.json"),
             "selected": selected}
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError("frozen tuning selection already exists with different results")
    if not path.exists():
        atomic_json(path, value)
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    for row in matrix(root)["confirmation"]:
        entry = registry[row["run_id"]]
        if entry["status"] == "planned":
            entry["learning_rate"] = selected[row["mode"]]["learning_rate"]
        elif entry["learning_rate"] != selected[row["mode"]]["learning_rate"]:
            raise ValueError("confirmation learning rate differs from frozen selection")
    atomic_json(registry_path, registry)
    return path


def require_test_approval(selection_path, expected_sha256):
    path = Path(selection_path)
    if not expected_sha256 or sha256(path) != expected_sha256:
        raise ValueError("selection manifest checksum mismatch")
    selection = json.loads(path.read_text(encoding="utf-8"))
    if selection.get("coordinator_approved") is not True:
        raise ValueError("coordinator approval is required before test evaluation")
    if set(selection.get("modes", {})) != set(MODES):
        raise ValueError("selection manifest must cover all three modes")
    for mode in MODES:
        entry = selection["modes"][mode]
        if entry.get("learning_rate") not in RATES or len(entry.get("confirmation_checkpoints", [])) != 3:
            raise ValueError("invalid frozen confirmation selection")
        if any(not cp.get("sha256") or not cp.get("path") for cp in entry["confirmation_checkpoints"]):
            raise ValueError("confirmation checkpoint identity is incomplete")
    return selection
