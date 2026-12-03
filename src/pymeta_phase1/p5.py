"""Sequential Phase 5 execution entry point. No infrastructure provisioning."""

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
import tokenizers

from .launch import configure_cuda_environment

configure_cuda_environment()

from .experiments import init_registry, locked_config, freeze_tuning_selection, transition, atomic_json
from .p2 import load_config, load_tokenizer, validate_cuda_gpu
from .pipeline import ROOT, sha256
from .tokenization import CodePairDataset
from .training import _events, build_codebert, reconstruct_progress, set_seed, train
from .training_data import load_approved


def provenance(gpu):
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            check=True, capture_output=True, text=True).stdout.strip()
    if (platform.python_version() != "3.12.3" or torch.__version__ != "2.9.1+cu128" or
            transformers.__version__ != "4.57.6" or tokenizers.__version__ != "0.22.2" or
            torch.version.cuda != "12.8" or torch.get_default_dtype() != torch.float32 or
            torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32 or
            torch.backends.cudnn.allow_tf32 or not torch.are_deterministic_algorithms_enabled() or
            configure_cuda_environment() != ":16:8" or not driver or "\n" in driver):
        raise RuntimeError("GPU execution environment differs from approved Phase 3 software or deterministic settings")
    return {**gpu, "driver_version": driver, "python": platform.python_version(),
            "pytorch": torch.__version__, "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "cuda_runtime": torch.version.cuda, "precision": "float32",
            "autocast_cuda_enabled": torch.is_autocast_enabled("cuda"),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def enforce_gpu_lock(root, hardware, create=False):
    path = Path(root) / "runs/p5_gpu_lock.json"
    identity = {key: hardware[key] for key in ("gpu_name", "pytorch", "transformers", "tokenizers",
                                               "cuda_runtime", "precision", "cublas_workspace_config")}
    if not path.exists():
        if not create:
            raise ValueError("accepted feasibility GPU lock is required before scientific runs")
        atomic_json(path, identity)
    elif json.loads(path.read_text(encoding="utf-8")) != identity:
        raise ValueError("GPU type or software differs from accepted feasibility environment")
    return path


def failure_evidence(run_dir):
    paths = sorted((Path(run_dir) / "segments").glob("segment-*/train.jsonl"))
    history = [event for path in paths for event in _events(path)]
    attempts = [event for event in history if event["event"] == "train_step"]
    validations = [event for event in history if event["event"] == "validation"]
    committed = max((event["step"] for event in history if event["event"] == "checkpoint"), default=0)
    try:
        progress = reconstruct_progress(run_dir, committed)
        progress_error = None
    except (OSError, ValueError, KeyError) as exc:
        progress = {"observed_end_to_end_seconds": None, "operational_wall_seconds": None}
        progress_error = f"{type(exc).__name__}: {exc}"
    return {"last_validation": {"step": validations[-1]["step"],
                                "macro_f1": validations[-1]["metrics"]["macro_f1"]} if validations else None,
            "validation_history": [{"step": event["step"], "macro_f1": event["metrics"]["macro_f1"]}
                                   for event in validations],
            "consumed_resources": {"optimizer_attempts": len(attempts),
                                   "committed_optimizer_steps": committed,
                                   "observed_end_to_end_seconds": progress["observed_end_to_end_seconds"],
                                   "operational_wall_seconds": progress["operational_wall_seconds"],
                                   "update_compute_seconds": sum(e["update_compute_seconds"] for e in attempts),
                                   "update_data_seconds": sum(e["update_data_seconds"] for e in attempts),
                                   "validation_seconds": sum(e["validation_seconds"] for e in validations),
                                   "checkpoint_write_seconds": sum(e.get("checkpoint_write_seconds", 0) for e in history),
                                   "hash_seconds": sum(e.get("hash_seconds", 0) for e in history),
                                   "peak_allocated_bytes": max((e.get("peak_gpu_memory_bytes") or 0 for e in history), default=0),
                                   "peak_reserved_bytes": max((e.get("peak_gpu_memory_reserved_bytes") or 0 for e in history), default=0)},
            "progress_reconstruction_error": progress_error,
            "immutable_log_paths": [str(path) for path in paths]}


def run_one(root, run_id, expected_gpu_name, offline=False, resume=None):
    root = Path(root)
    protocol = locked_config(root)
    _, registry_path = init_registry(root)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    entry = registry[run_id]
    if entry["stage"] == "confirmation" and entry["learning_rate"] is None:
        raise ValueError("confirmation requires frozen selected learning rates")
    prior_status = "interrupted" if resume else "planned"
    if entry["status"] != prior_status:
        raise ValueError("run is not ready for this execution action")
    base = load_config(root)
    base.update({"fine_tuning_mode": entry["mode"], "learning_rate": float(entry["learning_rate"]),
                 "seed": entry["seed"], "epochs": 5, "exact_update_cap": 6050,
                 "scheduler_total_steps": 6050, "micro_batch_size": 8,
                 "gradient_accumulation_steps": 4, "evaluation_interval_steps": 100,
                 "validation_targets": protocol["validation_targets"], "require_mode_inventory": True})
    set_seed(entry["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base["hardware"] = provenance(validate_cuda_gpu(expected_gpu_name))
    enforce_gpu_lock(root, base["hardware"])
    started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    progress_path = root / "runs/p5_progress.json"
    def on_event(event):
        if event["event"] in ("train_step", "validation", "checkpoint", "interrupted", "best_validation"):
            if event["event"] == "train_step" and event["step"] % 100 != 0:
                return
            atomic_json(progress_path, {"run_id": run_id, "mode": entry["mode"], "event": event,
                                        "registry_path": str(registry_path), "updated_at_utc": event["at_utc"]})
    records = load_approved(root, base)
    tokenizer = load_tokenizer(base, root, offline=offline)
    train_data = CodePairDataset(records["train"], tokenizer, 512)
    validation_data = CodePairDataset(records["validation"], tokenizer, 512)
    model = build_codebert(base, root, offline=offline)
    transition(registry_path, run_id, prior_status, "running", started_at_utc=started)
    try:
        outcome = train(model, train_data, validation_data, tokenizer, base, root / "runs/p5" / run_id,
                        resume=resume, device="cuda", event_callback=on_event,
                        operational_started_at_utc=started)
        best = json.loads((root / "runs/p5" / run_id / "best_validation.json").read_text(encoding="utf-8"))
        if sha256(root / "runs/p5" / run_id / best["path"]) != best["sha256"]:
            raise ValueError("best checkpoint hash mismatch")
        transition(registry_path, run_id, "running", "completed", global_step=outcome["global_step"],
                   best_macro_f1=best["macro_f1"], best_update=best["step"],
                   best_checkpoint_path=best["path"], best_checkpoint_sha256=best["sha256"])
        return outcome
    except BaseException as exc:
        status = "diverged" if isinstance(exc, FloatingPointError) else "interrupted"
        evidence = failure_evidence(root / "runs/p5" / run_id)
        transition(registry_path, run_id, "running", status, error_type=type(exc).__name__,
                   error=str(exc), **evidence)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run-one", "select"))
    parser.add_argument("--run-id")
    parser.add_argument("--expected-gpu-name")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        paths = init_registry(ROOT)
        print(json.dumps({"matrix": str(paths[0]), "matrix_sha256": sha256(paths[0]),
                          "registry": str(paths[1]), "runs": 27}, indent=2))
    elif args.command == "select":
        path = freeze_tuning_selection(ROOT, ROOT / "runs/p5_registry.json")
        print(json.dumps({"selection": str(path), "sha256": sha256(path)}, indent=2))
    else:
        if not args.run_id or not args.expected_gpu_name:
            parser.error("run-one requires --run-id and --expected-gpu-name")
        print(json.dumps(run_one(ROOT, args.run_id, args.expected_gpu_name, args.offline, args.resume), indent=2))


if __name__ == "__main__":
    main()
