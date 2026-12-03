"""Bounded P5 systems checks. Run on an authorized single CUDA Pod only."""

import argparse
import json
import struct
from pathlib import Path

import torch

from .launch import configure_cuda_environment

configure_cuda_environment()

from .p2 import load_config, load_tokenizer, validate_cuda_gpu
from .p5 import enforce_gpu_lock, provenance
from .pipeline import ROOT, sha256
from .tokenization import CodePairDataset
from .training import PilotInterruption, build_codebert, parameter_inventory, set_seed, train
from .training_data import load_approved


def events(run):
    return [json.loads(line) for path in sorted((Path(run) / "segments").glob("segment-*/train.jsonl"))
            for line in path.read_text(encoding="utf-8").splitlines()]


def plan(kind, mode):
    if mode not in ("full", "last4", "last2"):
        raise ValueError("unapproved mode")
    if kind == "feasibility":
        return {"train_rows": 1600, "validation_rows": 4909, "epochs": 1, "micro": 8,
                "accumulation": 4, "cap": 50, "interval": 50}
    if kind == "determinism" and mode == "last2":
        return {"train_rows": 640, "validation_rows": 32, "epochs": 1, "micro": 8,
                "accumulation": 4, "cap": 20, "interval": 20}
    if kind == "recovery" and mode in ("last4", "last2"):
        return {"train_rows": 32, "validation_rows": 32, "epochs": 2, "micro": 4,
                "accumulation": 4, "cap": 4, "interval": 1}
    raise ValueError("unapproved feasibility procedure")


def finalize_system_check(output_dir, result, root, hardware):
    output_dir = Path(output_dir)
    if result["status"] == "completed":
        enforce_gpu_lock(root, hardware, create=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if result["status"] != "completed":
        raise RuntimeError(f"GPU systems check unsuccessful: {result['status']}; see {output_dir / 'result.json'}")
    return result


def execute(kind, mode, output_dir, expected_gpu_name, root=ROOT, offline=False):
    spec = plan(kind, mode)
    root, output_dir = Path(root), Path(output_dir)
    if output_dir.exists():
        raise ValueError("systems-check output already exists")
    config = load_config(root)
    config.update({"fine_tuning_mode": mode, "seed": 20261123, "learning_rate": 2e-5,
                   "epochs": spec["epochs"], "micro_batch_size": spec["micro"],
                   "gradient_accumulation_steps": spec["accumulation"],
                   "evaluation_interval_steps": spec["interval"],
                   "exact_update_cap": spec["cap"], "scheduler_total_steps": spec["cap"],
                   "require_mode_inventory": True})
    set_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config["hardware"] = provenance(validate_cuda_gpu(expected_gpu_name))
    records = load_approved(root, config)
    tokenizer = load_tokenizer(config, root, offline=offline)
    training = CodePairDataset(records["train"][:spec["train_rows"]], tokenizer, 512)
    validation = CodePairDataset(records["validation"][:spec["validation_rows"]], tokenizer, 512)
    if len(training) != spec["train_rows"] or len(validation) != spec["validation_rows"]:
        raise ValueError("approved row count unavailable")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if kind == "determinism":
        histories = []
        for repeat in (1, 2):
            set_seed(config["seed"])
            model = build_codebert(config, root, offline=offline)
            train(model, training, validation, tokenizer, config, output_dir / f"repeat_{repeat}", device="cuda")
            histories.append([e["loss_microbatches"] for e in events(output_dir / f"repeat_{repeat}")
                              if e["event"] == "train_step"])
        bits = [[struct.pack("!d", loss).hex() for update in history for loss in update]
                for history in histories]
        result = {"kind": kind, "mode": mode, "status": "completed", "updates_each": 20,
                  "bitwise_equal_loss_sequences": bits[0] == bits[1],
                  "loss_sequence_lengths": [sum(map(len, h)) for h in histories],
                  "hardware": config["hardware"]}
        if not result["bitwise_equal_loss_sequences"]:
            result["status"] = "determinism_mismatch"
    elif kind == "recovery":
        model = build_codebert(config, root, offline=offline)
        frozen_before = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()
                         if not parameter.requires_grad}
        try:
            train(model, training, validation, tokenizer, config, output_dir / "run", device="cuda",
                  interrupt_after_step=3)
            raise AssertionError("controlled interruption did not occur")
        except PilotInterruption:
            pass
        checkpoint = output_dir / "run/segments/segment-0000/checkpoint_epoch_1.pt"
        if not checkpoint.exists():
            raise AssertionError("completed first-epoch checkpoint missing")
        set_seed(config["seed"])
        resumed_model = build_codebert(config, root, offline=offline)
        outcome = train(resumed_model, training, validation, tokenizer, config,
                        output_dir / "run", resume=checkpoint, device="cuda")
        history = [e for e in events(output_dir / "run") if e["event"] == "train_step"]
        first = next(e for e in history if e["step"] == 3 and not e["replayed_attempt"])
        replay = next(e for e in history if e["step"] == 3 and e["replayed_attempt"])
        frozen_equal = all(torch.equal(value, dict(resumed_model.named_parameters())[name].detach().cpu())
                           for name, value in frozen_before.items())
        lineage = json.loads((output_dir / "run/segments/segment-0001/lineage.json").read_text())
        result = {"kind": kind, "mode": mode, "status": "completed", "committed_updates": outcome["global_step"],
                  "optimizer_attempts": len(history), "replayed_attempts": sum(e["replayed_attempt"] for e in history),
                  "replayed_loss_equal": first["loss_microbatches"] == replay["loss_microbatches"],
                  "frozen_parameters_equal": frozen_equal,
                  "parent_checkpoint_sha256_valid": lineage["parent_sha256"] == sha256(checkpoint),
                  "final_checkpoint": str(output_dir / "run/segments/segment-0001/checkpoint_epoch_2.pt"),
                  "hardware": config["hardware"]}
        if (result["committed_updates"], result["optimizer_attempts"], result["replayed_attempts"]) != (4, 5, 1):
            result["status"] = "accounting_mismatch"
        elif not all(result[key] for key in ("replayed_loss_equal", "frozen_parameters_equal",
                                              "parent_checkpoint_sha256_valid")):
            result["status"] = "recovery_mismatch"
    else:
        model = build_codebert(config, root, offline=offline)
        inventory = parameter_inventory(model)
        outcome = train(model, training, validation, tokenizer, config, output_dir / "run", device="cuda")
        history = events(output_dir / "run")
        result = {"kind": kind, "mode": mode, "status": "completed", "updates": outcome["global_step"],
                  "validation_rows": len(validation), "parameter_inventory": inventory,
                  "train_peak_allocated_bytes": max((e.get("peak_gpu_memory_bytes") or 0 for e in history if e["event"] == "train_step"), default=0),
                  "train_peak_reserved_bytes": max((e.get("peak_gpu_memory_reserved_bytes") or 0 for e in history if e["event"] == "train_step"), default=0),
                  "validation_peak_allocated_bytes": max((e.get("peak_gpu_memory_bytes") or 0 for e in history if e["event"] == "validation"), default=0),
                  "validation_peak_reserved_bytes": max((e.get("peak_gpu_memory_reserved_bytes") or 0 for e in history if e["event"] == "validation"), default=0),
                  "update_compute_seconds": [e["update_compute_seconds"] for e in history if e["event"] == "train_step"],
                  "update_data_seconds": [e["update_data_seconds"] for e in history if e["event"] == "train_step"],
                  "validation_seconds": [e["validation_seconds"] for e in history if e["event"] == "validation"],
                  "checkpoint_write_seconds": [e["checkpoint_write_seconds"] for e in history if e["event"] == "checkpoint"],
                  "hash_seconds": [e["hash_seconds"] for e in history if e["event"] == "checkpoint"],
                  "observed_end_to_end_seconds": outcome["progress"]["observed_end_to_end_seconds"],
                  "hardware": config["hardware"]}
        if result["updates"] != 50 or len(result["validation_seconds"]) != 1 or len(result["checkpoint_write_seconds"]) != 1:
            result["status"] = "workload_mismatch"
    return finalize_system_check(output_dir, result, root, config["hardware"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("feasibility", "determinism", "recovery"))
    parser.add_argument("mode", choices=("full", "last4", "last2"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-gpu-name", required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        result = execute(args.kind, args.mode, args.output, args.expected_gpu_name, offline=args.offline)
    except BaseException as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        result_path = args.output / "result.json"
        if not result_path.exists():
            result_path.write_text(json.dumps({"status": "failed", "kind": args.kind, "mode": args.mode,
                                               "error_type": type(exc).__name__, "error": str(exc)}, indent=2) + "\n",
                                   encoding="utf-8")
        raise
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
