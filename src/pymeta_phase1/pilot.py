"""Bounded GPU pilot using the accepted Phase 2 full-parameter trainer."""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

from .launch import configure_cuda_environment

configure_cuda_environment()  # Must precede importing torch or invoking CUDA.

import torch
import transformers

from .p2 import load_config, load_tokenizer
from .pipeline import ROOT, sha256
from .tokenization import CodePairDataset
from .training import PilotInterruption, build_codebert, reconstruct_progress, set_seed, train, trainable_parameter_count
from .training_data import load_approved


def pilot_config(root=ROOT):
    root = Path(root)
    base = load_config(root)
    pilot = json.loads((root / "config_p3_pilot.json").read_text(encoding="utf-8"))
    if pilot["source_config"] != "config_p2.json" or pilot["selection_seed"] != base["seed"]:
        raise ValueError("pilot source or seed differs from accepted configuration")
    if (pilot["train_rows"], pilot["validation_rows"], pilot["epochs"],
            pilot["micro_batch_size"], pilot["gradient_accumulation_steps"],
            pilot["evaluation_interval_steps"], pilot["maximum_committed_optimizer_steps"],
            pilot["controlled_interruption_after_step"]) != (32, 32, 2, 4, 4, 1, 4, 3):
        raise ValueError("pilot workload differs from authorized bounded design")
    updates = math.ceil(math.ceil(pilot["train_rows"] / pilot["micro_batch_size"])
                        / pilot["gradient_accumulation_steps"]) * pilot["epochs"]
    if updates != pilot["maximum_committed_optimizer_steps"] or pilot["maximum_pilot_wall_seconds"] > 5400:
        raise ValueError("pilot limit mismatch")
    return base, pilot


def select_rows(rows, count, seed):
    if count > len(rows) or count < 1:
        raise ValueError("invalid pilot sample size")
    ordered = sorted(rows, key=lambda row: row["row_index"])
    if len({r["row_index"] for r in ordered}) != len(ordered):
        raise ValueError("duplicate row identifiers")
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered[:count]


def prepare(root=ROOT, output=None):
    root = Path(root)
    base, pilot = pilot_config(root)
    records = load_approved(root, base)
    train_rows = select_rows(records["train"], pilot["train_rows"], pilot["selection_seed"])
    validation_rows = select_rows(records["validation"], pilot["validation_rows"], pilot["selection_seed"] + 1)
    selection = {"train": train_rows, "validation": validation_rows}
    evidence = {"dataset_revision": base["dataset_revision"],
                "model_revision": base["model_revision"],
                "approved_manifest_sha256": base["approved_manifest_sha256"],
                "base_config_sha256": sha256(root / "config_p2.json"),
                "pilot_config_sha256": sha256(root / "config_p3_pilot.json"),
                "selection": {split: [{"row_index": r["row_index"], "label": r["label"]}
                                      for r in selection[split]] for split in ("train", "validation")}}
    if output is not None:
        output = Path(output)
        if output.exists():
            raise ValueError("pilot selection artifact already exists")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return selection, evidence


def verify_gpu(pilot):
    if torch.__version__.split("+")[0] != pilot["required_torch_version"] or torch.version.cuda != pilot["required_torch_cuda"]:
        raise RuntimeError("unexpected PyTorch or CUDA wheel version")
    if transformers.__version__ != pilot["required_transformers_version"]:
        raise RuntimeError("unexpected Transformers version")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("pilot requires exactly one CUDA GPU")
    properties = torch.cuda.get_device_properties(0)
    expected_name = os.environ.get("P3_SELECTED_GPU_NAME", "NVIDIA " + pilot["required_gpu_name"])
    if not expected_name.startswith("NVIDIA "):
        raise RuntimeError("selected pilot GPU must be NVIDIA")
    if properties.name != expected_name or properties.total_memory < pilot["minimum_gpu_memory_gib"] * 1024**3:
        raise RuntimeError(f"GPU model or memory differs from selected pilot requirement: {expected_name}")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":16:8":
        raise RuntimeError("deterministic cuBLAS workspace is not configured")
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"gpu_name": properties.name, "selected_gpu_name": expected_name,
            "gpu_vram_bytes": properties.total_memory,
            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
            "transformers_version": transformers.__version__,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "precision": pilot["precision"], "tf32_enabled": torch.backends.cuda.matmul.allow_tf32}


def execute(root=ROOT, output=None):
    root = Path(root)
    base, pilot = pilot_config(root)
    hardware = verify_gpu(pilot)
    if output is None:
        raise ValueError("explicit pilot output directory required")
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("pilot output already exists")
    selection, evidence = prepare(root)
    output.mkdir(parents=True)
    (output / "pilot_input.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    (output / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n", encoding="utf-8")
    training_config = base | {key: pilot[key] for key in ("epochs", "micro_batch_size",
        "gradient_accumulation_steps", "evaluation_interval_steps")}
    tokenizer = load_tokenizer(base, root)
    train_data = CodePairDataset(selection["train"], tokenizer, base["max_length"])
    validation_data = CodePairDataset(selection["validation"], tokenizer, base["max_length"])
    set_seed(base["seed"])
    model = build_codebert(base, root)
    if not all(p.requires_grad for p in model.parameters()):
        raise RuntimeError("full fine-tuning requires every model parameter")
    hardware["trainable_parameter_count"] = trainable_parameter_count(model)
    hardware["total_parameter_count"] = sum(p.numel() for p in model.parameters())
    hardware["micro_batch_size"] = pilot["micro_batch_size"]
    hardware["effective_batch_size"] = pilot["micro_batch_size"] * pilot["gradient_accumulation_steps"]
    hardware["max_sequence_length"] = base["max_length"]
    hardware["seed"] = base["seed"]
    (output / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n", encoding="utf-8")
    deadline = time.monotonic() + pilot["maximum_pilot_wall_seconds"]
    elapsed_start = time.perf_counter()
    try:
        train(model, train_data, validation_data, tokenizer, training_config, output,
              device="cuda", max_optimizer_steps=4, interrupt_after_step=3, deadline=deadline)
    except PilotInterruption:
        pass
    else:
        raise RuntimeError("controlled recovery interruption did not occur")
    checkpoint = output / "segments/segment-0000/checkpoint_epoch_1.pt"
    if not checkpoint.is_file():
        raise RuntimeError("completed first-epoch checkpoint missing")
    # Reload the original pretrained state; train() restores model, optimizer,
    # scheduler, and RNG from the completed checkpoint in the new segment.
    del model
    torch.cuda.empty_cache()
    set_seed(base["seed"])
    model = build_codebert(base, root)
    result = train(model, train_data, validation_data, tokenizer, training_config, output,
                   resume=checkpoint, device="cuda", max_optimizer_steps=4, deadline=deadline)
    progress = reconstruct_progress(output, result["global_step"])
    if (result["global_step"], progress["optimizer_attempts"], progress["replayed_attempts"]) != (4, 5, 1):
        raise RuntimeError("pilot step or replay accounting mismatch")
    events = [json.loads(line) for path in sorted((output / "segments").glob("*/train.jsonl"))
              for line in path.read_text(encoding="utf-8").splitlines() if line]
    steps = [event for event in events if event["event"] == "train_step"]
    summary = {"result": result, "wall_elapsed_seconds": time.perf_counter() - elapsed_start,
               "peak_allocated_gpu_memory_bytes": max(event["peak_gpu_memory_bytes"] for event in steps),
               "update_compute_seconds_by_attempt": [event["update_compute_seconds"] for event in steps],
               "validation_artifacts": sorted(str(path.relative_to(output)) for path in
                                              (output / "segments").glob("*/validation_step_*.jsonl"))}
    (output / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "execute"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(output=args.output)[1] if args.command == "prepare" else execute(output=args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
