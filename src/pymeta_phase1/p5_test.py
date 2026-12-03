"""Separate test evaluation, disabled until coordinator-approved selection is hash pinned."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .experiments import require_test_approval
from .metrics import classification_metrics, majority_class
from .launch import configure_cuda_environment

configure_cuda_environment()

from .p2 import load_config, load_tokenizer, validate_cuda_gpu
from .p5 import enforce_gpu_lock, provenance
from .pipeline import ROOT, sha256
from .tokenization import CodePairDataset, collate_code_pairs
from .training import apply_finetune_mode, build_codebert, evaluate, set_seed
from .training_data import load_approved


def run(selection_path, selection_sha256, expected_gpu_name, root=ROOT, offline=False):
    root = Path(root)
    selection = require_test_approval(selection_path, selection_sha256)
    if selection.get("matrix_sha256") != sha256(root / "audit/p5_matrix.json") or selection.get(
            "tuning_selection_sha256") != sha256(root / "audit/p5_tuning_selection.json"):
        raise ValueError("approved selection references a different frozen matrix or tuning selection")
    frozen = json.loads((root / "audit/p5_tuning_selection.json").read_text(encoding="utf-8"))["selected"]
    registry = json.loads((root / "runs/p5_registry.json").read_text(encoding="utf-8"))
    for mode, item in selection["modes"].items():
        if item["learning_rate"] != frozen[mode]["learning_rate"]:
            raise ValueError("approved test selection differs from frozen tuning choice")
        if {cp.get("seed") for cp in item["confirmation_checkpoints"]} != {20261124, 20261125, 20261126}:
            raise ValueError("test evaluation requires the three fresh confirmation seeds")
        for checkpoint in item["confirmation_checkpoints"]:
            run_id = f"confirm_{mode}_s{checkpoint['seed']}"
            if checkpoint.get("run_id") != run_id:
                raise ValueError("confirmation checkpoint run identity mismatch")
            registered = registry[run_id]
            if (registered["status"] not in ("completed", "transferred_verified") or
                    registered["global_step"] != 6050 or registered["mode"] != mode or
                    registered["seed"] != checkpoint["seed"] or
                    registered["learning_rate"] != item["learning_rate"] or
                    registered["best_checkpoint_sha256"] != checkpoint["sha256"]):
                raise ValueError("confirmation checkpoint is not a completed selected run")
            path = (root / checkpoint["path"]).resolve()
            run_dir = root / "runs/p5" / run_id
            best = json.loads((run_dir / "best_validation.json").read_text(encoding="utf-8"))
            if (not path.is_relative_to(run_dir) or path != (run_dir / best["path"]).resolve() or
                    best["sha256"] != checkpoint["sha256"] or
                    registered["best_checkpoint_path"] != best["path"] or
                    sha256(path) != checkpoint["sha256"]):
                raise ValueError("confirmation checkpoint path or hash mismatch")
    set_seed(20261123)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    hardware = provenance(validate_cuda_gpu(expected_gpu_name))
    enforce_gpu_lock(root, hardware)
    config = load_config(root)
    records = load_approved(root, config)
    tokenizer = load_tokenizer(config, root, offline=offline)
    dataset = CodePairDataset(records["test"], tokenizer, 512)
    loader = DataLoader(dataset, batch_size=8, shuffle=False,
                        collate_fn=lambda batch: collate_code_pairs(batch, tokenizer))
    outputs = root / "runs/p5_test"
    if outputs.exists():
        raise ValueError("test evaluation output already exists")
    outputs.mkdir(parents=True)
    majority = majority_class([row["label"] for row in records["train"]])
    baseline_path = outputs / "majority_predictions.jsonl"
    baseline_rows = [{"row_index": row["row_index"], "target": row["label"], "prediction": majority}
                     for row in records["test"]]
    baseline_path.write_text("".join(json.dumps(row) + "\n" for row in baseline_rows), encoding="utf-8")
    result = {"selection_sha256": selection_sha256, "hardware": hardware,
              "majority_baseline": {"class_id": majority,
                                    "metrics": classification_metrics(
                                        [row["target"] for row in baseline_rows],
                                        [row["prediction"] for row in baseline_rows]),
                                    "predictions_path": str(baseline_path.relative_to(root)),
                                    "predictions_sha256": sha256(baseline_path)},
              "evaluations": []}
    for mode, item in selection["modes"].items():
        for checkpoint in item["confirmation_checkpoints"]:
            path = (root / checkpoint["path"]).resolve()
            set_seed(checkpoint["seed"])
            config["fine_tuning_mode"] = mode
            model = build_codebert(config, root, offline=offline)
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            apply_finetune_mode(model, mode)
            model.to("cuda")
            artifact = outputs / f"{mode}_s{checkpoint['seed']}.jsonl"
            metrics = evaluate(model, loader, "cuda", artifact, include_logits=True)
            result["evaluations"].append({"mode": mode, "seed": checkpoint["seed"],
                                          "run_id": checkpoint["run_id"], "checkpoint_sha256": checkpoint["sha256"],
                                          "metrics": metrics, "predictions_path": str(artifact.relative_to(root)),
                                          "predictions_sha256": sha256(artifact)})
    (outputs / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--expected-gpu-name", required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.selection, args.selection_sha256, args.expected_gpu_name,
                         offline=args.offline), indent=2))


if __name__ == "__main__":
    main()
