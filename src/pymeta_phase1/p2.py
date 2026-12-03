"""Phase 2 commands. No test-set prediction command is exposed here."""

import argparse
import json
from pathlib import Path

from .launch import configure_cuda_environment

configure_cuda_environment()

from transformers import AutoTokenizer

from .metrics import classification_metrics, majority_class
from .pipeline import ROOT, sha256
from .tokenization import CodePairDataset, count_truncation
from .training import FINETUNE_MODES, build_codebert, set_seed, train
from .training_data import load_approved

MODEL_ID = "microsoft/codebert-base"
MODEL_REVISION = "3b0952feddeffad0063f274080e3c23d75e7eb39"


def load_config(root=ROOT):
    config = json.loads((Path(root) / "config_p2.json").read_text(encoding="utf-8"))
    if config["model_id"] != MODEL_ID or config["model_revision"] != MODEL_REVISION or config["tokenizer_revision"] != MODEL_REVISION:
        raise ValueError("model or tokenizer revision mismatch")
    if config["num_labels"] != 14 or config["max_length"] != 512 or config["truncation"] != "longest_first":
        raise ValueError("locked model input configuration mismatch")
    return config


def load_tokenizer(config, root=ROOT, offline=False):
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["tokenizer_revision"],
                                              cache_dir=str(Path(root) / ".cache/huggingface"), use_fast=True,
                                              local_files_only=offline)
    if tokenizer.pad_token_id is None or tokenizer.model_max_length != 512:
        raise ValueError("unexpected tokenizer configuration")
    return tokenizer


def validate_cuda_gpu(expected_name):
    import torch
    if not expected_name:
        raise ValueError("CUDA training requires --expected-gpu-name")
    if not expected_name.startswith("NVIDIA ") or torch.version.cuda is None:
        raise RuntimeError("CUDA training requires a CUDA-enabled NVIDIA PyTorch build")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("training requires exactly one CUDA GPU")
    properties = torch.cuda.get_device_properties(0)
    if properties.name != expected_name or properties.total_memory < 44 * 1024**3:
        raise RuntimeError("actual GPU model or VRAM differs from requested GPU")
    return {"device": "cuda", "gpu_name": properties.name,
            "gpu_vram_bytes": properties.total_memory,
            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
            "cublas_workspace_config": configure_cuda_environment()}


def tokenization_audit(root=ROOT, offline=False):
    root = Path(root)
    config = load_config(root)
    records = load_approved(root, config)
    tokenizer = load_tokenizer(config, root, offline=offline)
    result = {"model_id": config["model_id"], "model_revision": config["model_revision"],
              "tokenizer_revision": config["tokenizer_revision"],
              "manifest_sha256": config["approved_manifest_sha256"],
              "config_sha256": sha256(root / "config_p2.json"),
              "max_length": 512, "truncation": "longest_first",
              "splits": {s: count_truncation(tokenizer, records[s], 512) for s in ("train", "validation", "test")}}
    output = root / "audit/tokenization_p2.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def baseline_audit(root=ROOT):
    root = Path(root)
    config = load_config(root)
    records = load_approved(root, config)
    majority = majority_class([r["label"] for r in records["train"]])
    predictions = [{"row_index": r["row_index"], "target": r["label"], "prediction": majority}
                   for r in records["validation"]]
    path = root / "audit/majority_validation_predictions_p2.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in predictions), encoding="utf-8")
    result = {"majority_class_id": majority, "validation_metrics": classification_metrics(
        [r["target"] for r in predictions], [r["prediction"] for r in predictions]),
        "predictions_sha256": sha256(path), "manifest_sha256": config["approved_manifest_sha256"]}
    (root / "audit/majority_validation_p2.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("tokenization-audit", "baseline", "train"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mode", choices=tuple(FINETUNE_MODES), default="full")
    parser.add_argument("--expected-gpu-name", help="exact nvidia-smi GPU name required for CUDA training")
    parser.add_argument("--offline", action="store_true", help="require staged model/tokenizer files")
    args = parser.parse_args()
    config = load_config()
    if args.command == "tokenization-audit":
        result = tokenization_audit(offline=args.offline)
        print(json.dumps({s: {"rows": sum(v["rows"] for v in classes.values()),
                              "truncated": sum(v["truncated"] for v in classes.values())}
                          for s, classes in result["splits"].items()}, indent=2))
        return
    if args.command == "baseline":
        result = baseline_audit()
        print(json.dumps({"majority_class_id": result["majority_class_id"],
                          "accuracy": result["validation_metrics"]["accuracy"],
                          "macro_f1": result["validation_metrics"]["macro_f1"]}, indent=2))
        return
    if args.output is None:
        parser.error("train requires --output")
    if args.device == "cuda":
        config["hardware"] = validate_cuda_gpu(args.expected_gpu_name)
    elif args.expected_gpu_name:
        parser.error("--expected-gpu-name requires --device cuda")
    config["fine_tuning_mode"] = args.mode
    records = load_approved(ROOT, config)
    tokenizer = load_tokenizer(config, offline=args.offline)
    train_data = CodePairDataset(records["train"], tokenizer, 512)
    validation_data = CodePairDataset(records["validation"], tokenizer, 512)
    set_seed(config["seed"])
    model = build_codebert(config, offline=args.offline)
    outcome = train(model, train_data, validation_data, tokenizer, config, args.output, args.resume, args.device)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
