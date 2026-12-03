"""CodeBERT training with epoch-boundary resumable checkpoints."""

import json
import hashlib
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, get_constant_schedule, get_linear_schedule_with_warmup

from .launch import configure_cuda_environment
from .metrics import classification_metrics, majority_class
from .tokenization import collate_code_pairs

FINETUNE_MODES = {"full": None, "last4": range(8, 12), "last2": range(10, 12)}


def planned_evaluation_steps(train_rows, micro, accumulation, epochs, cap, interval):
    updates_per_epoch = math.ceil(math.ceil(train_rows / micro) / accumulation)
    if min(train_rows, micro, accumulation, epochs, cap, interval) < 1 or cap > updates_per_epoch * epochs:
        raise ValueError("invalid evaluation plan")
    steps = set(range(interval, cap + 1, interval))
    steps.update(epoch * updates_per_epoch for epoch in range(1, epochs + 1)
                 if epoch * updates_per_epoch <= cap)
    steps.add(cap)
    return sorted(steps)


def _utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def apply_finetune_mode(model, mode):
    if mode not in FINETUNE_MODES:
        raise ValueError(f"unsupported fine-tuning mode: {mode}")
    if mode == "full":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        return model
    if not hasattr(model, "roberta") or not hasattr(model.roberta, "encoder") or not hasattr(model, "classifier"):
        raise ValueError("selective fine-tuning requires a RoBERTa classification model")
    layers = model.roberta.encoder.layer
    if len(layers) != 12:
        raise ValueError("selective fine-tuning requires exactly 12 encoder layers")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for index in FINETUNE_MODES[mode]:
        for parameter in layers[index].parameters():
            parameter.requires_grad_(True)
    for parameter in model.classifier.parameters():
        parameter.requires_grad_(True)
    return model


def parameter_inventory(model):
    named = list(model.named_parameters())
    trainable = [name for name, parameter in named if parameter.requires_grad]
    frozen = [name for name, parameter in named if not parameter.requires_grad]
    total = sum(parameter.numel() for _, parameter in named)
    selected = sum(parameter.numel() for _, parameter in named if parameter.requires_grad)
    return {"total_parameters": total, "trainable_parameters": selected,
            "frozen_parameters": total - selected,
            "trainable_parameter_names": trainable, "frozen_parameter_names": frozen}


def _validate_optimizer_parameters(model, optimizer):
    selected = [id(parameter) for parameter in model.parameters() if parameter.requires_grad]
    included = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    if included != selected:
        raise ValueError("optimizer parameters differ from selected fine-tuning mode")


def set_seed(seed):
    configure_cuda_environment()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def build_codebert(config, root=None, offline=False):
    from .pipeline import ROOT
    cache_dir = str(Path(root or ROOT) / ".cache/huggingface")
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_id"], revision=config["model_revision"], num_labels=config["num_labels"],
        cache_dir=cache_dir, local_files_only=offline)
    return apply_finetune_mode(model, config.get("fine_tuning_mode", "full"))


def trainable_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_scheduler(optimizer, config, total_steps):
    if config["schedule"] == "linear":
        return get_linear_schedule_with_warmup(optimizer, config["warmup_steps"], total_steps)
    if config["schedule"] == "constant":
        return get_constant_schedule(optimizer)
    raise ValueError("unsupported learning-rate schedule")


def save_checkpoint(path, model, optimizer, scheduler, epoch, global_step, config,
                    segment_id=None, parent_sha256=None, complete_epoch=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"checkpoint already exists: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise ValueError(f"incomplete checkpoint temporary file exists: {temporary}")
    inventory = parameter_inventory(model)
    _validate_optimizer_parameters(model, optimizer)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch_completed": epoch,
                "global_step": global_step, "config": config, "segment_id": segment_id,
                "fine_tuning_mode": config.get("fine_tuning_mode", "full"),
                "trainable_parameters": inventory["trainable_parameters"],
                "trainable_parameter_names": inventory["trainable_parameter_names"],
                "parent_sha256": parent_sha256, "complete_epoch": complete_epoch,
                "final_update_cap": config.get("exact_update_cap") if not complete_epoch else None,
                "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, model, optimizer, scheduler, config):
    # Checkpoints are trusted local artifacts; torch pickle can execute code.
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config"] != config:
        raise ValueError("checkpoint configuration mismatch")
    inventory = parameter_inventory(model)
    mode = config.get("fine_tuning_mode", "full")
    if config.get("require_mode_inventory") and not all(
            key in state for key in ("fine_tuning_mode", "trainable_parameters", "trainable_parameter_names")):
        raise ValueError("checkpoint lacks mandatory fine-tuning inventory")
    if state.get("fine_tuning_mode", "full") != mode or state.get("trainable_parameter_names", inventory["trainable_parameter_names"]) != inventory["trainable_parameter_names"] or state.get("trainable_parameters", inventory["trainable_parameters"]) != inventory["trainable_parameters"]:
        raise ValueError("checkpoint fine-tuning mode or parameter inventory mismatch")
    _validate_optimizer_parameters(model, optimizer)
    if state.get("complete_epoch") is not True or not isinstance(state.get("epoch_completed"), int) or not isinstance(state.get("global_step"), int):
        raise ValueError("checkpoint is not a completed epoch")
    if path.stem.startswith("checkpoint_epoch_") and path.stem != f"checkpoint_epoch_{state['epoch_completed']}":
        raise ValueError("checkpoint filename and epoch mismatch")
    if state.get("segment_id") is not None:
        lineage_path = path.parent / "lineage.json"
        if state["segment_id"] != path.parent.name or not lineage_path.exists():
            raise ValueError("checkpoint segment lineage mismatch")
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if lineage["segment"] != state["segment_id"] or lineage["parent_sha256"] != state["parent_sha256"]:
            raise ValueError("checkpoint parent lineage mismatch")
        if lineage["parent_checkpoint"] is not None:
            parent = path.parent.parent.parent / lineage["parent_checkpoint"]
            if not parent.exists() or _sha256(parent) != lineage["parent_sha256"]:
                raise ValueError("checkpoint parent hash mismatch")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["rng_python"])
    np.random.set_state(state["rng_numpy"])
    torch.set_rng_state(state["rng_torch"])
    if state["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    return state["epoch_completed"], state["global_step"]


def evaluate(model, loader, device, output_path, include_logits=False):
    model.eval()
    records = []
    with torch.no_grad():
        for batch in loader:
            ids = batch["row_index"].tolist()
            targets = batch["labels"].tolist()
            logits = model(input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device)).logits
            predictions = logits.argmax(dim=-1).cpu().tolist()
            scores = logits.detach().float().cpu().tolist() if include_logits else [None] * len(ids)
            for row_id, target, prediction, score in zip(ids, targets, predictions, scores):
                record = {"row_index": row_id, "target": target, "prediction": prediction}
                if include_logits:
                    record["logits"] = score
                records.append(record)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise ValueError(f"validation artifact already exists: {output_path}")
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary.exists():
        raise ValueError(f"incomplete validation artifact exists: {temporary}")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    os.replace(temporary, output_path)
    return classification_metrics([r["target"] for r in records], [r["prediction"] for r in records])


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _events(log_path):
    if not log_path.exists():
        return []
    content = log_path.read_bytes()
    lines = content.split(b"\n")
    events = []
    for index, line in enumerate(lines):
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not content.endswith(b"\n"):
                break  # Preserve an interrupted final write; it is not a complete event.
            raise
    return events


def _append(log_path, event):
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def reconstruct_progress(output_dir, committed_step):
    """Distinguish checkpointed progress from optimizer attempts across segments."""
    output_dir = Path(output_dir)
    logs = sorted((output_dir / "segments").glob("segment-*/train.jsonl"))
    events = [event for path in logs for event in _events(path)]
    attempts = [event for event in events if event["event"] == "train_step"]
    elapsed = sum(max((event.get("elapsed_since_segment_start_seconds", 0.0)
                       for event in _events(path)), default=0.0) for path in logs)
    checkpoints = {event["path"]: event for event in events
                   if event["event"] == "checkpoint" and "path" in event}
    matching = [event for event in checkpoints.values() if event["step"] == committed_step]
    committed_elapsed = 0.0 if committed_step == 0 else None
    if matching:
        current = max(matching, key=lambda event: event["segment"])
        committed_elapsed = 0.0
        seen = set()
        while current is not None:
            relative = current["path"]
            checkpoint_path = output_dir / relative
            if relative in seen or not checkpoint_path.is_file() or _sha256(checkpoint_path) != current["sha256"]:
                raise ValueError("committed checkpoint lineage or hash is invalid")
            seen.add(relative)
            committed_elapsed += current["elapsed_since_segment_start_seconds"]
            lineage = json.loads((checkpoint_path.parent / "lineage.json").read_text(encoding="utf-8"))
            parent = lineage["parent_checkpoint"]
            if parent is not None and parent not in checkpoints:
                raise ValueError("committed checkpoint parent has no logged timing")
            current = checkpoints.get(parent) if parent is not None else None
    metadata_path = output_dir / "run_metadata.json"
    operational_wall = None
    if metadata_path.exists():
        started = json.loads(metadata_path.read_text(encoding="utf-8")).get("operational_started_at_utc")
        if started:
            operational_wall = (datetime.now(timezone.utc) -
                                datetime.fromisoformat(started.replace("Z", "+00:00"))).total_seconds()
    return {"committed_optimizer_steps": committed_step,
            "optimizer_attempts": len(attempts),
            "replayed_attempts": sum(event.get("replayed_attempt", False) for event in attempts),
            "observed_end_to_end_seconds": elapsed,
            "committed_history_seconds": committed_elapsed,
            "operational_wall_seconds": operational_wall}


class PilotInterruption(RuntimeError):
    """Intentional interruption after a bounded pilot optimizer attempt."""


def train(model, train_data, validation_data, tokenizer, config, output_dir, resume=None, device="cpu",
          max_optimizer_steps=None, interrupt_after_step=None, deadline=None,
          event_callback=None, operational_started_at_utc=None):
    """Train in immutable segments; only completed-epoch checkpoints commit progress."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    micro = config["micro_batch_size"]
    accumulation = config["gradient_accumulation_steps"]
    if min(micro, accumulation, config["epochs"], config["evaluation_interval_steps"]) < 1:
        raise ValueError("batch, epochs and evaluation interval must be positive")
    updates_per_epoch = math.ceil(math.ceil(len(train_data) / micro) / accumulation)
    if updates_per_epoch == 0 or len(validation_data) == 0:
        raise ValueError("empty training or validation dataset")
    planned_steps = updates_per_epoch * config["epochs"]
    exact_cap = config.get("exact_update_cap")
    if exact_cap is not None and (not isinstance(exact_cap, int) or not 1 <= exact_cap <= planned_steps):
        raise ValueError("invalid exact optimizer update cap")
    if exact_cap is not None and config.get("scheduler_total_steps") != exact_cap:
        raise ValueError("scheduler length must equal exact optimizer update cap")
    if max_optimizer_steps is not None and (max_optimizer_steps < 1 or
            (planned_steps if exact_cap is None else exact_cap) > max_optimizer_steps):
        raise ValueError("training plan exceeds optimizer step limit")
    if interrupt_after_step is not None and not 1 <= interrupt_after_step < planned_steps:
        raise ValueError("invalid pilot interruption step")
    mode = config.get("fine_tuning_mode", "full")
    apply_finetune_mode(model, mode)
    inventory = parameter_inventory(model)
    model.to(device)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad),
                                  lr=config["learning_rate"], weight_decay=config["weight_decay"])
    _validate_optimizer_parameters(model, optimizer)
    scheduler = make_scheduler(optimizer, config, config.get("scheduler_total_steps", planned_steps))
    config_path = output_dir / "run_config.json"
    metadata_path = output_dir / "run_metadata.json"
    run_id = output_dir.name
    metadata = {"run_id": run_id, "fine_tuning_mode": mode, **inventory,
                "hardware": config.get("hardware")}
    if exact_cap is not None:
        existing_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        metadata["operational_started_at_utc"] = existing_metadata.get(
            "operational_started_at_utc", operational_started_at_utc or _utc_now())
    segment_root = output_dir / "segments"
    if resume is None:
        if config_path.exists() or metadata_path.exists() or segment_root.exists():
            raise ValueError("existing run requires an explicit completed checkpoint")
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        start_epoch, global_step, parent_sha = 0, 0, None
    else:
        if not config_path.exists() or json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("run configuration mismatch")
        if metadata_path.exists() and json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
            raise ValueError("run fine-tuning mode or parameter inventory mismatch")
        if not metadata_path.exists() and mode != "full":
            raise ValueError("selective run metadata is missing")
        resume = Path(resume).resolve()
        if not resume.is_relative_to(segment_root.resolve()) or not resume.parent.name.startswith("segment-") or not resume.name.startswith("checkpoint_epoch_") or resume.suffix != ".pt":
            raise ValueError("resume must use a checkpoint from this run's segment directory")
        completed = sorted(segment_root.glob("segment-*/checkpoint_epoch_*.pt"))
        if not completed or resume not in completed:
            raise ValueError("resume checkpoint is missing")
        newest = max(completed, key=lambda p: (int(p.stem.removeprefix("checkpoint_epoch_")), p.parent.name))
        if resume != newest:
            raise ValueError("resume checkpoint is not the latest completed checkpoint")
        start_epoch, global_step = load_checkpoint(resume, model, optimizer, scheduler, config)
        if start_epoch < 1 or global_step != start_epoch * updates_per_epoch:
            raise ValueError("checkpoint epoch and optimizer step do not match completed training")
        parent_sha = _sha256(resume)
    if start_epoch > config["epochs"]:
        raise ValueError("checkpoint epoch exceeds configured epochs")
    if start_epoch == config["epochs"]:
        return {"global_step": global_step, "completed_epochs": start_epoch,
                "run_id": run_id, "fine_tuning_mode": mode,
                "trainable_parameters": inventory["trainable_parameters"],
                "frozen_parameters": inventory["frozen_parameters"],
                "progress": reconstruct_progress(output_dir, global_step)}
    if exact_cap is not None and global_step >= exact_cap:
        raise ValueError("completed update cap cannot be resumed")
    prior_segments = sorted(segment_root.glob("segment-*")) if segment_root.exists() else []
    prior_max_attempt = max((event["step"] for segment in prior_segments
                             for event in _events(segment / "train.jsonl") if event["event"] == "train_step"), default=0)
    segment_id = f"segment-{len(prior_segments):04d}"
    segment = segment_root / segment_id
    segment.mkdir(parents=True, exist_ok=False)
    (segment / "lineage.json").write_text(json.dumps({"segment": segment_id, "parent_checkpoint":
        str(resume.relative_to(output_dir)) if resume is not None else None,
        "parent_sha256": parent_sha, "start_epoch": start_epoch, "start_step": global_step,
        "run_id": run_id, "fine_tuning_mode": mode,
        "trainable_parameters": inventory["trainable_parameters"]}, indent=2) + "\n", encoding="utf-8")
    log_path = segment / "train.jsonl"
    def log(event):
        recorded = {"run_id": run_id, "fine_tuning_mode": mode,
                    "trainable_parameters": inventory["trainable_parameters"], **event}
        if exact_cap is not None:
            recorded["at_utc"] = _utc_now()
        _append(log_path, recorded)
        if event_callback is not None:
            event_callback(recorded)
    segment_start = time.perf_counter()
    validation_loader = DataLoader(validation_data, batch_size=micro, shuffle=False,
                                   collate_fn=lambda b: collate_code_pairs(b, tokenizer))
    if resume is None:
        majority = majority_class([r["label"] for r in train_data.records])
        majority_targets = [r["label"] for r in validation_data.records]
        baseline = classification_metrics(majority_targets, [majority] * len(majority_targets))
        (output_dir / "majority_validation.json").write_text(json.dumps({"majority_class_id": majority, "metrics": baseline}, indent=2), encoding="utf-8")
    best = None
    reached = {}
    parent_committed_seconds = 0.0
    if exact_cap is not None and resume is not None:
        parent_committed_seconds = reconstruct_progress(output_dir, global_step)["committed_history_seconds"]
        if parent_committed_seconds is None:
            raise ValueError("resumed checkpoint has no reconstructible committed timing")
        prior_events = [event for prior in prior_segments for event in _events(prior / "train.jsonl")]
        valid_best = [event["best"] for event in prior_events if event["event"] == "best_validation"
                      and event["step"] <= global_step and
                      (output_dir / event["best"]["path"]).is_file() and
                      _sha256(output_dir / event["best"]["path"]) == event["best"]["sha256"]]
        if valid_best:
            best = max(valid_best, key=lambda item: (item["macro_f1"], -item["step"]))
            (output_dir / "best_validation.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
        else:
            (output_dir / "best_validation.json").write_text("null\n", encoding="utf-8")
        for event in prior_events:
            if event["event"] == "target_reached" and event["step"] <= global_step:
                reached.setdefault(str(event["target"]), event["reach"])
        (output_dir / "target_reach.json").write_text(json.dumps(reached, indent=2) + "\n", encoding="utf-8")

    def validate_and_record(step):
        nonlocal best
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        metrics = evaluate(model, validation_loader, device, segment / f"validation_step_{step}.jsonl")
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        completed_at = datetime.now(timezone.utc)
        completed_perf = time.perf_counter()
        duration = completed_perf - start
        validation_elapsed = completed_perf - segment_start
        log({"event": "validation", "segment": segment_id, "step": step,
             "metrics": metrics, "validation_seconds": duration,
             "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None,
             "peak_gpu_memory_reserved_bytes": torch.cuda.max_memory_reserved(device) if str(device).startswith("cuda") else None,
             "elapsed_since_segment_start_seconds": validation_elapsed})
        if exact_cap is not None:
            score = metrics["macro_f1"]
            for target in config.get("validation_targets", []):
                key = str(target)
                if key not in reached and score >= target:
                    started = datetime.fromisoformat(metadata["operational_started_at_utc"].replace("Z", "+00:00"))
                    reach = {"step": step, "macro_f1": score,
                             "elapsed_seconds": (completed_at - started).total_seconds(),
                             "committed_history_seconds": parent_committed_seconds + validation_elapsed,
                             "validation_end_utc": completed_at.isoformat().replace("+00:00", "Z")}
                    reached[key] = reach
                    (output_dir / "target_reach.json").write_text(json.dumps(reached, indent=2) + "\n", encoding="utf-8")
                    log({"event": "target_reached", "segment": segment_id, "step": step,
                         "target": target, "reach": reach,
                         "elapsed_since_segment_start_seconds": validation_elapsed})
            if best is None or score > best["macro_f1"]:
                path = segment / f"best_step_{step}.pt"
                temporary = path.with_suffix(".pt.tmp")
                if path.exists() or temporary.exists():
                    raise ValueError("best-validation weight artifact already exists")
                write_start = time.perf_counter()
                torch.save(model.state_dict(), temporary)
                os.replace(temporary, path)
                write_seconds = time.perf_counter() - write_start
                hash_start = time.perf_counter()
                weight_sha = _sha256(path)
                hash_seconds = time.perf_counter() - hash_start
                best = {"step": step, "macro_f1": score, "rounded_macro_f1": round(score, 6),
                        "path": str(path.relative_to(output_dir)), "sha256": weight_sha}
                (output_dir / "best_validation.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
                log({"event": "best_validation", "segment": segment_id, "step": step,
                     "best": best, "checkpoint_write_seconds": write_seconds,
                     "hash_seconds": hash_seconds,
                     "elapsed_since_segment_start_seconds": time.perf_counter() - segment_start})
        model.train()
        return metrics
    try:
        for epoch in range(start_epoch, config["epochs"]):
            generator = torch.Generator().manual_seed(config["seed"] + epoch)
            loader = DataLoader(train_data, batch_size=micro, shuffle=True, generator=generator,
                                collate_fn=lambda b: collate_code_pairs(b, tokenizer))
            iterator = iter(loader)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            batches = len(loader)
            update_compute_seconds = 0.0
            update_data_seconds = 0.0
            window_losses = []
            for batch_number in range(batches):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("pilot training deadline reached")
                fetch_start = time.perf_counter()
                batch = next(iterator)  # Fetch and collation are outside compute timing.
                fetch_seconds = time.perf_counter() - fetch_start
                if batch_number % accumulation == 0:
                    update_compute_seconds = 0.0
                    update_data_seconds = 0.0
                    window_losses = []
                    if str(device).startswith("cuda"):
                        torch.cuda.reset_peak_memory_stats(device)
                update_data_seconds += fetch_seconds
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(device)
                compute_start = time.perf_counter()
                window_start = (batch_number // accumulation) * accumulation
                window_size = min(accumulation, batches - window_start)
                result = model(input_ids=batch["input_ids"].to(device),
                               attention_mask=batch["attention_mask"].to(device), labels=batch["labels"].to(device))
                if not torch.isfinite(result.loss).all():
                    raise FloatingPointError("non-finite training loss")
                window_losses.append(float(result.loss.detach().cpu()))
                window_examples = min(window_size * micro, len(train_data) - window_start * micro)
                (result.loss * batch["labels"].numel() / window_examples).backward()
                update_due = (batch_number + 1) % accumulation == 0 or batch_number + 1 == batches
                if update_due:
                    if max_optimizer_steps is not None and global_step >= max_optimizer_steps:
                        raise RuntimeError("optimizer step limit reached")
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("pilot training deadline reached")
                    learning_rate_used = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(device)
                update_compute_seconds += time.perf_counter() - compute_start
                if update_due:
                    global_step += 1
                    log({"event": "train_step", "segment": segment_id,
                        "epoch": epoch + 1, "step": global_step,
                        "replayed_attempt": global_step <= prior_max_attempt,
                        "loss_last_microbatch": float(result.loss.detach().cpu()),
                        "loss_microbatches": window_losses,
                        "learning_rate": learning_rate_used,
                        "update_compute_seconds": update_compute_seconds,
                        "update_data_seconds": update_data_seconds,
                        "elapsed_since_segment_start_seconds": time.perf_counter() - segment_start,
                        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None,
                        "peak_gpu_memory_reserved_bytes": torch.cuda.max_memory_reserved(device) if str(device).startswith("cuda") else None})
                    if global_step % config["evaluation_interval_steps"] == 0 or global_step == exact_cap:
                        validate_and_record(global_step)
                    if global_step == interrupt_after_step:
                        raise PilotInterruption(f"intentional interruption at step {global_step}")
                    if exact_cap is not None and global_step == exact_cap:
                        break
            completed_epoch = global_step == (epoch + 1) * updates_per_epoch
            if global_step % config["evaluation_interval_steps"] != 0 and (completed_epoch or global_step == exact_cap):
                if global_step != exact_cap:
                    validate_and_record(global_step)
            checkpoint = segment / (f"checkpoint_epoch_{epoch + 1}.pt" if completed_epoch else f"checkpoint_update_{global_step}.pt")
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
            write_start = time.perf_counter()
            save_checkpoint(checkpoint, model, optimizer, scheduler, epoch + 1 if completed_epoch else epoch,
                            global_step, config, segment_id, parent_sha, complete_epoch=completed_epoch)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
            write_seconds = time.perf_counter() - write_start
            hash_start = time.perf_counter()
            checkpoint_sha = _sha256(checkpoint)
            hash_seconds = time.perf_counter() - hash_start
            log({"event": "checkpoint", "segment": segment_id, "epoch": epoch + 1,
                "step": global_step, "sha256": checkpoint_sha,
                "path": str(checkpoint.relative_to(output_dir)), "complete_epoch": completed_epoch,
                "checkpoint_write_seconds": write_seconds, "hash_seconds": hash_seconds,
                "elapsed_since_segment_start_seconds": time.perf_counter() - segment_start})
            if exact_cap is not None and global_step == exact_cap:
                break
        log({"event": "segment_end", "segment": segment_id, "step": global_step,
            "elapsed_since_segment_start_seconds": time.perf_counter() - segment_start})
        if exact_cap is not None and global_step == exact_cap:
            target_summary = {str(target): ({"status": "reached", **reached[str(target)]}
                                             if str(target) in reached else {"status": "unreached"})
                              for target in config.get("validation_targets", [])}
            (output_dir / "target_reach.json").write_text(json.dumps(target_summary, indent=2) + "\n", encoding="utf-8")
    except BaseException as exc:
        log({"event": "interrupted", "segment": segment_id, "step_attempted": global_step,
            "error_type": type(exc).__name__, "error": str(exc),
            "elapsed_since_segment_start_seconds": time.perf_counter() - segment_start})
        raise
    return {"global_step": global_step, "completed_epochs": epoch + (1 if completed_epoch else 0),
            "run_id": run_id, "fine_tuning_mode": mode,
            "trainable_parameters": inventory["trainable_parameters"],
            "frozen_parameters": inventory["frozen_parameters"],
            "progress": reconstruct_progress(output_dir, global_step)}
