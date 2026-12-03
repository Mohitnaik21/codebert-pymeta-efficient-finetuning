"""CPU verification of exact selective-layer behavior without pretrained weights."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import RobertaConfig, RobertaForSequenceClassification

from test_phase2 import tiny_model, tiny_tokenizer
from pymeta_phase1.p2 import load_config, validate_cuda_gpu
from pymeta_phase1.tokenization import CodePairDataset
from pymeta_phase1.training import (FINETUNE_MODES, apply_finetune_mode,
                                    load_checkpoint, make_scheduler, parameter_inventory,
                                    PilotInterruption, train)

ROOT = Path(__file__).resolve().parents[1]


def compact_model():
    return RobertaForSequenceClassification(RobertaConfig(
        vocab_size=8, hidden_size=8, num_hidden_layers=12, num_attention_heads=2,
        intermediate_size=16, num_labels=14, max_position_embeddings=64,
        pad_token_id=0, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        classifier_dropout=0.0))


def rows(count):
    return [{"student_code": "x x", "reference_code": "y", "label": i % 2,
             "row_index": i} for i in range(count)]


def config(mode, **changes):
    return {"seed": 17, "epochs": 2, "micro_batch_size": 2,
            "gradient_accumulation_steps": 1, "evaluation_interval_steps": 1,
            "learning_rate": .01, "weight_decay": 0.0, "schedule": "constant",
            "warmup_steps": 0, "fine_tuning_mode": mode} | changes


def selected_names(model, mode):
    if mode == "full":
        return {name for name, _ in model.named_parameters()}
    return {name for name, _ in model.named_parameters()
            if name.startswith("classifier.") or any(
                name.startswith(f"roberta.encoder.layer.{index}.") for index in FINETUNE_MODES[mode])}


class Phase4Tests(unittest.TestCase):
    def test_exact_freezing_gradients_updates_and_optimizer(self):
        tokenizer = tiny_tokenizer()
        encoded = tokenizer("x x", "y", return_tensors="pt")
        for mode in FINETUNE_MODES:
            with self.subTest(mode=mode):
                torch.manual_seed(19)
                model = apply_finetune_mode(compact_model(), mode)
                expected = selected_names(model, mode)
                actual = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
                self.assertEqual(actual, expected)
                inventory = parameter_inventory(model)
                self.assertEqual(set(inventory["trainable_parameter_names"]), expected)
                self.assertEqual(inventory["total_parameters"],
                                 inventory["trainable_parameters"] + inventory["frozen_parameters"])
                before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
                optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                               lr=.1, weight_decay=0)
                self.assertEqual([id(p) for group in optimizer.param_groups for p in group["params"]],
                                 [id(p) for p in model.parameters() if p.requires_grad])
                loss = model(**encoded, labels=torch.tensor([1])).loss
                loss.backward()
                for name, parameter in model.named_parameters():
                    self.assertEqual(parameter.grad is not None, name in expected, name)
                optimizer.step()
                for name, parameter in model.named_parameters():
                    if name not in expected:
                        self.assertTrue(torch.equal(before[name], parameter), name)
                for index in (range(12) if mode == "full" else FINETUNE_MODES[mode]):
                    prefix = f"roberta.encoder.layer.{index}."
                    self.assertTrue(any(not torch.equal(before[name], parameter)
                                        for name, parameter in model.named_parameters()
                                        if name.startswith(prefix)), prefix)
                self.assertTrue(any(not torch.equal(before[name], parameter)
                                    for name, parameter in model.named_parameters()
                                    if name.startswith("classifier.")))
                if mode == "full":
                    self.assertFalse(torch.equal(before["roberta.embeddings.word_embeddings.weight"],
                                                 model.roberta.embeddings.word_embeddings.weight))
                else:
                    self.assertTrue(torch.equal(before["roberta.embeddings.word_embeddings.weight"],
                                                model.roberta.embeddings.word_embeddings.weight))

    def test_mode_checkpoint_resume_and_artifact_schema(self):
        tokenizer = tiny_tokenizer()
        training = CodePairDataset(rows(2), tokenizer, 16)
        validation = CodePairDataset(rows(2), tokenizer, 16)
        schemas = []
        for mode in FINETUNE_MODES:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=ROOT) as temp:
                output = Path(temp) / f"p4-{mode}-smoke"
                cfg = config(mode, epochs=3)
                model = compact_model()
                with self.assertRaises(PilotInterruption):
                    train(model, training, validation, tokenizer, cfg, output,
                          max_optimizer_steps=3, interrupt_after_step=2)
                metadata = json.loads((output / "run_metadata.json").read_text())
                self.assertEqual(metadata["run_id"], output.name)
                self.assertEqual(metadata["fine_tuning_mode"], mode)
                checkpoint = output / "segments/segment-0000/checkpoint_epoch_1.pt"
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                self.assertEqual(state["fine_tuning_mode"], mode)
                self.assertEqual(state["trainable_parameter_names"], metadata["trainable_parameter_names"])
                self.assertEqual(len(state["optimizer"]["param_groups"][0]["params"]),
                                 len(metadata["trainable_parameter_names"]))
                self.assertEqual(len(state["optimizer"]["state"]),
                                 len(metadata["trainable_parameter_names"]))
                events = [json.loads(line) for line in
                          (output / "segments/segment-0000/train.jsonl").read_text().splitlines()]
                self.assertTrue(all(event["fine_tuning_mode"] == mode and
                                    event["trainable_parameters"] == metadata["trainable_parameters"]
                                    for event in events))
                step = next(event for event in events if event["event"] == "train_step")
                schemas.append(set(step))
                self.assertIn("update_compute_seconds", step)
                self.assertIn("peak_gpu_memory_bytes", step)
                validation_row = json.loads((output / "segments/segment-0000/validation_step_1.jsonl")
                                            .read_text().splitlines()[0])
                self.assertEqual(set(validation_row), {"row_index", "target", "prediction"})
                with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                    train(compact_model(), training, validation, tokenizer,
                          config("last2" if mode != "last2" else "full"), output,
                          resume=checkpoint)
                if mode != "full":
                    selected_model = apply_finetune_mode(compact_model(), mode)
                    wrong_optimizer = torch.optim.AdamW(selected_model.parameters(), lr=.01)
                    scheduler = make_scheduler(wrong_optimizer, cfg, 3)
                    with self.assertRaisesRegex(ValueError, "optimizer parameters differ"):
                        load_checkpoint(checkpoint, selected_model, wrong_optimizer, scheduler, cfg)
                metadata_path = output / "run_metadata.json"
                original_metadata = metadata_path.read_bytes()
                metadata_path.write_text(json.dumps(metadata | {"run_id": "other"}))
                with self.assertRaisesRegex(ValueError, "run fine-tuning mode or parameter inventory"):
                    train(compact_model(), training, validation, tokenizer, cfg,
                          output, resume=checkpoint)
                metadata_path.write_bytes(original_metadata)
                resumed = train(compact_model(), training, validation, tokenizer, cfg,
                                output, resume=checkpoint, max_optimizer_steps=3)
                self.assertEqual(resumed["global_step"], 3)
                self.assertEqual(resumed["fine_tuning_mode"], mode)
                self.assertEqual(metadata["trainable_parameters"], resumed["trainable_parameters"])
                self.assertTrue((output / "segments/segment-0001/checkpoint_epoch_3.pt").exists())
        self.assertTrue(all(schema == schemas[0] for schema in schemas))

    def test_logged_learning_rate_is_optimizer_update_rate(self):
        tokenizer = tiny_tokenizer()
        training = CodePairDataset(rows(4), tokenizer, 16)
        validation = CodePairDataset(rows(2), tokenizer, 16)
        used = []
        original_step = torch.optim.AdamW.step

        def capture(optimizer, *args, **kwargs):
            used.append(optimizer.param_groups[0]["lr"])
            return original_step(optimizer, *args, **kwargs)

        with tempfile.TemporaryDirectory(dir=ROOT) as temp, patch.object(torch.optim.AdamW, "step", capture):
            train(tiny_model(), training, validation, tokenizer,
                  config("full", epochs=1, micro_batch_size=1, schedule="linear",
                         evaluation_interval_steps=4), temp)
            events = [json.loads(line) for line in
                      (Path(temp) / "segments/segment-0000/train.jsonl").read_text().splitlines()]
            logged = [event["learning_rate"] for event in events if event["event"] == "train_step"]
            self.assertEqual(len(logged), 4)
            for actual, expected in zip(logged, used):
                self.assertAlmostEqual(actual, expected)
            for actual, expected in zip(logged, [.01, .0075, .005, .0025]):
                self.assertAlmostEqual(actual, expected)

    def test_invalid_mode_architecture_and_gpu_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported fine-tuning mode"):
            apply_finetune_mode(compact_model(), "other")
        with self.assertRaisesRegex(ValueError, "12 encoder layers"):
            apply_finetune_mode(tiny_model(), "last2")
        with self.assertRaisesRegex(ValueError, "expected-gpu-name"):
            validate_cuda_gpu(None)
        with (patch("torch.version.cuda", "12.8"),
              patch("torch.cuda.is_available", return_value=True),
              patch("torch.cuda.device_count", return_value=1),
              patch("torch.cuda.get_device_properties",
                    return_value=SimpleNamespace(name="NVIDIA L40", total_memory=46 * 1024**3))):
            self.assertEqual(validate_cuda_gpu("NVIDIA L40")["gpu_vram_bytes"], 46 * 1024**3)
            with self.assertRaisesRegex(RuntimeError, "actual GPU model"):
                validate_cuda_gpu("NVIDIA A40")
        base = load_config(ROOT)
        self.assertEqual((base["micro_batch_size"], base["gradient_accumulation_steps"],
                          base["num_labels"], base["max_length"]), (8, 4, 14, 512))
        inventory = json.loads((ROOT / "audit/p4_parameter_inventory.json").read_text())
        self.assertEqual(inventory["model_revision"], base["model_revision"])
        self.assertEqual([inventory["modes"][mode]["trainable_parameters"] for mode in FINETUNE_MODES],
                         [124656398, 28952846, 14777102])


if __name__ == "__main__":
    unittest.main()
