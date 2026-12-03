"""Locked Phase 5 scheduling, matrix, selection, and partial-boundary CPU checks."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from test_phase2 import tiny_model, tiny_tokenizer
from test_phase4 import compact_model, rows
from pymeta_phase1.experiments import (MODES, RATES, init_registry, matrix,
                                       require_test_approval, select_rates, transition)
from pymeta_phase1.pipeline import sha256
from pymeta_phase1.tokenization import CodePairDataset
from pymeta_phase1.training import PilotInterruption, planned_evaluation_steps, set_seed, train
from pymeta_phase1.training import evaluate
from pymeta_phase1.p5 import failure_evidence, provenance
from pymeta_phase1.p5_feasibility import finalize_system_check
from pymeta_phase1.p5_feasibility import plan

ROOT = Path(__file__).resolve().parents[1]


class Phase5Tests(unittest.TestCase):
    def test_locked_matrix_and_exact_65_evaluations(self):
        plan = matrix(ROOT)
        self.assertEqual((len(plan["tuning"]), len(plan["confirmation"])), (18, 9))
        self.assertEqual(len({r["run_id"] for part in ("tuning", "confirmation") for r in plan[part]}), 27)
        schedule = planned_evaluation_steps(38877, 8, 4, 5, 6050, 100)
        self.assertEqual(len(schedule), 65)
        self.assertEqual(schedule[-5:], [5700, 5800, 5900, 6000, 6050])
        self.assertEqual([1215, 2430, 3645, 4860], [s for s in schedule if s % 1215 == 0])
        self.assertEqual(plan["config_sha256"], sha256(ROOT / "config_p5.json"))

    def test_selection_six_decimal_and_lower_learning_rate_tie(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.json"
            registry = {r["run_id"]: {**r, "status": "completed", "best_macro_f1": .3}
                        for r in matrix(ROOT)["tuning"]}
            for r in matrix(ROOT)["tuning"]:
                if r["mode"] == "last4" and r["learning_rate"] == "5e-5":
                    registry[r["run_id"]]["best_macro_f1"] = .4000004
                if r["mode"] == "last4" and r["learning_rate"] == "1e-4":
                    registry[r["run_id"]]["best_macro_f1"] = .4000003
            path.write_text(json.dumps(registry), encoding="utf-8")
            selected = select_rates(ROOT, path)
            self.assertEqual(selected["last4"]["learning_rate"], "5e-5")
            self.assertEqual(selected["full"]["learning_rate"], "1e-5")
            registry[next(iter(registry))]["status"] = "interrupted"
            path.write_text(json.dumps(registry), encoding="utf-8")
            with self.assertRaises(ValueError):
                select_rates(ROOT, path)

    def test_divergence_is_terminal_but_not_a_selection_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.json"
            registry = {row["run_id"]: {**row, "status": "completed", "best_macro_f1": .3}
                        for row in matrix(ROOT)["tuning"]}
            failed = matrix(ROOT)["tuning"][0]["run_id"]
            registry[failed].update(status="diverged", error_type="FloatingPointError",
                                    last_validation={"step": 100, "macro_f1": .4},
                                    consumed_resources={"optimizer_attempts": 101})
            path.write_text(json.dumps(registry), encoding="utf-8")
            selected = select_rates(ROOT, path)
            self.assertEqual(selected["full"]["learning_rate"], "2e-5")
            self.assertEqual(selected["full"]["diverged_runs"][0]["run_id"], failed)
            for row in matrix(ROOT)["tuning"]:
                if row["mode"] == "last2":
                    registry[row["run_id"]]["status"] = "diverged"
            path.write_text(json.dumps(registry), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no completed tuning candidate for last2"):
                select_rates(ROOT, path)

    def test_registry_and_test_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.json"
            path.write_text(json.dumps({"r": {"status": "planned"}}), encoding="utf-8")
            transition(path, "r", "planned", "running")
            with self.assertRaises(ValueError):
                transition(path, "r", "running", "completed", global_step=6049)
            selection = Path(temp) / "selection.json"
            selection.write_text(json.dumps({"coordinator_approved": False, "modes": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                require_test_approval(selection, sha256(selection))
            with self.assertRaises(ValueError):
                require_test_approval(selection, "0" * 64)

    def test_bounded_feasibility_specs(self):
        for mode in MODES:
            self.assertEqual(plan("feasibility", mode),
                             {"train_rows": 1600, "validation_rows": 4909, "epochs": 1,
                              "micro": 8, "accumulation": 4, "cap": 50, "interval": 50})
        self.assertEqual(plan("determinism", "last2")["cap"], 20)
        for mode in ("last4", "last2"):
            spec = plan("recovery", mode)
            self.assertEqual((spec["train_rows"], spec["validation_rows"], spec["micro"],
                              spec["accumulation"], spec["cap"]), (32, 32, 4, 4, 4))
        with self.assertRaises(ValueError):
            plan("determinism", "full")

    def test_partial_epoch_checkpoint_and_best_artifacts(self):
        tok = tiny_tokenizer()
        train_data = CodePairDataset(rows(8), tok, 16)
        validation_data = CodePairDataset(rows(4), tok, 16)
        config = {"seed": 17, "epochs": 2, "micro_batch_size": 2,
                  "gradient_accumulation_steps": 1, "evaluation_interval_steps": 3,
                  "learning_rate": .001, "weight_decay": 0.0, "schedule": "linear",
                  "warmup_steps": 0, "fine_tuning_mode": "full", "exact_update_cap": 6,
                  "scheduler_total_steps": 6, "validation_targets": [.2],
                  "require_mode_inventory": True}
        with tempfile.TemporaryDirectory() as temp:
            set_seed(17)
            outcome = train(tiny_model(), train_data, validation_data, tok, config, Path(temp) / "run")
            self.assertEqual((outcome["global_step"], outcome["completed_epochs"]), (6, 1))
            run = Path(temp) / "run"
            events = [json.loads(line) for line in (run / "segments/segment-0000/train.jsonl").read_text().splitlines()]
            self.assertEqual([e["step"] for e in events if e["event"] == "validation"], [3, 4, 6])
            self.assertTrue(all(e["update_data_seconds"] >= 0 for e in events if e["event"] == "train_step"))
            final = run / "segments/segment-0000/checkpoint_update_6.pt"
            state = torch.load(final, map_location="cpu", weights_only=False)
            self.assertFalse(state["complete_epoch"])
            self.assertEqual(state["global_step"], 6)
            best = json.loads((run / "best_validation.json").read_text())
            self.assertEqual(sha256(run / best["path"]), best["sha256"])
            self.assertIn("committed_history_seconds", outcome["progress"])
            self.assertIn("operational_wall_seconds", outcome["progress"])
            with self.assertRaises(ValueError):
                train(tiny_model(), train_data, validation_data, tok, config, run, resume=final)

    def test_selective_recovery_procedure_on_compact_cpu_model(self):
        tok = tiny_tokenizer()
        training = CodePairDataset(rows(32), tok, 16)
        validation = CodePairDataset(rows(32), tok, 16)
        for mode in ("last4", "last2"):
            config = {"seed": 17, "epochs": 2, "micro_batch_size": 4,
                      "gradient_accumulation_steps": 4, "evaluation_interval_steps": 1,
                      "learning_rate": .001, "weight_decay": 0.0, "schedule": "linear",
                      "warmup_steps": 0, "fine_tuning_mode": mode, "exact_update_cap": 4,
                      "scheduler_total_steps": 4, "require_mode_inventory": True}
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                set_seed(17)
                model = compact_model()
                run = Path(temp) / "run"
                with self.assertRaises(PilotInterruption):
                    train(model, training, validation, tok, config, run, interrupt_after_step=3)
                checkpoint = run / "segments/segment-0000/checkpoint_epoch_1.pt"
                set_seed(17)
                resumed = compact_model()
                outcome = train(resumed, training, validation, tok, config, run, resume=checkpoint)
                history = [json.loads(line) for path in sorted((run / "segments").glob("*/train.jsonl"))
                           for line in path.read_text().splitlines()]
                attempts = [event for event in history if event["event"] == "train_step"]
                self.assertEqual((outcome["global_step"], len(attempts), sum(e["replayed_attempt"] for e in attempts)),
                                 (4, 5, 1))
                first, replay = [e for e in attempts if e["step"] == 3]
                self.assertEqual(first["loss_microbatches"], replay["loss_microbatches"])
                lineage = json.loads((run / "segments/segment-0001/lineage.json").read_text())
                self.assertEqual(lineage["parent_sha256"], sha256(checkpoint))
                self.assertLess(outcome["progress"]["committed_history_seconds"],
                                outcome["progress"]["observed_end_to_end_seconds"])
                self.assertGreater(outcome["progress"]["committed_history_seconds"], 0)
                checkpoint_events = [event for event in history if event["event"] == "checkpoint"]
                self.assertAlmostEqual(outcome["progress"]["committed_history_seconds"],
                                       sum(event["elapsed_since_segment_start_seconds"]
                                           for event in checkpoint_events))
                self.assertGreater(outcome["progress"]["operational_wall_seconds"],
                                   outcome["progress"]["committed_history_seconds"])

    def test_exact_best_score_and_target_precedes_best_write(self):
        tok = tiny_tokenizer()
        training = CodePairDataset(rows(4), tok, 16)
        validation = CodePairDataset(rows(2), tok, 16)
        config = {"seed": 17, "epochs": 1, "micro_batch_size": 2,
                  "gradient_accumulation_steps": 1, "evaluation_interval_steps": 1,
                  "learning_rate": .001, "weight_decay": 0.0, "schedule": "linear",
                  "warmup_steps": 0, "fine_tuning_mode": "full", "exact_update_cap": 2,
                  "scheduler_total_steps": 2, "validation_targets": [.2],
                  "require_mode_inventory": True}
        import pymeta_phase1.training as training_module
        original_save = training_module.torch.save
        def slow_best(value, destination):
            if "best_step_" in str(destination):
                time.sleep(.02)
            return original_save(value, destination)
        def scored(model, loader, device, output_path):
            score = .2000001 if "step_1" in str(output_path) else .2000002
            Path(output_path).write_text("synthetic\n", encoding="utf-8")
            return {"macro_f1": score}
        with tempfile.TemporaryDirectory() as temp, patch.object(training_module, "evaluate", side_effect=scored), patch.object(training_module.torch, "save", side_effect=slow_best):
            set_seed(17)
            train(tiny_model(), training, validation, tok, config, Path(temp) / "run")
            run = Path(temp) / "run"
            events = [json.loads(line) for line in (run / "segments/segment-0000/train.jsonl").read_text().splitlines()]
            best = json.loads((run / "best_validation.json").read_text())
            reach = json.loads((run / "target_reach.json").read_text())["0.2"]
            self.assertEqual(best["step"], 2)
            self.assertEqual(reach["step"], 1)
            first_best_write = next(event for event in events if event["event"] == "best_validation")
            self.assertLess(reach["committed_history_seconds"], first_best_write["elapsed_since_segment_start_seconds"])
            self.assertGreater(first_best_write["checkpoint_write_seconds"], .015)

    def test_test_logits_artifact_and_environment_rejection(self):
        tok = tiny_tokenizer()
        dataset = CodePairDataset(rows(2), tok, 16)
        from torch.utils.data import DataLoader
        from pymeta_phase1.tokenization import collate_code_pairs
        loader = DataLoader(dataset, batch_size=2, collate_fn=lambda batch: collate_code_pairs(batch, tok))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.jsonl"
            metrics = evaluate(tiny_model(), loader, "cpu", path, include_logits=True)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(len(records[0]["logits"]), 14)
            self.assertEqual(sum(row["target"] == row["prediction"] for row in records) / 2, metrics["accuracy"])
        with patch("pymeta_phase1.p5.subprocess.run") as run:
            run.return_value.stdout = "595.112.07\n"
            with self.assertRaisesRegex(RuntimeError, "approved Phase 3"):
                provenance({"gpu_name": "NVIDIA L40"})

    def test_divergence_evidence_and_unsuccessful_system_check(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segment = root / "run/segments/segment-0000"
            segment.mkdir(parents=True)
            events = [{"event": "train_step", "step": 1, "update_compute_seconds": .2,
                       "update_data_seconds": .1, "peak_gpu_memory_bytes": 100,
                       "peak_gpu_memory_reserved_bytes": 200,
                       "elapsed_since_segment_start_seconds": .4},
                      {"event": "validation", "step": 1, "metrics": {"macro_f1": .2},
                       "validation_seconds": .3, "elapsed_since_segment_start_seconds": .7},
                      {"event": "interrupted", "step_attempted": 2,
                       "elapsed_since_segment_start_seconds": .8}]
            (segment / "train.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
            evidence = failure_evidence(root / "run")
            self.assertEqual(evidence["validation_history"], [{"step": 1, "macro_f1": .2}])
            self.assertEqual(evidence["consumed_resources"]["optimizer_attempts"], 1)
            self.assertEqual(evidence["consumed_resources"]["observed_end_to_end_seconds"], .8)
            with self.assertRaisesRegex(RuntimeError, "unsuccessful"):
                finalize_system_check(root / "failed", {"status": "recovery_mismatch"}, root, {})
            self.assertEqual(json.loads((root / "failed/result.json").read_text())["status"],
                             "recovery_mismatch")
            self.assertFalse((root / "runs/p5_gpu_lock.json").exists())

    def test_loss_sequence_capture_repeats_on_cpu(self):
        tok = tiny_tokenizer()
        training = CodePairDataset(rows(8), tok, 16)
        validation = CodePairDataset(rows(4), tok, 16)
        config = {"seed": 17, "epochs": 1, "micro_batch_size": 2,
                  "gradient_accumulation_steps": 1, "evaluation_interval_steps": 4,
                  "learning_rate": .001, "weight_decay": 0.0, "schedule": "linear",
                  "warmup_steps": 0, "fine_tuning_mode": "full", "exact_update_cap": 4,
                  "scheduler_total_steps": 4, "require_mode_inventory": True}
        with tempfile.TemporaryDirectory() as temp:
            histories = []
            for repeat in (1, 2):
                set_seed(17)
                train(tiny_model(dropout=.2), training, validation, tok, config,
                      Path(temp) / f"repeat{repeat}")
                events = [json.loads(line) for line in (Path(temp) / f"repeat{repeat}/segments/segment-0000/train.jsonl").read_text().splitlines()]
                histories.append([e["loss_microbatches"] for e in events if e["event"] == "train_step"])
            self.assertEqual(len(histories[0]), 4)
            self.assertEqual(histories[0], histories[1])


if __name__ == "__main__":
    unittest.main()
