"""CPU checks of the bounded pilot; no pretrained weights are downloaded."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os

from test_phase2 import tiny_model, tiny_tokenizer
from pymeta_phase1.pilot import pilot_config, prepare, select_rows, verify_gpu
from pymeta_phase1.tokenization import CodePairDataset
from pymeta_phase1.training import PilotInterruption, set_seed, train

ROOT = Path(__file__).resolve().parents[1]


class PilotTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "data/raw/train.csv").exists(), "requires separately licensed PyMETA files")
    def test_locked_pilot_bounds_and_selection(self):
        base, pilot = pilot_config(ROOT)
        self.assertEqual(base["approved_manifest_sha256"],
                         "91815252d97463050c6cf7e08f4ba91a9bb22527a7189100747f077addeea6bc")
        self.assertEqual((pilot["train_rows"], pilot["validation_rows"],
                          pilot["maximum_committed_optimizer_steps"]), (32, 32, 4))
        rows = [{"row_index": n} for n in range(100)]
        chosen = select_rows(rows, 32, pilot["selection_seed"])
        self.assertEqual(chosen, select_rows(list(reversed(rows)), 32, pilot["selection_seed"]))
        self.assertEqual(len({r["row_index"] for r in chosen}), 32)
        with self.assertRaises(ValueError):
            select_rows(rows + [rows[0]], 32, 1)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            (root / "config_p2.json").write_bytes((ROOT / "config_p2.json").read_bytes())
            changed = dict(pilot, train_rows=32000)
            (root / "config_p3_pilot.json").write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                pilot_config(root)
        selected, evidence = prepare(ROOT)
        measured = json.loads((ROOT / "audit/p3_pilot_selection.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence, measured)
        self.assertEqual(set(selected), {"train", "validation"})

    def test_cpu_host_rejected_before_execution(self):
        _, pilot = pilot_config(ROOT)
        with patch("pymeta_phase1.pilot.torch.cuda.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                verify_gpu(pilot)

    def test_selected_gpu_identity_and_measured_vram(self):
        _, pilot = pilot_config(ROOT)
        expected_bytes = 48 * 1024**3
        with (patch("pymeta_phase1.pilot.torch.version.cuda", "12.8"),
              patch("pymeta_phase1.pilot.torch.cuda.is_available", return_value=True),
              patch("pymeta_phase1.pilot.torch.cuda.device_count", return_value=1),
              patch("pymeta_phase1.pilot.torch.cuda.get_device_properties",
                    return_value=SimpleNamespace(name="NVIDIA A40", total_memory=expected_bytes))):
            self.assertEqual(verify_gpu(pilot)["gpu_vram_bytes"], expected_bytes)
        with (patch("pymeta_phase1.pilot.torch.version.cuda", "12.8"),
              patch("pymeta_phase1.pilot.torch.cuda.is_available", return_value=True),
              patch("pymeta_phase1.pilot.torch.cuda.device_count", return_value=1),
              patch("pymeta_phase1.pilot.torch.cuda.get_device_properties",
                    return_value=SimpleNamespace(name="NVIDIA A40 variant", total_memory=expected_bytes))):
            with self.assertRaisesRegex(RuntimeError, "selected pilot requirement"):
                verify_gpu(pilot)
        with (patch.dict(os.environ, {"P3_SELECTED_GPU_NAME": "NVIDIA L40"}),
              patch("pymeta_phase1.pilot.torch.version.cuda", "12.8"),
              patch("pymeta_phase1.pilot.torch.cuda.is_available", return_value=True),
              patch("pymeta_phase1.pilot.torch.cuda.device_count", return_value=1),
              patch("pymeta_phase1.pilot.torch.cuda.get_device_properties",
                    return_value=SimpleNamespace(name="NVIDIA L40", total_memory=expected_bytes))):
            self.assertEqual(verify_gpu(pilot)["selected_gpu_name"], "NVIDIA L40")

    def test_bounded_recovery_and_step_limit(self):
        tokenizer = tiny_tokenizer()
        rows = [{"student_code": "x", "reference_code": "y", "label": i % 2,
                 "row_index": i} for i in range(32)]
        training = CodePairDataset(rows, tokenizer, 16)
        validation = CodePairDataset(rows[:4], tokenizer, 16)
        config = {"seed": 17, "epochs": 2, "micro_batch_size": 4,
                  "gradient_accumulation_steps": 4, "evaluation_interval_steps": 1,
                  "learning_rate": .001, "weight_decay": 0.0, "schedule": "linear",
                  "warmup_steps": 0}
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            set_seed(17)
            model = tiny_model()
            with self.assertRaises(ValueError):
                train(model, training, validation, tokenizer, config, root / "rejected",
                      max_optimizer_steps=3)
            with self.assertRaises(PilotInterruption):
                train(model, training, validation, tokenizer, config, root / "run",
                      max_optimizer_steps=4, interrupt_after_step=3)
            checkpoint = root / "run/segments/segment-0000/checkpoint_epoch_1.pt"
            self.assertTrue(checkpoint.exists())
            set_seed(17)
            resumed = train(tiny_model(), training, validation, tokenizer, config, root / "run",
                            resume=checkpoint, max_optimizer_steps=4)
            self.assertEqual(resumed["global_step"], 4)
            self.assertEqual(resumed["progress"]["optimizer_attempts"], 5)
            self.assertEqual(resumed["progress"]["replayed_attempts"], 1)
            self.assertEqual(len(list((root / "run/segments").glob("*/validation_step_*.jsonl"))), 5)
            self.assertTrue((root / "run/segments/segment-0001/checkpoint_epoch_2.pt").exists())


if __name__ == "__main__":
    unittest.main()
