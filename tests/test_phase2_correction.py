import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from test_phase2 import tiny_model, tiny_tokenizer
from pymeta_phase1.launch import configure_cuda_environment
from pymeta_phase1.p2 import MODEL_REVISION, load_config, load_tokenizer
from pymeta_phase1.tokenization import CodePairDataset, collate_code_pairs
from pymeta_phase1.training import (build_codebert, make_scheduler, reconstruct_progress,
                                    set_seed, train)

ROOT = Path(__file__).resolve().parents[1]


def records(n):
    return [{"student_code": "x x", "reference_code": "y", "label": i % 2, "row_index": i}
            for i in range(n)]


def config(**changes):
    value = {"seed": 21, "epochs": 1, "micro_batch_size": 1,
             "gradient_accumulation_steps": 1, "learning_rate": .01,
             "weight_decay": 0.0, "schedule": "constant", "warmup_steps": 0,
             "evaluation_interval_steps": 1}
    return value | changes


class SlowDataset(CodePairDataset):
    def __getitem__(self, index):
        time.sleep(.06)
        return super().__getitem__(index)


class CrashDataset(CodePairDataset):
    def __init__(self, rows, tokenizer, crash_after):
        super().__init__(rows, tokenizer, 16)
        self.reads = 0
        self.crash_after = crash_after

    def __getitem__(self, index):
        self.reads += 1
        if self.reads > self.crash_after:
            raise RuntimeError("synthetic loader crash")
        return super().__getitem__(index)


class Phase2CorrectionTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "audit/candidate_manifest_correction1.jsonl").exists(), "requires private manifest and checkout evidence")
    def test_artifact_bytes_and_checkout_evidence(self):
        manifest = ROOT / "audit/candidate_manifest_correction1.jsonl"
        approved = "91815252d97463050c6cf7e08f4ba91a9bb22527a7189100747f077addeea6bc"
        self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), approved)
        self.assertIn("audit/*.jsonl -text", (ROOT / ".gitattributes").read_text())
        evidence = json.loads((ROOT / "audit/checkout_integrity_p2_correction1.json").read_text())
        for platform, setting in (("windows", "true"), ("linux", "false")):
            self.assertEqual(evidence[platform]["core_autocrlf"], setting)
            self.assertEqual(evidence[platform]["approved_manifest_sha256"], approved)
            self.assertEqual(evidence[platform]["eligible_counts"], load_config(ROOT)["eligible_counts"])

    def test_cuda_launch_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(configure_cuda_environment(), ":16:8")
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":16:8")
        with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:2"}):
            with self.assertRaises(ValueError):
                configure_cuda_environment()
        with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": "bad"}):
            with self.assertRaises(ValueError):
                configure_cuda_environment()
        env = os.environ.copy()
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
        launched = subprocess.check_output([sys.executable, "-c",
            "import os; import pymeta_phase1.p2; print(os.environ['CUBLAS_WORKSPACE_CONFIG'])"],
            env=env, text=True).strip()
        self.assertEqual(launched, ":16:8")

    def test_offline_staged_model_and_tokenizer_cache(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            snapshot = root / ".cache/huggingface/models--microsoft--codebert-base/snapshots" / MODEL_REVISION
            snapshot.mkdir(parents=True)
            tiny_model().save_pretrained(snapshot)
            tokenizer = tiny_tokenizer()
            tokenizer.model_max_length = 512
            tokenizer.save_pretrained(snapshot)
            cfg = load_config(ROOT)
            self.assertEqual(type(build_codebert(cfg, root=root, offline=True)).__name__,
                             "RobertaForSequenceClassification")
            self.assertEqual(type(load_tokenizer(cfg, root=root, offline=True)).__name__,
                             "PreTrainedTokenizerFast")
        with tempfile.TemporaryDirectory(dir=ROOT) as empty:
            with self.assertRaises(OSError):
                build_codebert(load_config(ROOT), root=empty, offline=True)

    def test_slow_loader_is_excluded_from_compute_time(self):
        tokenizer = tiny_tokenizer()
        data = SlowDataset(records(4), tokenizer, 16)
        validation = CodePairDataset(records(1), tokenizer, 16)
        set_seed(4)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            outcome = train(tiny_model(), data, validation, tokenizer,
                            config(micro_batch_size=1, gradient_accumulation_steps=2), temp)
            events = [json.loads(line) for line in
                      (Path(temp) / "segments/segment-0000/train.jsonl").read_text().splitlines()]
            compute = sum(e["update_compute_seconds"] for e in events if e["event"] == "train_step")
            elapsed = outcome["progress"]["observed_end_to_end_seconds"]
            self.assertGreater(elapsed - compute, .16)
            self.assertEqual(outcome["global_step"], 2)

    def test_linear_schedule_and_partial_accumulation(self):
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW([parameter], lr=.01)
        scheduler = make_scheduler(optimizer, {"schedule": "linear", "warmup_steps": 1}, 4)
        rates = []
        for _ in range(4):
            optimizer.step()
            scheduler.step()
            rates.append(scheduler.get_last_lr()[0])
        for actual, expected in zip(rates, [.01, .01 * 2 / 3, .01 / 3, 0]):
            self.assertAlmostEqual(actual, expected)
        tokenizer = tiny_tokenizer()
        data = CodePairDataset(records(3), tokenizer, 16)
        validation = CodePairDataset(records(1), tokenizer, 16)
        set_seed(8)
        model = tiny_model()
        manual = tiny_model()
        manual.load_state_dict(copy.deepcopy(model.state_dict()))
        cfg = config(micro_batch_size=2, gradient_accumulation_steps=2, evaluation_interval_steps=10)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            train(model, data, validation, tokenizer, cfg, temp)
        batch = collate_code_pairs([data[i] for i in range(3)], tokenizer)
        manual.train()
        optimizer = torch.optim.AdamW(manual.parameters(), lr=.01, weight_decay=0)
        loss = manual(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                      labels=batch["labels"]).loss
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.allclose(model.classifier.out_proj.weight,
                                       manual.classifier.out_proj.weight, atol=1e-5, rtol=1e-5))

    def test_crash_resume_dropout_rng_and_lineage(self):
        tokenizer = tiny_tokenizer()
        data = CodePairDataset(records(4), tokenizer, 16)
        validation = CodePairDataset(records(1), tokenizer, 16)
        cfg = config(epochs=2)
        set_seed(13)
        model = tiny_model(dropout=.2)
        initial = copy.deepcopy(model.state_dict())
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, tempfile.TemporaryDirectory(dir=ROOT) as reference_dir:
            set_seed(99)
            with self.assertRaisesRegex(RuntimeError, "synthetic loader crash"):
                train(model, CrashDataset(records(4), tokenizer, crash_after=5),
                      validation, tokenizer, cfg, temp)
            first = Path(temp) / "segments/segment-0000"
            checkpoint = first / "checkpoint_epoch_1.pt"
            self.assertTrue(checkpoint.exists())
            old_log = (first / "train.jsonl").read_bytes()
            old_artifact = (first / "validation_step_5.jsonl").read_bytes()
            resumed = tiny_model(dropout=.2)
            outcome = train(resumed, data, validation, tokenizer, cfg, temp, resume=checkpoint)
            second = Path(temp) / "segments/segment-0001"
            self.assertEqual((first / "train.jsonl").read_bytes(), old_log)
            self.assertEqual((first / "validation_step_5.jsonl").read_bytes(), old_artifact)
            self.assertTrue((second / "validation_step_5.jsonl").exists())
            lineage = json.loads((second / "lineage.json").read_text())
            self.assertEqual(lineage["parent_sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            self.assertEqual(outcome["progress"]["committed_optimizer_steps"], 8)
            self.assertEqual(outcome["progress"]["optimizer_attempts"], 9)
            self.assertEqual(outcome["progress"]["replayed_attempts"], 1)
            self.assertGreater(outcome["progress"]["observed_end_to_end_seconds"], 0)
            with self.assertRaisesRegex(ValueError, "latest completed checkpoint"):
                train(tiny_model(dropout=.2), data, validation, tokenizer, cfg, temp, resume=checkpoint)
            reference = tiny_model(dropout=.2)
            reference.load_state_dict(initial)
            set_seed(99)
            train(reference, data, validation, tokenizer, cfg, reference_dir)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(reference.parameters(), resumed.parameters())))


if __name__ == "__main__":
    unittest.main()
