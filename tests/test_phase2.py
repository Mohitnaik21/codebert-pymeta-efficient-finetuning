import json
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification

from pymeta_phase1.metrics import classification_metrics, majority_class
from pymeta_phase1.p2 import load_config
from pymeta_phase1.tokenization import CodePairDataset, collate_code_pairs, count_truncation, encode_pair
from pymeta_phase1.training import (evaluate, load_checkpoint, make_scheduler, set_seed,
                                    train, trainable_parameter_count)
from pymeta_phase1.training_data import load_approved


def tiny_tokenizer():
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "x": 4, "y": 5, "a": 6, "b": 7}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                   unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]")


def tiny_model(dropout=0.0):
    return RobertaForSequenceClassification(RobertaConfig(
        vocab_size=8, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, num_labels=14, max_position_embeddings=64,
        pad_token_id=0, hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout,
        classifier_dropout=dropout))


class Phase2Tests(unittest.TestCase):
    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "audit/candidate_manifest_correction1.jsonl").exists(), "requires privately regenerated manifest and raw data")
    def test_approved_population_and_revisions(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root)
        records = load_approved(root, config)
        self.assertEqual({s: len(v) for s, v in records.items()}, config["eligible_counts"])
        self.assertEqual(set(records["train"][0]), {"student_code", "reference_code", "label", "row_index"})
        with self.assertRaisesRegex(ValueError, "manifest checksum"):
            load_approved(root, config | {"approved_manifest_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "dataset revision"):
            load_approved(root, config | {"dataset_revision": "bad"})
        with self.assertRaisesRegex(ValueError, "model or tokenizer revision"):
            bad = dict(config)
            bad["tokenizer_revision"] = "bad"
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "config_p2.json"
                path.write_text(json.dumps(bad))
                load_config(temp)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "audit/majority_validation_predictions_p2.jsonl").exists(), "requires private row-level evidence")
    def test_real_nontraining_artifacts(self):
        root = Path(__file__).resolve().parents[1]
        token = json.loads((root / "audit/tokenization_p2.json").read_text(encoding="utf8"))
        baseline = json.loads((root / "audit/majority_validation_p2.json").read_text(encoding="utf8"))
        config = load_config(root)
        self.assertEqual(token["manifest_sha256"], config["approved_manifest_sha256"])
        for split, expected in config["eligible_counts"].items():
            self.assertEqual(sum(row["rows"] for row in token["splits"][split].values()), expected)
        self.assertEqual(baseline["manifest_sha256"], config["approved_manifest_sha256"])
        predictions = [json.loads(line) for line in
                       (root / "audit/majority_validation_predictions_p2.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual(len(predictions), config["eligible_counts"]["validation"])
        self.assertEqual(baseline["validation_metrics"], classification_metrics(
            [r["target"] for r in predictions], [r["prediction"] for r in predictions]))

    def test_tokenization_padding_and_truncation(self):
        tokenizer = tiny_tokenizer()
        pair = encode_pair(tokenizer, "x x x x x", "y y y", max_length=8)
        self.assertEqual(len(pair["input_ids"]), 8)
        self.assertEqual(len(pair["attention_mask"]), 8)
        records = [{"student_code": "x x x x x", "reference_code": "y y y", "label": 2, "row_index": 1},
                   {"student_code": "x", "reference_code": "y", "label": 0, "row_index": 2}]
        dataset = CodePairDataset(records, tokenizer, 8)
        batch = collate_code_pairs([dataset[0], dataset[1]], tokenizer)
        self.assertEqual(batch["input_ids"].shape, (2, 8))
        self.assertEqual(batch["attention_mask"][1, -1].item(), 0)
        self.assertEqual(batch["labels"].tolist(), [2, 0])
        counts = count_truncation(tokenizer, records, 8)
        self.assertEqual(counts["Syntax Error"], {"rows": 1, "truncated": 1})
        self.assertEqual(counts["No Error"], {"rows": 1, "truncated": 0})
        with self.assertRaises(ValueError):
            encode_pair(tokenizer, "x", " ")

    def test_metrics_majority_and_zero_division(self):
        metrics = classification_metrics([0, 1, 1], [0, 0, 1])
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["per_class"][0]["precision"], .5)
        self.assertAlmostEqual(metrics["per_class"][1]["recall"], .5)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 2 / 3) / 14)
        self.assertEqual(metrics["per_class"][13]["f1"], 0)
        self.assertEqual(metrics["confusion_matrix"][1][0], 1)
        self.assertEqual(majority_class([2, 1, 2, 1]), 1)
        with self.assertRaises(ValueError):
            classification_metrics([14], [0])

    def test_forward_update_checkpoint_resume_and_artifact(self):
        set_seed(3)
        tokenizer = tiny_tokenizer()
        train_rows = [{"student_code": "x x", "reference_code": "y", "label": i % 2, "row_index": i}
                      for i in range(4)]
        validation_rows = [{"student_code": "x", "reference_code": "y", "label": 0, "row_index": 9}]
        train_data = CodePairDataset(train_rows, tokenizer, 16)
        validation_data = CodePairDataset(validation_rows, tokenizer, 16)
        model = tiny_model()
        before = model.roberta.embeddings.word_embeddings.weight.detach().clone()
        config = {"seed": 3, "epochs": 2, "micro_batch_size": 2, "gradient_accumulation_steps": 2,
                  "learning_rate": .01, "weight_decay": 0.0, "schedule": "constant", "warmup_steps": 0,
                  "evaluation_interval_steps": 1}
        with tempfile.TemporaryDirectory() as temp:
            result = train(model, train_data, validation_data, tokenizer, config, temp)
            self.assertEqual(result["global_step"], 2)
            self.assertGreater(result["trainable_parameters"], 0)
            self.assertFalse(torch.equal(before, model.roberta.embeddings.word_embeddings.weight))
            checkpoint = Path(temp) / "segments/segment-0000/checkpoint_epoch_1.pt"
            self.assertTrue(checkpoint.exists())
            artifact = Path(temp) / "segments/segment-0000/validation_step_2.jsonl"
            prediction = json.loads(artifact.read_text().splitlines()[0])
            self.assertEqual(set(prediction), {"row_index", "target", "prediction"})
            recalculated = classification_metrics([prediction["target"]], [prediction["prediction"]])
            logged = [json.loads(line) for line in (Path(temp) / "segments/segment-0000/train.jsonl").read_text().splitlines()]
            self.assertEqual([event for event in logged if event["event"] == "validation"][-1]["metrics"]["macro_f1"], recalculated["macro_f1"])
            repeat = evaluate(model, torch.utils.data.DataLoader(
                validation_data, batch_size=1, collate_fn=lambda b: collate_code_pairs(b, tokenizer)),
                "cpu", Path(temp) / "validation_repeat.jsonl")
            self.assertEqual(repeat, recalculated)
            self.assertEqual(artifact.read_bytes(), (Path(temp) / "validation_repeat.jsonl").read_bytes())
            restored = tiny_model()
            optimizer = torch.optim.AdamW(restored.parameters(), lr=.01)
            scheduler = make_scheduler(optimizer, config, 1)
            self.assertEqual(load_checkpoint(checkpoint, restored, optimizer, scheduler, config), (1, 1))
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
            self.assertTrue(all(torch.equal(restored.state_dict()[name], value) for name, value in saved.items()))
            self.assertTrue(optimizer.state_dict()["state"])
            final_checkpoint = Path(temp) / "segments/segment-0000/checkpoint_epoch_2.pt"
            self.assertEqual(load_checkpoint(final_checkpoint, restored, optimizer, scheduler, config), (2, 2))
            self.assertEqual(train(restored, train_data, validation_data, tokenizer, config, temp,
                                   resume=final_checkpoint)["global_step"], 2)
            for a, b in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(a, b))
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                load_checkpoint(checkpoint, restored, optimizer, scheduler, config | {"seed": 4})


if __name__ == "__main__":
    unittest.main()
