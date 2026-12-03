import csv
import json
import tempfile
import unittest
from pathlib import Path

from pymeta_phase1.data import FILES, REQUIRED, load_groups, load_rows
from pymeta_phase1.labels import LABELS, SOURCE_TO_ID, task_c
from pymeta_phase1.preprocess import model_input
from pymeta_phase1.split import assign, assign_coverage
from pymeta_phase1.quality import quality_flags, proposed_primary_exclusion


class Phase1Tests(unittest.TestCase):
    def test_all_labels_and_rare_group(self):
        self.assertEqual(len(LABELS), 14)
        self.assertEqual(set(SOURCE_TO_ID.values()), set(range(14)))
        for source, expected in SOURCE_TO_ID.items():
            self.assertEqual(task_c({"all_errortype2": source, "error_category": "wrong"}), expected)
        for bad in (None, "", "FutureError", "Other Errors"):
            with self.assertRaises(ValueError):
                task_c({"all_errortype2": bad})

    def test_code_pair_and_leakage(self):
        row = {"studentAnswer": " x=1\r\n", "exceptedAnswer": "x=2\n", "testOutcome": "secret",
               "R_traceback": "secret", "all_errortype2": "NameError", "task_c": 3}
        self.assertEqual(model_input(row), (" x=1\r\n", "x=2\n"))
        self.assertEqual(model_input(row | {"studentAnswer": "  "})[0], "  ")
        with self.assertRaises(ValueError):
            model_input(row | {"studentAnswer": None})
        with self.assertRaises(ValueError):
            model_input(row | {"exceptedAnswer": "  "})

    def test_quality_policy(self):
        base = {"attemptstepid": 12345, "status": 4, "state": "invalid", "studentAnswer": " ",
                "exceptedAnswer": "code", "questionId": 215}
        flags = quality_flags(base)
        self.assertTrue(flags["invalid_judge_outcome"])
        self.assertTrue(flags["empty_student_submission"])
        self.assertTrue(flags["documented_reference_mismatch"])
        self.assertTrue(proposed_primary_exclusion(flags))
        retained = quality_flags(base | {"status": 1, "state": "todo"})
        self.assertFalse(proposed_primary_exclusion(retained))
        self.assertTrue(proposed_primary_exclusion(quality_flags(base | {"status": 1, "state": "todo", "exceptedAnswer": "No error"})))
        self.assertTrue(quality_flags(base | {"questionId": 236})["documented_defective_starter"])
        self.assertTrue(quality_flags(base | {"questionId": 2923})["documented_inconsistent_examples"])
        with self.assertRaises(ValueError):
            quality_flags(base | {"studentAnswer": None})

    def test_coverage_search(self):
        groups = {q: {"problem_group": q} for q in range(1, 7)}
        rows = [{"questionId": q, "task_c": c} for q in groups for c in range(14)]
        fractions = {"train": .5, "validation": .25, "test": .25}
        minimums = {"train": 1, "validation": 1, "test": 1}
        first, info = assign_coverage(rows, groups, 7, fractions, minimums, 20)
        self.assertEqual((first, info), assign_coverage(rows, groups, 7, fractions, minimums, 20))
        self.assertGreater(info["feasible_trials"], 0)
        for split in minimums:
            self.assertTrue(any(value == split for value in first.values()))
        with self.assertRaisesRegex(ValueError, "feasibility unestablished"):
            assign_coverage(rows, groups, 7, fractions, {s: 100 for s in minimums}, 20)

    def test_split_determinism_and_accounting(self):
        groups = {i: {"problem_group": (i + 1) // 2} for i in range(1, 11)}
        rows = [{"questionId": q} for q in range(1, 11) for _ in range(q)]
        fractions = {"train": .8, "validation": .1, "test": .1}
        a = assign(rows, groups, 12, fractions)
        self.assertEqual(a, assign(rows, groups, 12, fractions))
        self.assertEqual(set(a), set(range(1, 6)))
        self.assertEqual(sum(sum(1 for row in rows if a[groups[row["questionId"]]["problem_group"]] == s) for s in fractions), len(rows))
        with self.assertRaises(ValueError):
            assign(rows, groups, 12, {"train": 1})

    def test_schema_duplicate_ids_and_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fields = sorted(REQUIRED)
            def write_rows(duplicate=False, omit=False):
                for index, file in enumerate(FILES.values()):
                    with (root / file).open("w", newline="", encoding="utf8") as out:
                        writer = csv.DictWriter(out, fieldnames=fields[:-1] if omit else fields)
                        writer.writeheader()
                        row = dict.fromkeys(fields, "text")
                        row.update({k: str(index + 1) for k in ("Unnamed: 0", "userId", "questionId", "attemptId", "attemptstepid", "status", "R_errorcount")})
                        row.update({"studentAnswer": "x", "exceptedAnswer": "y", "all_errortype2": "No error"})
                        if duplicate and index == 1:
                            row["attemptstepid"] = "1"
                        writer.writerow({k: row[k] for k in writer.fieldnames})
            write_rows()
            rows, _ = load_rows(root)
            self.assertEqual(len(rows), 3)
            with (root / "question_groups.csv").open("w", newline="", encoding="utf8") as out:
                writer = csv.DictWriter(out, fieldnames=["questionId", "problem_group", "split", "rows", "lesson_name"])
                writer.writeheader()
                for i, split in enumerate(("train", "dev", "test"), 1):
                    writer.writerow({"questionId": i, "problem_group": i, "split": split, "rows": 1, "lesson_name": "x"})
            self.assertEqual(len(load_groups(root / "question_groups.csv", rows)), 3)
            text = (root / "question_groups.csv").read_text()
            (root / "question_groups.csv").write_text(text.replace("dev,1", "train,1"))
            with self.assertRaises(ValueError):
                load_groups(root / "question_groups.csv", rows)
            write_rows(duplicate=True)
            with self.assertRaisesRegex(ValueError, "duplicate attemptstepid"):
                load_rows(root)
            write_rows(omit=True)
            with self.assertRaisesRegex(ValueError, "invalid schema"):
                load_rows(root)

    def test_actual_dataset_and_manifest(self):
        root = Path(__file__).resolve().parents[1]
        if not (root / "data/raw/train.csv").exists():
            self.skipTest("pinned raw data not downloaded")
        rows, _ = load_rows(root / "data/raw")
        groups = load_groups(root / "data/raw/question_groups.csv", rows)
        with (root / "audit/candidate_manifest.jsonl").open(encoding="utf8") as handle:
            manifest = [json.loads(line) for line in handle]
        self.assertEqual(len(rows), len(manifest))
        self.assertEqual({r["attemptstepid"] for r in rows}, {m["attemptstepid"] for m in manifest})
        self.assertEqual(sum(not m["input_valid"] for m in manifest), 1)
        assigned = assign(rows, groups, 20261123, {"train": .8, "validation": .1, "test": .1})
        for entry in manifest:
            self.assertEqual(entry["candidate_split"], assigned[entry["problem_group"]])
        sets = {s: {m["problem_group"] for m in manifest if m["candidate_split"] == s} for s in FILES}
        for a in sets:
            for b in sets:
                if a != b:
                    self.assertFalse(sets[a] & sets[b])

    def test_actual_correction_manifest(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "audit/candidate_manifest_correction1.jsonl"
        if not path.exists():
            self.skipTest("correction audit not generated")
        with path.open(encoding="utf8") as handle:
            manifest = [json.loads(line) for line in handle]
        self.assertEqual(len(manifest), 48646)
        self.assertEqual(sum(m["proposed_primary_exclusion"] for m in manifest), 7)
        for field in ("problem_group", "questionId", "attemptId"):
            sets = {s: {m[field] for m in manifest if m["candidate_split"] == s} for s in FILES}
            for a in sets:
                for b in sets:
                    if a != b:
                        self.assertFalse(sets[a] & sets[b])
        audit = json.loads((root / "audit/correction1_audit.json").read_text(encoding="utf8"))
        for split, stats in audit["revised_candidate"].items():
            self.assertEqual(stats["raw_rows"], sum(m["candidate_split"] == split for m in manifest))
            minimum = audit["search"]["minimum_class_counts"][split]
            self.assertTrue(all(n >= minimum for n in stats["class_counts"].values()))


if __name__ == "__main__":
    unittest.main()
