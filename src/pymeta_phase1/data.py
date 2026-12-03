"""Pinned CSV loading and schema/group validation."""

import csv
from collections import Counter
from pathlib import Path

from .labels import task_c

FILES = {"train": "train.csv", "validation": "dev.csv", "test": "test.csv"}
NUMERIC = ("Unnamed: 0", "userId", "questionId", "attemptId", "attemptstepid", "status", "R_errorcount")
REQUIRED = set(NUMERIC) | {
    "name", "question", "answer_preload", "exceptedAnswer", "state",
    "studentAnswer", "testOutcome", "R_traceback", "R_errortype",
    "C_errormessage", "C_errortype", "all_errortype", "all_errortype2",
    "error_category",
}


def load_rows(raw_dir):
    rows = []
    schemas = {}
    for split, filename in FILES.items():
        with (Path(raw_dir) / filename).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)) or not REQUIRED.issubset(fields):
                raise ValueError(f"invalid schema in {filename}: {fields}")
            schemas[split] = fields
            for row in reader:
                if None in row or any(row[k] is None for k in fields):
                    raise ValueError(f"malformed CSV row in {filename}")
                for field in NUMERIC:
                    try:
                        row[field] = int(row[field])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"invalid {field} in {filename}: {row[field]!r}") from exc
                row["published_split"] = split
                row["task_c"] = task_c(row)
                rows.append(row)
    if len({tuple(v) for v in schemas.values()}) != 1:
        raise ValueError("published splits have different schemas")
    for field in ("Unnamed: 0", "attemptstepid"):
        counts = Counter(row[field] for row in rows)
        duplicates = [value for value, n in counts.items() if n > 1]
        if duplicates:
            raise ValueError(f"duplicate {field}: {duplicates[:10]}")
    return rows, schemas


def load_groups(path, rows):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["questionId", "problem_group", "split", "rows", "lesson_name"]:
            raise ValueError("malformed grouping metadata schema")
        metadata = {}
        for entry in reader:
            try:
                qid, group, count = (int(entry[key]) for key in ("questionId", "problem_group", "rows"))
            except (ValueError, TypeError) as exc:
                raise ValueError("malformed grouping metadata integer") from exc
            if qid in metadata or group < 1 or count < 1 or entry["split"] not in ("train", "dev", "test"):
                raise ValueError(f"invalid or duplicate metadata questionId {qid}")
            metadata[qid] = {"problem_group": group, "split": "validation" if entry["split"] == "dev" else entry["split"], "rows": count}
    observed = Counter((r["questionId"], r["published_split"]) for r in rows)
    if {q for q, _ in observed} != set(metadata):
        raise ValueError("metadata question IDs differ from dataset")
    for qid, entry in metadata.items():
        if observed[(qid, entry["split"])] != entry["rows"] or sum(n for (q, _), n in observed.items() if q == qid) != entry["rows"]:
            raise ValueError(f"metadata split or row count mismatch for questionId {qid}")
    return metadata
