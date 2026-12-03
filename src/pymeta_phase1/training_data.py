"""Approved Phase 1 population with strict manifest and raw-source checks."""

import json
from collections import Counter
from pathlib import Path

from .data import load_rows
from .labels import task_c
from .pipeline import sha256
from .preprocess import model_input
from .quality import proposed_primary_exclusion, quality_flags

SPLITS = ("train", "validation", "test")
APPROVED_MANIFEST_SHA256 = "91815252d97463050c6cf7e08f4ba91a9bb22527a7189100747f077addeea6bc"
APPROVED_DATASET_REVISION = "db66bd04916cdbefee9ad66774b4598e5f2a3ba0"
APPROVED_COUNTS = {"train": 38877, "validation": 4909, "test": 4853}


def load_approved(root, p2_config):
    """Return split records with code pair and target only; no judge feature fields."""
    root = Path(root)
    p1 = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if p1["dataset_revision"] != p2_config["dataset_revision"] or p2_config["dataset_revision"] != APPROVED_DATASET_REVISION:
        raise ValueError("dataset revision mismatch")
    if p2_config["approved_manifest_sha256"] != APPROVED_MANIFEST_SHA256 or p2_config["approved_manifest"] != "audit/candidate_manifest_correction1.jsonl":
        raise ValueError("approved manifest checksum or path mismatch")
    if p2_config["eligible_counts"] != APPROVED_COUNTS:
        raise ValueError("approved eligible counts mismatch")
    for name, expected in p1["raw_sha256"].items():
        if sha256(root / "data/raw" / name) != expected:
            raise ValueError(f"raw source checksum mismatch: {name}")
    path = root / p2_config["approved_manifest"]
    if sha256(path) != p2_config["approved_manifest_sha256"]:
        raise ValueError("approved manifest checksum mismatch")
    rows, _ = load_rows(root / "data/raw")
    by_id = {r["attemptstepid"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate source identifier")
    output = {split: [] for split in SPLITS}
    seen = set()
    counts = Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            ident = item["attemptstepid"]
            if ident in seen or ident not in by_id:
                raise ValueError(f"duplicate or unknown manifest identifier: {ident}")
            seen.add(ident)
            row = by_id[ident]
            split = item["candidate_split"]
            if split not in SPLITS or item["row_index"] != row["Unnamed: 0"] or item["questionId"] != row["questionId"] or item["attemptId"] != row["attemptId"] or item["published_split"] != row["published_split"]:
                raise ValueError(f"manifest identity mismatch: {ident}")
            if item["task_c"] != task_c(row) or item["quality_flags"] != quality_flags(row):
                raise ValueError(f"manifest target or quality mismatch: {ident}")
            if item["proposed_primary_exclusion"] != proposed_primary_exclusion(item["quality_flags"]):
                raise ValueError(f"manifest exclusion mismatch: {ident}")
            if not item["proposed_primary_exclusion"]:
                student, reference = model_input(row)
                output[split].append({"student_code": student, "reference_code": reference,
                                      "label": item["task_c"], "row_index": item["row_index"]})
                counts[split] += 1
    if len(seen) != len(rows):
        raise ValueError("manifest does not account for all source rows")
    if dict(counts) != APPROVED_COUNTS:
        raise ValueError(f"eligible counts mismatch: {dict(counts)}")
    return output
