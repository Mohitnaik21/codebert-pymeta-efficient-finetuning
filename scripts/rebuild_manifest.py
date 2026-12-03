"""Recreate the approved local row manifest from licensed PyMETA files.

The generated row-level file stays local and is ignored by Git. The checked-in
group assignment contains problem groups, not student submissions.
"""
import argparse
import hashlib
import json
from pathlib import Path

from pymeta_phase1.data import load_groups, load_rows
from pymeta_phase1.quality import quality_flags, proposed_primary_exclusion


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rebuild(root: Path, raw: Path, output: Path, group_assignment: Path | None = None) -> str:
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    approved = json.loads((root / "config_p2.json").read_text(encoding="utf-8"))
    for name, expected in config["raw_sha256"].items():
        if sha(raw / name) != expected:
            raise ValueError(f"raw input hash mismatch: {name}")
    rows, _ = load_rows(raw)
    groups = load_groups(raw / "question_groups.csv", rows)
    assignment_path = group_assignment or root / "configs/approved_group_assignment.json"
    if not assignment_path.exists():
        raise FileNotFoundError("group allocation is not distributed; provide --group-assignment from the separately retained research evidence")
    selected = json.loads(assignment_path.read_text(encoding="utf-8"))
    assignment = {}
    for split, group_ids in selected.items():
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"unknown split: {split}")
        for group in group_ids:
            if group in assignment:
                raise ValueError(f"duplicate problem group: {group}")
            assignment[group] = split
    observed_groups = {metadata["problem_group"] for metadata in groups.values()}
    if set(assignment) != observed_groups:
        raise ValueError("group assignment does not cover the official grouping")
    manifest = []
    counts = {"train": 0, "validation": 0, "test": 0}
    for row in rows:
        group = groups[row["questionId"]]["problem_group"]
        split = assignment[group]
        flags = quality_flags(row)
        excluded = proposed_primary_exclusion(flags)
        if not excluded:
            counts[split] += 1
        manifest.append({
            "row_index": row["Unnamed: 0"], "attemptstepid": row["attemptstepid"],
            "attemptId": row["attemptId"], "questionId": row["questionId"],
            "problem_group": group, "published_split": row["published_split"],
            "candidate_split": split, "task_c": row["task_c"],
            "quality_flags": flags, "proposed_primary_exclusion": excluded,
        })
    if counts != approved["eligible_counts"]:
        raise ValueError(f"eligible counts mismatch: {counts}")
    manifest.sort(key=lambda item: item["row_index"])
    content = "".join(json.dumps(item, ensure_ascii=False) + "\r\n" for item in manifest).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    if digest != approved["approved_manifest_sha256"]:
        raise ValueError(f"approved manifest hash mismatch: {digest}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if sha(output) != digest:
            raise FileExistsError(f"refusing to overwrite different manifest: {output}")
        return digest
    output.write_bytes(content)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--group-assignment", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("audit/candidate_manifest_correction1.jsonl"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(rebuild(root, args.raw_dir, args.output, args.group_assignment))


if __name__ == "__main__":
    main()

