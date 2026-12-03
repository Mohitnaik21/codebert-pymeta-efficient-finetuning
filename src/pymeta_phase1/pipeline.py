"""Download pinned sources and generate the measured Phase 1 audit."""

import argparse
import hashlib
import json
import subprocess
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from .data import FILES, load_groups, load_rows
from .labels import LABELS
from .split import SPLITS, assign

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(config, raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = {**{name: name for name in FILES.values()}, "metadata/question_groups.csv": "question_groups.csv"}
    base = f"https://huggingface.co/datasets/{config['dataset_repo']}/resolve/{config['dataset_revision']}/"
    for source, target in files.items():
        path = raw_dir / target
        if not path.exists():
            urllib.request.urlretrieve(base + source, path)
        if sha256(path) != config["raw_sha256"][target]:
            raise ValueError(f"checksum mismatch for {path}")


def summarize(rows):
    return {
        "rows": len(rows),
        "class_counts": {LABELS[i]: sum(r["task_c"] == i for r in rows) for i in range(14)},
        "source_label_counts": dict(sorted(Counter(r["all_errortype2"] for r in rows).items())),
        "question_ids": len({r["questionId"] for r in rows}),
        "attempt_ids": len({r["attemptId"] for r in rows}),
        "users": len({r["userId"] for r in rows}),
        "missing_classes": [LABELS[i] for i in range(14) if not any(r["task_c"] == i for r in rows)],
    }


def audit(root=ROOT):
    root = Path(root)
    config_path = root / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    raw = root / "data" / "raw"
    for filename, expected in config["raw_sha256"].items():
        if sha256(raw / filename) != expected:
            raise ValueError(f"checksum mismatch for {filename}")
    rows, schemas = load_rows(raw)
    metadata = load_groups(raw / "question_groups.csv", rows)
    assignment = assign(rows, metadata, config["seed"], config["target_fractions"])
    original = defaultdict(list)
    candidate = defaultdict(list)
    manifest = []
    for row in rows:
        group = metadata[row["questionId"]]["problem_group"]
        chosen = assignment[group]
        original[row["published_split"]].append(row)
        candidate[chosen].append(row)
        manifest.append({
            "row_index": row["Unnamed: 0"], "attemptstepid": row["attemptstepid"],
            "questionId": row["questionId"], "problem_group": group,
            "published_split": row["published_split"], "candidate_split": chosen,
            "task_c": row["task_c"],
            "input_valid": bool(row["studentAnswer"].strip() and row["exceptedAnswer"].strip()),
        })
    manifest.sort(key=lambda r: r["row_index"])
    raw_files = {name: sha256(raw / name) for name in [*FILES.values(), "question_groups.csv"]}
    revision = subprocess.run(["git", "-c", f"safe.directory={root}", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    group_sets = {s: {metadata[r["questionId"]]["problem_group"] for r in candidate[s]} for s in SPLITS}
    published_sets = {s: {metadata[r["questionId"]]["problem_group"] for r in original[s]} for s in SPLITS}
    if any(group_sets[a] & group_sets[b] for a in SPLITS for b in SPLITS if a < b):
        raise AssertionError("candidate problem group overlap")
    if len(manifest) != len(rows) or {r["attemptstepid"] for r in manifest} != {r["attemptstepid"] for r in rows}:
        raise AssertionError("manifest row accounting failed")
    audit_doc = {
        "provenance": {"dataset_repo": config["dataset_repo"], "dataset_revision": config["dataset_revision"],
                       "documentation_repo": config["documentation_repo"], "documentation_revision": config["documentation_revision"],
                       "input_source": "pinned Hugging Face raw CSVs", "config_sha256": sha256(config_path),
                       "code_revision": revision.stdout.strip() if revision.returncode == 0 else None,
                       "documentation_file_sha256": {p.name: sha256(p) for p in sorted((root / "docs" / "upstream").glob("*.md"))},
                       "raw_file_sha256": raw_files,
                       "code_file_sha256": {p.name: sha256(p) for p in sorted((root / "src" / "pymeta_phase1").glob("*.py"))}},
        "schema": {"columns": schemas["train"], "types": {f: "integer" if f in ("Unnamed: 0", "userId", "questionId", "attemptId", "attemptstepid", "status", "R_errorcount") else "string" for f in schemas["train"]}},
        "missing_values": {field: sum(isinstance(r[field], str) and not r[field].strip() for r in rows) for field in schemas["train"]},
        "all": summarize(rows),
        "status_counts": dict(sorted(Counter(str(r["status"]) for r in rows).items())),
        "state_counts": dict(sorted(Counter(r["state"] for r in rows).items())),
        "published": {s: summarize(original[s]) | {"problem_groups": len(published_sets[s])} for s in SPLITS},
        "candidate": {s: summarize(candidate[s]) | {"problem_groups": len(group_sets[s]), "groups": sorted(group_sets[s])} for s in SPLITS},
        "candidate_group_overlap": {f"{a}_{b}": sorted(group_sets[a] & group_sets[b]) for a in SPLITS for b in SPLITS if a < b},
        "published_group_overlap": {f"{a}_{b}": sorted(published_sets[a] & published_sets[b]) for a in SPLITS for b in SPLITS if a < b},
        "grouping": {"question_ids": len(metadata), "problem_groups": len(set(assignment)), "sha256": raw_files["question_groups.csv"]},
        "duplicates": {"row_index": 0, "attemptstepid": 0, "repeated_attempt_ids": len(rows) - len({r["attemptId"] for r in rows})},
        "model_input_exclusions": [r["attemptstepid"] for r in manifest if not r["input_valid"]],
        "candidate_method": {"algorithm": config["split_algorithm"], "seed": config["seed"], "target_fractions": config["target_fractions"]},
    }
    out = root / "audit"
    out.mkdir(exist_ok=True)
    (out / "dataset_audit.json").write_text(json.dumps(audit_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "candidate_manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manifest), encoding="utf-8")
    (out / "candidate_groups.json").write_text(json.dumps({s: sorted(group_sets[s]) for s in SPLITS}, indent=2) + "\n", encoding="utf-8")
    return audit_doc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("download", "audit"))
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if args.command == "download":
        download(config, ROOT / "data" / "raw")
    else:
        result = audit()
        print(json.dumps({"rows": result["all"]["rows"], "candidate_rows": {s: result["candidate"][s]["rows"] for s in SPLITS}}, indent=2))


if __name__ == "__main__":
    main()
