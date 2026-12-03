"""Deterministic problem-group assignment without sample exclusion."""

import random
from collections import Counter

SPLITS = ("train", "validation", "test")


def assign(rows, groups, seed, fractions):
    if set(fractions) != set(SPLITS) or any(not 0 < fractions[s] < 1 for s in SPLITS) or abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError("invalid target fractions")
    sizes = Counter(groups[r["questionId"]]["problem_group"] for r in rows)
    ordered = sorted(sizes)
    random.Random(seed).shuffle(ordered)
    targets = {split: len(rows) * fractions[split] for split in SPLITS}
    counts = Counter()
    assignment = {}
    for group in ordered:
        # Largest remaining row deficit, with stable split-order tie breaking.
        split = max(SPLITS, key=lambda s: (targets[s] - counts[s]) / targets[s])
        assignment[group] = split
        counts[split] += sizes[group]
    if len(assignment) != len(sizes) or sum(counts.values()) != len(rows):
        raise AssertionError("incomplete group assignment")
    return assignment


def assign_coverage(rows, groups, seed, fractions, minimums, trials):
    """Search fixed-seed group allocations; return a feasible row-balanced witness.

    This uses labels only for the prespecified coverage thresholds. It does not
    inspect model outputs. Exhausting the trial budget is not proof of infeasibility.
    """
    if trials < 1 or set(minimums) != set(SPLITS) or any(v < 0 for v in minimums.values()):
        raise ValueError("invalid coverage search settings")
    if set(fractions) != set(SPLITS) or any(not 0 < fractions[s] < 1 for s in SPLITS) or abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError("invalid target fractions")
    hist = {}
    for row in rows:
        group = groups[row["questionId"]]["problem_group"]
        hist.setdefault(group, Counter())[row["task_c"]] += 1
    ordered = sorted(hist)
    targets = {s: len(rows) * fractions[s] for s in SPLITS}
    best = None
    feasible_count = 0
    for trial in range(trials):
        permuted = ordered.copy()
        random.Random(seed + trial).shuffle(permuted)
        counts = Counter()
        classes = {s: Counter() for s in SPLITS}
        assignment = {}
        for group in permuted:
            split = max(SPLITS, key=lambda s: (targets[s] - counts[s]) / targets[s])
            assignment[group] = split
            counts[split] += hist[group].total()
            classes[split].update(hist[group])
        if all(classes[s][c] >= minimums[s] for s in SPLITS for c in range(14)):
            feasible_count += 1
            deviation = sum(abs(counts[s] - targets[s]) for s in SPLITS)
            if best is None or (deviation, trial) < (best[0], best[1]):
                best = (deviation, trial, assignment, dict(counts))
    if best is None:
        raise ValueError(f"no allocation met coverage thresholds in {trials} trials; feasibility unestablished")
    return best[2], {"trials": trials, "feasible_trials": feasible_count,
                     "selected_trial": best[1], "absolute_row_deviation": best[0], "rows": best[3]}
