"""Fixed 14-class classification metrics, including absent-class zero scores."""

from collections import Counter

from .labels import LABELS


def classification_metrics(targets, predictions, labels=LABELS):
    n = len(labels)
    if len(targets) != len(predictions) or not targets:
        raise ValueError("targets/predictions must have equal nonzero length")
    if any(not isinstance(x, int) or not 0 <= x < n for x in [*targets, *predictions]):
        raise ValueError("class ID out of range")
    matrix = [[0] * n for _ in range(n)]
    for actual, predicted in zip(targets, predictions):
        matrix[actual][predicted] += 1
    per_class = []
    for i, name in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"id": i, "label": name, "support": support,
                          "precision": precision, "recall": recall, "f1": f1})
    return {"accuracy": sum(matrix[i][i] for i in range(n)) / len(targets),
            "macro_f1": sum(x["f1"] for x in per_class) / n,
            "per_class": per_class, "confusion_matrix": matrix,
            "zero_division": 0}


def majority_class(train_targets):
    if not train_targets:
        raise ValueError("empty training targets")
    if any(not isinstance(x, int) or not 0 <= x < len(LABELS) for x in train_targets):
        raise ValueError("invalid training target")
    counts = Counter(train_targets)
    return min(counts, key=lambda x: (-counts[x], x))
