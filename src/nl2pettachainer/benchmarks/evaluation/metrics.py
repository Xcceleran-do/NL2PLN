"""Question-weighted metrics. Null predictions remain in the denominator."""

from collections import Counter

from ..proofwriter import LABELS, Label


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def score(gold: list[Label], predictions: list[Label | None]) -> dict:
    matrix = {label: dict.fromkeys((*LABELS, "null"), 0) for label in LABELS}
    for truth, guess in zip(gold, predictions, strict=True):
        matrix[truth]["null" if guess is None else guess] += 1
    n = len(gold)
    correct = sum(matrix[label][label] for label in LABELS)
    missing = sum(row["null"] for row in matrix.values())
    classes = {}
    counts = Counter(gold)
    for label in LABELS:
        tp = matrix[label][label]
        predicted = sum(row[label] for row in matrix.values())
        support = counts[label]
        classes[label] = {
            "support": support, "predicted": predicted,
            "precision": ratio(tp, predicted), "recall": ratio(tp, support),
            "f1": ratio(2 * tp, support + predicted),
        }
    majority = max(counts.values(), default=0)
    return {
        "n": n, "correct": correct, "incorrect": n - correct, "null": missing,
        "wrong_label": n - correct - missing, "accuracy": ratio(correct, n),
        "coverage": ratio(n - missing, n), "conditional_accuracy": ratio(correct, n - missing),
        "classes": classes, "confusion": matrix,
        "macro_f1": sum(c["f1"] or 0 for c in classes.values()) / len(LABELS) if n else None,
        "majority_labels": [k for k in LABELS if n and counts[k] == majority],
        "majority_accuracy": ratio(majority, n),
    }
