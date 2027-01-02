"""Evaluation-only annotations, never included in inference requests."""

import re
from collections import defaultdict

from ..proofwriter import LABELS, Example, Label
from .metrics import score


def annotations(example: Example) -> dict:
    q = example.question_annotations
    sign = re.search(r'"([+-])"\s*\)\s*$', q["representation"])
    polarity = {"+": "positive", "-": "negative"}[sign[1]] if sign else "unavailable"
    return {
        "gold": example.label, "proof_depth": example.depth,
        "theory_depth": example.theory_depth, "polarity": polarity,
        "strategy": q.get("strategy"), "theory_id": example.theory_id,
        "proof_length": q.get("QLen") if example.label != "Unknown" else None,
        "fact_count": len(example.inputs.facts), "rule_count": len(example.inputs.rules),
    }


def breakdowns(examples: list[Example], labels: list[Label | None]) -> list[dict]:
    maximum = int(examples[0].source.subset.split("-")[-1])
    depths = [str(i) for i in range(maximum + 1)]
    expected = {
        "gold": LABELS, "polarity": ("positive", "negative", "unavailable"),
        "proof_depth": [*depths, "Unknown"], "theory_depth": depths,
    }
    groups = defaultdict(list)
    for dimension, values in expected.items():
        for value in values:
            groups[dimension, value] = []
    for example, guess in zip(examples, labels, strict=True):
        for dimension, value in annotations(example).items():
            if dimension in ("proof_depth", "proof_length") and example.label == "Unknown":
                value = "Unknown"
            key = "unavailable" if value in (None, "") else str(value)
            groups[dimension, key].append((example.label, guess))

    rows = []
    for (dimension, group), pairs in sorted(groups.items()):
        metrics = score([p[0] for p in pairs], [p[1] for p in pairs])
        rows.append({
            "dimension": dimension, "group": group,
            **{k: metrics[k] for k in (
                "n", "correct", "incorrect", "null", "accuracy", "coverage", "conditional_accuracy",
            )},
        })
    return rows
