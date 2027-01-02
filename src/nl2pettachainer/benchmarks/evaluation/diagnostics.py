"""Separate execution status, recorded costs and policy sensitivity from correctness."""

from statistics import fmean
from typing import get_args

from ..augmented.policy import Policy, classify
from ..augmented.runner import AugmentedPrediction
from ..baseline.prompt import Status
from ..execution import Prediction
from ..proofwriter import Label
from .inputs import Run
from .paired import percentile

AUGMENTED_STATUSES = (
    "deductive", "bounded_unknown", "no_evidence", "non_deductive", "conflict",
    "backend_error", "formalization_error", "compilation_error",
    "native_error", "timeout", "incomplete_search",
)


def outcomes(run: Run, gold: list[Label]) -> dict:
    augmented = isinstance(run.rows[0], AugmentedPrediction)
    statuses = AUGMENTED_STATUSES if augmented else get_args(Status)
    counts = {s: {"n": 0, "correct": 0, "incorrect": 0, "null": 0} for s in statuses}
    for row, truth in zip(run.rows, gold, strict=True):
        bucket = counts[row.status]
        bucket["n"] += 1
        bucket["correct" if row.predicted_label == truth else "incorrect"] += 1
        bucket["null"] += int(row.predicted_label is None)
    return counts


def measurements(row: Prediction) -> dict:
    augmented = isinstance(row, AugmentedPrediction)
    completion = row.inference.completion
    native = row.native if augmented else None
    return {
        "model_seconds": row.inference.seconds,
        "formalization_seconds": row.formalization_seconds if augmented else None,
        "compilation_seconds": row.translation.compilation_seconds if augmented else None,
        "native_initialization_seconds": native.initialization_seconds if native else None,
        "insertion_seconds": native.insertion_seconds if native else None,
        "reasoning_seconds": native.reasoning_seconds if native and native.queries else None,
        "native_seconds": native.seconds if native else None,
        "total_seconds": row.total_seconds if augmented else None,
        "input_tokens": completion.input_tokens if completion else None,
        "output_tokens": completion.output_tokens if completion else None,
        "model_calls": row.model_calls if augmented else row.attempts,
        "retries": row.retries if augmented else row.attempts - 1,
        "repairs": row.repairs if augmented else 0,
    }


def summarize(values: list[float | None]) -> dict:
    data = sorted(x for x in values if x is not None)
    return {
        "observed": len(data), "missing": len(values) - len(data),
        "sum": sum(data) if data else None, "mean": fmean(data) if data else None,
        **{name: percentile(data, p) if data else None for name, p in (
            ("median", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99),
        )},
    }


def costs(run: Run) -> dict:
    records = [measurements(row) for row in run.rows]
    stats = {k: summarize([r[k] for r in records]) for k in records[0]}
    init = summarize([s["initialization_seconds"] for s in run.metadata["sessions"]])
    # The baseline measures model invocation only. There is no end-to-end timer in M3.
    timer = "total_seconds" if isinstance(run.rows[0], AugmentedPrediction) else "model_seconds"
    return {
        "initialization_seconds": init, "per_example": stats, "example_timer": timer,
        "recorded_seconds": init["sum"] + stats[timer]["sum"],
        "experiment_wall_seconds": None,
    }


def replay(row: AugmentedPrediction, policy: Policy) -> dict:
    """Only classification changes. A failed stage cannot be reconstructed by replay."""
    if not row.native or row.native.error or row.status == "incomplete_search":
        return {
            "status": row.status, "predicted_label": None,
            "replayed": False, "reason": "no complete native evidence",
        }
    decision = classify(row.translation.program, row.native, row.options.search, policy)
    return {
        "status": decision.status, "predicted_label": decision.label,
        "replayed": True, "reason": decision.rationale,
    }
