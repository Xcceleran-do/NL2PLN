from typing import get_args

import pytest

from nl2pettachainer.benchmarks.baseline.prompt import Status
from nl2pettachainer.benchmarks.evaluation.diagnostics import (
    AUGMENTED_STATUSES, costs, outcomes, replay, summarize,
)
from nl2pettachainer.benchmarks.inference import Completion, Inference


def test_unavailable_is_distinct_from_zero_and_no_double_count(runs):
    pair = runs.read()
    a, b = costs(pair.baseline), costs(pair.augmented)
    assert a["experiment_wall_seconds"] is None
    assert a["per_example"]["total_seconds"]["sum"] is None
    assert a["per_example"]["model_calls"]["sum"] == 3
    assert a["per_example"]["retries"]["sum"] == 0
    assert a["per_example"]["input_tokens"]["missing"] == 3
    assert b["per_example"]["native_initialization_seconds"]["sum"] == 9
    assert b["per_example"]["insertion_seconds"]["sum"] == 3
    assert b["per_example"]["reasoning_seconds"]["sum"] == 12
    assert b["recorded_seconds"] == pytest.approx(
        b["initialization_seconds"]["sum"] + sum(r.total_seconds for r in pair.augmented.rows)
    )
    assert a["recorded_seconds"] == pytest.approx(
        a["initialization_seconds"]["sum"] + sum(r.inference.seconds for r in pair.baseline.rows)
    )


def test_measurement_statistics_and_partial_tokens(runs):
    stats = summarize([None, 1, 0, 2, 7])
    assert stats["sum"] == 10 and stats["mean"] == 2.5 and stats["median"] == 1.5
    assert stats["p95"] == pytest.approx(6.25)
    assert stats["observed"] == 4 and stats["missing"] == 1
    run = runs.read().baseline
    completion = Completion(raw="Unknown", finish_reason="eos", input_tokens=33, output_tokens=0)
    run.rows[0] = run.rows[0].model_copy(update={
        "inference": Inference(seconds=0, completion=completion),
    })
    data = costs(run)["per_example"]
    assert data["input_tokens"]["sum"] == 33 and data["input_tokens"]["missing"] == 2
    assert data["output_tokens"]["sum"] == 0


def test_execution_status_does_not_determine_correctness(runs):
    pair = runs.read()
    gold = [example.label for example in pair.examples]
    result = outcomes(pair.augmented, gold)
    assert result["bounded_unknown"] == {"n": 3, "correct": 1, "incorrect": 2, "null": 0}
    assert set(result) == set(AUGMENTED_STATUSES)
    for run, statuses in [(pair.baseline, get_args(Status)), (pair.augmented, AUGMENTED_STATUSES)]:
        run.rows[:] = [run.rows[0].model_copy(update={
            "status": s, "predicted_label": None,
        }) for s in statuses]
        counts = outcomes(run, ["Unknown"] * len(statuses))
        assert all(counts[s]["null"] == counts[s]["incorrect"] == 1 for s in statuses)


def test_replay_and_unavailable_evidence(runs):
    row = runs.read().augmented.rows[0]
    before = row.model_dump_json()
    assert replay(row, "bounded-owa-v1")["predicted_label"] == "Unknown"
    other = replay(row, "abstain-v1")
    assert other["status"] == "no_evidence" and other["predicted_label"] is None
    assert other["replayed"] and row.model_dump_json() == before
    failed = row.model_copy(update={"status": "formalization_error", "native": None})
    assert not replay(failed, "bounded-owa-v1")["replayed"]
