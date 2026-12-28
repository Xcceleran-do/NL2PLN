"""Bound an entire fresh native interpreter, including initialization and both queries."""

from __future__ import annotations

import json
import subprocess
import sys
from time import perf_counter
from typing import Literal

from pydantic import Field, model_validator

from ...sexpr import parse_one
from ..inference import ExecutionError, Settings
from .formalization import Program


class Search(Settings):
    steps: int = Field(default=200, gt=0)
    confirm_steps: int = Field(default=400, gt=0)
    timeout_seconds: float = Field(default=60, gt=0)

    @model_validator(mode="after")
    def check_budget(self) -> Search:
        if self.confirm_steps <= self.steps:
            raise ValueError("confirmation requires a larger step budget")
        return self


class Answer(Settings):
    proof: str | list
    conclusion: list
    strength: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)


class QueryResult(Settings):
    side: Literal["query", "complement"]
    steps: int
    seconds: float
    raw: list[str]
    answers: list[Answer]


class Trace(Settings):
    seconds: float
    initialization_seconds: float | None = None
    insertion_seconds: float | None = None
    reasoning_seconds: float = 0
    queries: list[QueryResult] = Field(default_factory=list)
    error: ExecutionError | None = None
    exhausted: None = None  # The native API does not expose this signal.


def parse_answer(raw: str, source: str) -> Answer:
    tag, proof, conclusion, tv = parse_one(raw)
    if tag != ":" or conclusion != parse_one(source)[2] or not isinstance(tv, list):
        raise ValueError("unexpected native conclusion")
    kind, strength, confidence = tv
    if kind != "STV":
        raise ValueError("expected STV")
    return Answer(
        proof=proof, conclusion=conclusion, strength=float(strength), confidence=float(confidence)
    )


def _trace(output: bytes, elapsed: float, error: ExecutionError | None) -> Trace:
    timings = {}
    queries = []
    complete = False
    for line in output.splitlines(keepends=True):
        if not line.startswith(b"PLN:") or not line.endswith(b"\n"):
            continue
        event = json.loads(line[4:])
        stage = event.pop("stage")
        if stage in ("initialization", "insertion"):
            timings[f"{stage}_seconds"] = event["seconds"]
        elif stage == "query":
            queries.append(QueryResult.model_validate(event))
        elif stage == "error":
            error = ExecutionError.model_validate(event)
        elif stage == "complete":
            complete = True
    if not complete and not error:
        error = ExecutionError(type="WorkerError", message="missing native completion marker")
    return Trace(
        seconds=elapsed, queries=queries, error=error,
        reasoning_seconds=sum(q.seconds for q in queries), **timings,
    )


def reason(program: Program, search: Search) -> Trace:
    """No model, dataset fields or GPU state enter the fresh KB process."""
    request = json.dumps({"program": program.model_dump(), "search": search.model_dump()})
    start = perf_counter()
    error = None
    try:
        process = subprocess.run(
            [sys.executable, "-m", f"{__package__}.worker"],
            input=request.encode(), capture_output=True, timeout=search.timeout_seconds,
        )
        output = process.stdout
        if process.returncode:
            error = ExecutionError(
                type="WorkerError",
                message=f"exit {process.returncode}: {process.stderr.decode(errors='replace')[-1000:]}",
            )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or b""
        error = ExecutionError(type="Timeout", message="native wall time exceeded")
    except OSError as exc:
        output = b""
        error = ExecutionError(type=type(exc).__name__, message=str(exc))
    return _trace(output, perf_counter() - start, error)
