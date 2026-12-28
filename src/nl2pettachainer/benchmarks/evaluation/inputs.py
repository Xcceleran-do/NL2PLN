"""Read-only checks for the M3/M4 record format. Never run recovery or initialize a backend."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from ..augmented.formalization import (
    PROMPT_VERSION, FixtureConfig, chat_digest, format_request, request_for,
)
from ..augmented.runner import Augmented, AugmentedPrediction, Options
from ..baseline.prompt import PROMPT_SHA256, VERSION
from ..baseline.runner import Baseline, Prediction
from ..execution import config_digest, validate_prediction
from ..inference import ExecutionError, FakeConfig, Generation, Settings
from ..proofwriter import Example, ModelInput, parse_object
from ..sampling import load_manifest
from ..transformers_backend import TransformersConfig

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]


class Config(Settings):
    schema_version: Literal[1] = Field(alias="schema")
    backend: str
    synthetic: bool
    model: dict
    generation: Generation
    manifest_sha256: Digest
    repository_revision: Revision
    benchmark_code_sha256: Digest
    prompt_version: str
    prompt_sha256: Digest
    python: str
    pydantic: str
    system: str
    machine: str


class Engine(Settings):
    handler: Literal["PeTTa"]
    logic: Literal["pln"]
    isolation: Literal["process-per-example"]
    petta_revision: Revision | None
    pettachainer_revision: Revision
    swipl: str
    versions: dict[str, str]


class AugmentedConfig(Config):
    pipeline: Literal["augmented-v1"]
    compiler: Literal["pettachainer.horn.v1+signed-v1"]
    options: Options
    dspy: str
    engine: Engine
    model_calls: Literal[1]
    retries: Literal[0]
    repairs: Literal[0]


class Session(Settings):
    started_utc: str
    start_index: int = Field(ge=0)
    limit: int = Field(gt=0)
    initialization_seconds: float = Field(ge=0)
    error: ExecutionError | None = None


@dataclass(frozen=True)
class Run:
    metadata: dict
    rows: list[Prediction | AugmentedPrediction]
    predictions_sha256: str


@dataclass(frozen=True)
class Pair:
    examples: list[Example]
    baseline: Run
    augmented: Run
    manifest_size: int
    synthetic: bool

    @property
    def incomplete(self) -> bool:
        return len(self.examples) < self.manifest_size


def _provider(config: Config, runtime: dict) -> None:
    augmented = isinstance(config, AugmentedConfig)
    if config.generation.model_fields_set != set(Generation.model_fields):
        raise ValueError("incomplete generation configuration")
    if config.model.get("thinking") is not False:
        raise ValueError("expected explicit thinking disabled")
    if not isinstance(runtime, dict) or not runtime:
        raise ValueError("missing runtime metadata")
    if config.synthetic:
        if config.backend != ("fixture" if augmented else "fake"):
            raise ValueError("unexpected synthetic backend")
        if augmented:
            FixtureConfig.model_validate(config.model)
            TypeAdapter(Digest).validate_python(config.model.get("revision"))
        else:
            FakeConfig.model_validate(config.model)
        return

    if config.backend != "transformers":
        raise ValueError("unrecognized research backend")
    model = TransformersConfig.model_validate(config.model)
    if model.model.startswith("synthetic/"):
        raise ValueError("expected a real checkpoint with thinking disabled")
    if model.revision != runtime.get("resolved_revision"):
        raise ValueError("model revision mismatch")
    required = {"torch", "accelerate", "transformers", "cuda", "device_map", "gpus",
                "template_sha256", "eos_ids"}
    if (
        not required <= runtime.keys()
        or not isinstance(runtime["device_map"], dict) or not runtime["device_map"]
        or not isinstance(runtime["gpus"], list)
        or not all(runtime[k] for k in ("torch", "transformers", "accelerate", "eos_ids"))
    ):
        raise ValueError("incomplete Transformers runtime metadata")
    TypeAdapter(Digest).validate_python(runtime["template_sha256"])
    placement = {str(v).removeprefix("cuda:") for v in runtime["device_map"].values()}
    if model.device == "balanced":
        if len(placement) < 2 or not all(v.isdigit() for v in placement):
            raise ValueError("invalid balanced placement")
    elif placement != {model.device.removeprefix("cuda:")}:
        raise ValueError("incorrect recorded device")
    if model.device != "cpu" and not runtime["gpus"]:
        raise ValueError("missing GPU information")


def _pipeline(path: Path, config: Config):
    if isinstance(config, AugmentedConfig):
        probe = ModelInput("A.", ("A.",), (), "B.")
        digest = chat_digest(format_request(request_for(probe)))
        if config.prompt_version != PROMPT_VERSION or config.prompt_sha256 != digest:
            raise ValueError("augmented prompt mismatch")
        return Augmented(config.options, path)
    if config.prompt_version != VERSION or config.prompt_sha256 != PROMPT_SHA256:
        raise ValueError("baseline prompt mismatch")
    return Baseline()


def _check_augmented(path: Path, row: AugmentedPrediction, generation: Generation) -> None:
    journal = parse_object((path / "calls" / f"{row.seed}.json").read_text(encoding="utf-8"))
    settings = generation.model_dump()
    settings["seed"] = row.seed
    if journal != {
        "identity": {"prompt_sha256": row.prompt_sha256, "generation": settings},
        "inference": row.inference.model_dump(),
    }:
        raise ValueError("model-call journal mismatch")
    durations = [row.total_seconds, row.formalization_seconds, row.translation.compilation_seconds]
    trace = row.native
    if trace:
        if not trace.error and (trace.initialization_seconds is None or trace.insertion_seconds is None):
            raise ValueError("missing completed native stage timing")
        durations.extend([trace.seconds, trace.initialization_seconds, trace.insertion_seconds])
        durations.extend(q.seconds for q in trace.queries)
        if not math.isclose(trace.reasoning_seconds, sum(q.seconds for q in trace.queries)):
            raise ValueError("query timing mismatch")
    if any(t is not None and t < 0 for t in durations):
        raise ValueError("negative duration")


def _read(path: Path, examples: list[Example], digest: str, synthetic: bool, *, augmented: bool) -> Run:
    meta = parse_object((path / "run.json").read_text(encoding="utf-8"))
    raw = meta.get("config")
    config = (AugmentedConfig if augmented else Config).model_validate(raw)
    if config.manifest_sha256 != digest:
        raise ValueError("manifest checksum mismatch")
    if config.synthetic != synthetic:
        raise ValueError("synthetic mode mismatch, use --synthetic only for synthetic pairs")
    _provider(config, meta.get("runtime"))
    pipeline = _pipeline(path, config)
    fingerprint = config_digest(raw)
    sessions = meta.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        raise ValueError("missing initialization sessions")
    covered = 0
    for item in sessions:
        session = Session.model_validate(item)
        if session.start_index > covered or not session.start_index < session.limit <= len(examples):
            raise ValueError("invalid session range")
        if not session.error:
            covered = max(covered, session.limit)

    rows = []
    seen = set()
    checksum = hashlib.sha256()
    with (path / "predictions.jsonl").open("rb") as stream:
        for index, line in enumerate(stream):
            checksum.update(line)
            if not line.endswith(b"\n"):
                raise ValueError("unterminated prediction, recover using the runner")
            obj = parse_object(line.decode("utf-8"))
            row = validate_prediction(obj, examples, seen, raw, fingerprint, pipeline)
            if row.model_fields_set != set(pipeline.row_type.model_fields):
                raise ValueError(f"incomplete prediction schema at {index}")
            completion = row.inference.completion
            if completion and (completion.output_tokens or 0) > config.generation.max_new_tokens:
                raise ValueError("output exceeds configured token budget")
            if isinstance(row, AugmentedPrediction):
                _check_augmented(path, row, config.generation)
            seen.add(row.example_id)
            rows.append(row)
    if any(s["start_index"] > len(rows) for s in sessions):
        raise ValueError("session starts beyond persisted predictions")
    if not rows or len(rows) > covered:
        raise ValueError("empty run or rows outside initialized sessions")
    return Run(meta, rows, checksum.hexdigest())


def align(
    root: Path, manifest: Path, baseline: Path, augmented: Path, *,
    synthetic: bool = False, partial: bool = False,
) -> Pair:
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    examples = load_manifest(root, manifest)
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
        raise ValueError("manifest changed during evaluation")
    a = _read(baseline, examples, digest, synthetic, augmented=False)
    b = _read(augmented, examples, digest, synthetic, augmented=True)
    if len(a.rows) != len(b.rows):
        raise ValueError("unequal prefixes, no implicit intersection")
    if len(a.rows) != len(examples) and not (partial and examples[0].source.split == "dev"):
        raise ValueError("missing predictions, only dev prefixes support --partial")
    left, right = a.metadata["config"], b.metadata["config"]
    for key in ("repository_revision", "benchmark_code_sha256", "system", "machine", "python", "pydantic"):
        if left[key] != right[key]:
            raise ValueError(f"incompatible {key}")
    for key in Generation.model_fields:
        if key != "max_new_tokens" and left["generation"][key] != right["generation"][key]:
            raise ValueError(f"incompatible generation setting {key}")
    if not synthetic and (left["model"] != right["model"] or a.metadata["runtime"] != b.metadata["runtime"]):
        raise ValueError("incompatible model or runtime")
    return Pair(examples[:len(a.rows)], a, b, len(examples), synthetic)
