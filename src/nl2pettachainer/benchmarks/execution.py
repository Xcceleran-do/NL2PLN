"""Single-writer, ordered inference over a verified ProofWriter manifest."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Literal, Protocol

from .inference import Backend, ExecutionError, Generation, Inference, Settings
from .proofwriter import Example, Label, ModelInput, parse_object
from .sampling import load_manifest


class Prediction(Settings):
    example_id: str
    config_sha256: str
    synthetic: bool
    seed: int
    attempts: Literal[1] = 1
    status: str
    predicted_label: Label | None
    inference: Inference


class Pipeline(Protocol):
    row_type: type[Prediction]

    def metadata(self) -> dict: ...

    def predict(self, inputs: ModelInput, backend: Backend, settings: Generation) -> dict: ...

    def consistent(self, row: Prediction, inputs: ModelInput, config: dict) -> bool: ...


def _identity(backend: Backend, generation: Generation, manifest_hash: str, pipeline: Pipeline) -> dict:
    package = Path(__file__).resolve().parent
    revision = subprocess.check_output(
        ["git", "-C", str(package), "rev-parse", "HEAD"], text=True
    ).strip()
    code = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        code.update(path.relative_to(package).as_posix().encode() + b"\0" + path.read_bytes())
    return {
        "schema": 1,
        "backend": backend.name,
        "synthetic": backend.synthetic,
        "model": backend.config.model_dump(mode="json"),
        "generation": generation.model_dump(mode="json"),
        **pipeline.metadata(),
        "manifest_sha256": manifest_hash,
        "repository_revision": revision,
        "benchmark_code_sha256": code.hexdigest(),
        "python": platform.python_version(),
        "pydantic": version("pydantic"),
        "machine": platform.machine(),
        "system": platform.system(),
    }


def save_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _seed(base: int, position: int) -> int:
    # Position is stable under resume. It is never supplied as message content.
    return (base + position) % 2**32


def config_digest(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def validate_prediction(
    obj: dict, examples: list[Example], seen: set[str], config: dict,
    config_hash: str, pipeline: Pipeline,
) -> Prediction:
    """Pure validation shared by writer recovery and offline scoring."""
    row = pipeline.row_type.model_validate(obj)
    position = len(seen)
    if row.example_id in seen:
        raise ValueError(f"duplicate prediction {row.example_id}")
    if position >= len(examples) or examples[position].id != row.example_id:
        raise ValueError(f"prediction order mismatch at position {position}")
    if (
        row.config_sha256 != config_hash
        or row.seed != _seed(config["generation"]["seed"], position)
        or row.synthetic != config["synthetic"]
        or not pipeline.consistent(row, examples[position].inputs, config)
    ):
        raise ValueError(f"inconsistent prediction at position {position}")
    return row


def _recover(path: Path, examples: list[Example], config: dict, config_hash: str, pipeline: Pipeline) -> int:
    """Only a verified prefix can resume. Preserve interrupted final bytes separately."""
    seen = set()
    with path.open("r+b") as stream:
        while line := stream.readline():
            terminated = line.endswith(b"\n")
            try:
                obj = parse_object(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                if terminated:
                    raise
                # A process can die halfway through a JSONL write.
                with NamedTemporaryFile(
                    dir=path.parent, prefix=f"predictions.{len(seen)}.", suffix=".partial",
                    delete=False,
                ) as saved:
                    saved.write(line)
                    saved.flush()
                    os.fsync(saved.fileno())
                stream.truncate(stream.tell() - len(line))
                break
            row = validate_prediction(obj, examples, seen, config, config_hash, pipeline)
            seen.add(row.example_id)
            if not terminated:
                stream.write(b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return len(seen)


def _initialize(backend: Backend, metadata: dict, path: Path, start: int, limit: int) -> None:
    session = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "start_index": start,
        "limit": limit,
    }
    before = perf_counter()
    try:
        runtime = backend.initialize()
        if metadata.setdefault("runtime", runtime) != runtime:
            raise ValueError("backend runtime, hardware or dependency versions changed")
    except Exception as exc:
        session["error"] = ExecutionError(type=type(exc).__name__, message=str(exc)).model_dump()
        raise RuntimeError(f"backend initialization failed: {exc}") from exc
    finally:
        session["initialization_seconds"] = perf_counter() - before
        metadata["sessions"].append(session)
        save_json(path, metadata)


def execute(
    pipeline: Pipeline,
    root: Path,
    manifest: Path,
    output: Path,
    backend: Backend,
    generation: Generation,
    *,
    limit: int | None = None,
    resume: bool = False,
) -> int:
    """Run at most the first limit entries, counting previously persisted rows."""
    import fcntl  # Linux/Kaggle advisory lock, released even on process termination.

    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    examples = load_manifest(root, manifest)
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
        raise ValueError("manifest changed during verification")
    stop = len(examples) if limit is None else limit
    if not 1 <= stop <= len(examples):
        raise ValueError(f"limit must be between 1 and {len(examples)}")
    if getattr(backend.config, "thinking", None) is not False:
        raise ValueError("the benchmark requires thinking disabled")
    config = _identity(backend, generation, digest, pipeline)
    config_hash = config_digest(config)
    run_file = output / "run.json"
    predictions = output / "predictions.jsonl"
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            metadata = parse_object(run_file.read_text(encoding="utf-8"))
            if metadata.get("config") != config or not isinstance(metadata.get("sessions"), list):
                raise ValueError("resume configuration mismatch")
            if predictions.stat().st_size and "runtime" not in metadata:
                raise ValueError("missing backend runtime metadata for existing predictions")
            start = _recover(predictions, examples, config, config_hash, pipeline)
            if stop < start:
                raise ValueError("limit is below the number of completed predictions")
            if stop == start:
                return start
        else:
            metadata = {"config": config, "sessions": []}
            predictions.touch(exist_ok=False)
            save_json(run_file, metadata)
            start = 0

        _initialize(backend, metadata, run_file, start, stop)
        with predictions.open("ab") as stream:
            for position in range(start, stop):
                example = examples[position]
                seed = _seed(generation.seed, position)
                settings = generation.model_copy(update={"seed": seed})
                row = pipeline.row_type(
                    example_id=example.id, config_sha256=config_hash,
                    synthetic=backend.synthetic, seed=seed,
                    **pipeline.predict(example.inputs, backend, settings),
                )
                stream.write((row.model_dump_json() + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
                print(f"{position + 1}/{stop} {row.status}", file=sys.stderr, flush=True)
                if row.inference.error:
                    raise RuntimeError(f"backend error saved at position {position}, stopping")
                if row.status == "native_error":
                    raise RuntimeError(f"native error saved at position {position}, stopping")
    return stop
