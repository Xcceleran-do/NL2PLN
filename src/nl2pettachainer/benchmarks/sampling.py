"""Deterministic, proportional sampling and verifiable ProofWriter manifests."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from .proofwriter import Example, Label, Source, load_examples, parse_object, statistics

ALGORITHM = "sha256-rank-largest-remainder-v1"
STRATA = ("none", "label", "depth", "joint")


class Sampling(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    size: StrictInt = Field(gt=0)
    seed: StrictInt = 42
    labels: tuple[Label, ...] = ()
    depths: tuple[Annotated[StrictInt, Field(ge=0)], ...] = ()
    stratify: Literal["none", "label", "depth", "joint"] = "joint"

    def group(self, example: Example) -> str:
        label = example.label if self.stratify in ("label", "joint") else "*"
        depth = "NA" if example.depth is None else str(example.depth)
        return f"{label}/{depth if self.stratify in ('depth', 'joint') else '*'}"


def sample_ids(examples: Iterable[Example], config: Sampling) -> list[str]:
    """Keep ranks and IDs only. Break quota ties by seeded rank, independent of input order."""
    groups = defaultdict(list)
    seen = set()

    def rank(key: str) -> bytes:
        return hashlib.sha256(f"{config.seed}:{key}".encode()).digest()

    for example in examples:
        if config.labels and example.label not in config.labels:
            continue
        if config.depths and example.depth not in config.depths:
            continue
        key = example.id
        if key in seen:
            raise ValueError(f"duplicate example {key}")
        seen.add(key)
        groups[config.group(example)].append((rank(key), key))

    total = len(seen)
    if total < config.size:
        raise ValueError(f"requested {config.size} questions, only {total} eligible")

    # Hamilton allocation using integer remainders avoids floating-point quota ties.
    quotas = {}
    remainders = []
    for group, members in groups.items():
        quotas[group], remainder = divmod(config.size * len(members), total)
        remainders.append((-remainder, rank(group), group))
    for _, _, group in sorted(remainders)[: config.size - sum(quotas.values())]:
        quotas[group] += 1

    selected = []
    for group, members in groups.items():
        selected.extend(sorted(members)[: quotas[group]])
    return [key for _, key in sorted(selected)]


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def _resolve(root: Path, source: Source, ids: list[str]) -> list[Example]:
    wanted = set(ids)
    if len(wanted) != len(ids):
        raise ValueError("duplicate selected IDs")
    selected = {e.id: e for e in load_examples(root, source) if e.id in wanted}
    if wanted - selected.keys():
        raise ValueError("manifest contains IDs missing from the source")
    return [selected[key] for key in ids]


def _inputs(examples: list[Example]) -> bytes:
    # IDs and evaluation annotations stay outside the model-facing JSONL.
    return "".join(_json(asdict(e.inputs)) for e in examples).encode("utf-8")


def _manifest(
    source: Source, digest: str, config: Sampling, examples: list[Example], inputs: bytes
) -> dict:
    return {
        "dataset": source.dataset,
        "release": source.release,
        "world": source.world,
        "source": asdict(source),
        "source_file": source.path.as_posix(),
        "source_sha256": digest,
        "algorithm": ALGORITHM,
        "sampling": config.model_dump(mode="json"),
        "ids": [e.id for e in examples],
        "statistics": statistics(examples),
        "inputs_sha256": hashlib.sha256(inputs).hexdigest(),
    }


def export_sample(root: Path, source: Source, config: Sampling, directory: Path) -> dict:
    """Create a new sample directory. Never overwrite a previous evaluation."""
    digest = _checksum(root / source.path)
    ids = sample_ids(load_examples(root, source), config)
    examples = _resolve(root, source, ids)
    if _checksum(root / source.path) != digest:
        raise ValueError("source changed during sampling")
    inputs = _inputs(examples)
    manifest = _manifest(source, digest, config, examples, inputs)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "inputs.jsonl").write_bytes(inputs)
    (directory / "manifest.json").write_bytes(_json(manifest).encode("utf-8"))
    return manifest


def load_manifest(root: Path, path: Path) -> list[Example]:
    """Resolve the exact ordered IDs and verify the source, inputs and sampling metadata."""
    manifest = parse_object(path.read_text(encoding="utf-8"))
    try:
        source = Source(**manifest["source"])
        config = Sampling(**manifest["sampling"])
        ids = manifest["ids"]
        if not isinstance(ids, list) or not all(isinstance(key, str) for key in ids):
            raise ValueError("invalid selected IDs")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid manifest: {exc}") from exc
    digest = _checksum(root / source.path)
    if digest != manifest.get("source_sha256"):
        raise ValueError("source checksum mismatch")
    if _checksum(path.with_name("inputs.jsonl")) != manifest.get("inputs_sha256"):
        raise ValueError("model inputs checksum mismatch")
    if ids != sample_ids(load_examples(root, source), config):
        raise ValueError("selected IDs do not match the sampling configuration")
    examples = _resolve(root, source, ids)
    expected = _manifest(source, digest, config, examples, _inputs(examples))
    if _json(manifest) != _json(expected):
        raise ValueError("manifest metadata or model inputs mismatch")
    return examples
