"""Streaming adapter for the synthetic OWA main-task files in ProofWriter."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

RELEASE = "V2020.12.3"
SPLITS = ("train", "dev", "test")
SUBSETS = ("depth-0", "depth-1", "depth-2", "depth-3", "depth-5")
Label = Literal["True", "False", "Unknown"]
LABELS = ("True", "False", "Unknown")


@dataclass(frozen=True)
class Source:
    dataset: ClassVar[str] = "ProofWriter"
    release: ClassVar[str] = RELEASE
    world: ClassVar[str] = "OWA"
    split: str
    subset: str = "depth-5"

    def __post_init__(self):
        if self.split not in SPLITS or self.subset not in SUBSETS:
            raise ValueError(f"Unsupported OWA source: {self.subset}/{self.split}")

    @property
    def path(self) -> Path:
        return Path(self.world, self.subset, f"meta-{self.split}.jsonl")


@dataclass(frozen=True)
class ModelInput:
    """The only fields intended for a model. Use context OR the ordered facts and rules."""

    context: str
    facts: tuple[str, ...]
    rules: tuple[str, ...]
    question: str


@dataclass(frozen=True)
class Example:
    source: Source
    theory_id: str
    question_id: str
    inputs: ModelInput
    label: Label
    depth: int | None
    theory_depth: int
    # Retain original annotations without copying a whole theory for every question.
    theory_annotations: dict = field(repr=False, compare=False)
    question_annotations: dict = field(repr=False, compare=False)

    @property
    def id(self) -> str:
        return (
            f"proofwriter/{self.source.release}/{self.source.world}/"
            f"{self.source.subset}/{self.source.split}/"
            f"{self.theory_id}/{self.question_id}"
        )


def normalize_label(value: object) -> Label:
    if value is True:
        return "True"
    if value is False:
        return "False"
    if value == "Unknown":
        return "Unknown"
    raise ValueError(f"invalid OWA answer {value!r}")


def _object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_number(token: str):
    raise ValueError(f"invalid JSON number {token}")


def parse_object(text: str) -> dict:
    """Reject duplicate keys before they can silently replace a question or manifest field."""
    record = json.loads(text, object_pairs_hook=_object, parse_constant=_invalid_number)
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    return record


def _text(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty text for {key}")
    return value


def _number(record: dict, key: str) -> int:
    value = record.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"expected nonnegative integer for {key}")
    return value


def _entries(record: dict, key: str, prefix: str) -> Iterator[tuple[str, dict]]:
    entries = record.get(key)
    if not isinstance(entries, dict):
        raise ValueError(f"expected object for {key}")
    for name, item in entries.items():
        if not re.fullmatch(rf"{prefix}[1-9][0-9]*", name) or not isinstance(item, dict):
            raise ValueError(f"invalid {key} entry {name!r}")
        _text(item, "representation")
        yield name, item


def _sentences(record: dict, key: str, prefix: str, count: str) -> tuple[str, ...]:
    texts = tuple(_text(item, "text") for _, item in _entries(record, key, prefix))
    if len(texts) != _number(record, count):
        raise ValueError(f"{count} does not match {key}")
    return texts


def _validate_annotations(record: dict, list_key: str, *text_keys: str) -> None:
    # Proofs are optional, evaluation-only payloads. Never interpret their logic here.
    entries = record.get(list_key, [])
    if not isinstance(entries, list) or any(not isinstance(item, dict) for item in entries):
        raise ValueError(f"expected a list of objects for {list_key}")
    for key in text_keys:
        if key in record:
            _text(record, key)


def _proof_depth(question: dict, label: Label, maximum: int) -> int | None:
    # Unknown QDep may describe a failed search, never a successful proof.
    if label == "Unknown":
        if question.get("QDep") not in (None, ""):
            _number(question, "QDep")
        return None
    depth = _number(question, "QDep")
    if depth > maximum:
        raise ValueError("QDep exceeds maxD")
    return depth


def _flatten(record: dict, source: Source, theory_id: str) -> Iterator[Example]:
    context = _text(record, "theory")
    facts = _sentences(record, "triples", "triple", "NFact")
    rules = _sentences(record, "rules", "rule", "NRule")
    if context != " ".join((*facts, *rules)):
        raise ValueError("theory does not match the ordered facts and rules")
    maximum = _number(record, "maxD")
    _validate_annotations(record, "proofDetails", "allProofs")
    if not record.get("questions"):
        raise ValueError("missing or empty questions")
    annotations = {key: value for key, value in record.items() if key != "questions"}
    for qid, question in _entries(record, "questions", "Q"):
        try:
            text = _text(question, "question")
            label = normalize_label(question.get("answer"))
            depth = _proof_depth(question, label, maximum)
            _validate_annotations(question, "proofsWithIntermediates", "proofs", "strategy")
        except ValueError as exc:
            raise ValueError(f"{qid}: {exc}") from exc
        yield Example(
            source, theory_id, qid, ModelInput(context, facts, rules, text),
            label, depth, maximum, annotations, question,
        )


def load_examples(root: Path, source: Source) -> Iterator[Example]:
    """Yield questions in file and object order. Exhaust the iterator to validate the file."""
    path = root / source.path
    seen = set()
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            theory_id = ""
            try:
                record = parse_object(line.decode("utf-8"))
                theory_id = _text(record, "id")
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", theory_id):
                    raise ValueError("invalid theory id")
                if theory_id in seen:
                    raise ValueError("duplicate theory id")
                seen.add(theory_id)
                yield from _flatten(record, source, theory_id)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number} {theory_id}: {exc}") from exc
    if not seen:
        raise ValueError(f"{path}: empty dataset")


def statistics(examples: Iterable[Example]) -> dict:
    """All distributions count questions. Each unique theory is counted once separately."""
    ids = set()
    labels, depths, maxima = Counter(), Counter(), Counter()
    for example in examples:
        ids.add(example.theory_id)
        labels[example.label] += 1
        depths["NA" if example.depth is None else str(example.depth)] += 1
        maxima[str(example.theory_depth)] += 1
    return {
        "questions": sum(labels.values()),
        "unique_theories": len(ids),
        "labels": dict(labels),
        "depths": dict(depths),
        "theory_depths": dict(maxima),
    }
