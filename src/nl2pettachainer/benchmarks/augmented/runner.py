"""Unscored, one-call signed formalization and native PLN execution."""

from __future__ import annotations

import json
import subprocess
from importlib.metadata import distribution, version
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import Literal

from ...compiler import CONTRACT_VERSION
from ...models import SignedTranslationDraft, TranslateRequest
from ..execution import Prediction, execute, save_json
from ..inference import Backend, Chat, ExecutionError, Generation, Inference, Settings, invoke
from ..proofwriter import ModelInput, parse_object
from . import compact
from .formalization import (
    PROMPT_VERSION, Program, chat_digest, compile_program, parse_draft, prompt_digest, render, request_for,
)
from .native import Search, Trace, parse_answer, reason
from .policy import Decision, Policy, classify


def native_metadata() -> dict:
    spec = find_spec("pettachainer")
    if not spec or not spec.origin:
        raise RuntimeError("install the editable PeTTaChainer checkout")
    package = Path(spec.origin).resolve().parent
    revision = subprocess.check_output(
        ["git", "-C", str(package), "rev-parse", "HEAD"], text=True,
    ).strip()
    petta = json.loads(distribution("petta").read_text("direct_url.json") or "{}")
    return {
        "logic": "pln", "handler": "PeTTa", "isolation": "process-per-example",
        "pettachainer_revision": revision,
        "petta_revision": petta.get("vcs_info", {}).get("commit_id"),
        "swipl": subprocess.check_output(["swipl", "--version"], text=True).strip(),
        "versions": {p: version(p) for p in ("janus-swi", "petta", "pettachainer")},
    }


class Options(Settings):
    search: Search = Search()
    policy: Policy = "bounded-owa-v1"


class Translation(Settings):
    draft: SignedTranslationDraft | None = None
    program: Program | None = None
    error: ExecutionError | None = None
    compilation_seconds: float | None = None


def translate(
    request: TranslateRequest, inference: Inference, *, compact_facts: int | None = None,
    compact_version: str = compact.VERSION,
) -> Translation:
    if inference.error:
        return Translation(error=inference.error)
    try:
        draft = parse_draft(
            request, inference.completion, compact_facts=compact_facts, compact_version=compact_version,
        )
    except (ValueError, RecursionError) as exc:
        return Translation(error=ExecutionError(type=type(exc).__name__, message=str(exc)))
    start = perf_counter()
    try:
        program = compile_program(draft)
    except ValueError as exc:
        return Translation(
            draft=draft, error=ExecutionError(type=type(exc).__name__, message=str(exc)),
            compilation_seconds=perf_counter() - start,
        )
    return Translation(draft=draft, program=program, compilation_seconds=perf_counter() - start)


def decide(translation: Translation, trace: Trace | None, options: Options, failed: bool) -> Decision:
    if translation.error:
        status = "compilation_error" if translation.draft else "formalization_error"
        return Decision(
            status="backend_error" if failed else status, label=None,
            rationale=translation.error.message,
        )
    if trace is None:
        raise ValueError("missing native trace")
    return classify(translation.program, trace, options.search, options.policy)


class AugmentedPrediction(Prediction):
    prompt_sha256: str
    max_new_tokens: int
    model_calls: Literal[1] = 1
    retries: Literal[0] = 0
    repairs: Literal[0] = 0
    options: Options
    translation: Translation
    native: Trace | None
    rationale: str
    formalization_seconds: float
    total_seconds: float
    restored_call: bool


class Augmented:
    row_type = AugmentedPrediction

    def __init__(self, options: Options, output: Path, prompt_version: str = PROMPT_VERSION):
        self.prompt_version = prompt_version
        self.options = options
        self.calls = output / "calls"

    def _call(self, backend: Backend, chat: Chat, settings: Generation) -> tuple[Inference, bool]:
        # Each manifest position has a distinct seed. A crash during native search
        # must not give the translator a second chance to sample another draft.
        self.calls.mkdir(exist_ok=True)
        path = self.calls / f"{settings.seed}.json"
        identity = {"prompt_sha256": chat_digest(chat), "generation": settings.model_dump()}
        if path.exists():
            saved = parse_object(path.read_text(encoding="utf-8"))
            if saved.get("identity") != identity or not saved.get("inference"):
                raise RuntimeError("inconsistent or unfinished model call, refusing to resample")
            return Inference.model_validate(saved["inference"]), True
        save_json(path, {"identity": identity})
        start = perf_counter()
        try:
            inference = invoke(backend, chat, settings)
        except KeyboardInterrupt:
            interrupted = Inference(
                seconds=perf_counter() - start,
                error=ExecutionError(type="KeyboardInterrupt", message="generation interrupted"),
            )
            save_json(path, {"identity": identity, "inference": interrupted.model_dump()})
            raise
        save_json(path, {"identity": identity, "inference": inference.model_dump()})
        return inference, False

    def metadata(self) -> dict:
        return {
            "pipeline": "augmented-v1", "prompt_version": self.prompt_version,
            "prompt_sha256": prompt_digest(self.prompt_version),
            "compiler": CONTRACT_VERSION + "+signed-v1", "dspy": version("dspy"),
            "engine": native_metadata(), "options": self.options.model_dump(),
            "model_calls": 1, "retries": 0, "repairs": 0,
        }

    def _translate(self, inputs: ModelInput, inference: Inference) -> Translation:
        request = request_for(inputs)
        if self.prompt_version in compact.PROMPTS:
            return translate(
                request, inference, compact_facts=len(inputs.facts), compact_version=self.prompt_version,
            )
        return translate(request, inference)

    def predict(self, inputs: ModelInput, backend: Backend, settings: Generation) -> dict:
        start = perf_counter()
        chat = render(inputs, self.prompt_version)
        inference, restored = self._call(backend, chat, settings)
        previous_seconds = inference.seconds if restored else 0
        translation = self._translate(inputs, inference)
        formalization = previous_seconds + perf_counter() - start - (translation.compilation_seconds or 0)
        trace = reason(translation.program, self.options.search) if translation.program else None
        decision = decide(translation, trace, self.options, inference.error is not None)
        return dict(
            prompt_sha256=chat_digest(chat), inference=inference, translation=translation,
            max_new_tokens=settings.max_new_tokens, native=trace, options=self.options,
            status=decision.status, predicted_label=decision.label, rationale=decision.rationale,
            restored_call=restored, formalization_seconds=formalization,
            total_seconds=previous_seconds + perf_counter() - start,
        )

    def consistent(self, row: Prediction, inputs: ModelInput, config: dict) -> bool:
        """Replay deterministic validation and policy only. Never regenerate or query again."""
        if not isinstance(row, AugmentedPrediction) or row.options != self.options:
            return False
        if row.prompt_sha256 != chat_digest(render(inputs, self.prompt_version)):
            return False
        translation = self._translate(inputs, row.inference)
        exclude = {"compilation_seconds"}
        if translation.model_dump(exclude=exclude) != row.translation.model_dump(exclude=exclude):
            return False
        if (row.native is None) != (translation.program is None):
            return False
        if row.native and not row.native.error:
            for query in row.native.queries:
                source = getattr(translation.program, query.side)
                if query.answers != [parse_answer(raw, source) for raw in query.raw]:
                    return False
        decision = decide(translation, row.native, self.options, row.inference.error is not None)
        return (
            row.max_new_tokens == config["generation"]["max_new_tokens"]
            and (row.status, row.predicted_label, row.rationale)
            == (decision.status, decision.label, decision.rationale)
        )


def run(
    root: Path,
    manifest: Path,
    output: Path,
    backend: Backend,
    generation: Generation,
    *,
    options: Options = Options(),
    prompt_version: str = PROMPT_VERSION,
    limit: int | None = None,
    resume: bool = False,
) -> int:
    return execute(
        Augmented(options, output, prompt_version), root, manifest, output, backend, generation,
        limit=limit, resume=resume,
    )
