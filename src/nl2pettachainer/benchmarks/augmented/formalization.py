"""Format the production translation signature for one local, audited chat call."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Literal

from ...compiler import compile_query, compile_translation
from ...models import (
    FactDraft, SignedTranslationDraft, TranslateRequest, VariableTerm,
)
from ..inference import Chat, Completion, Generation, Settings
from ..proofwriter import ModelInput, parse_object
from . import compact

PROMPT_VERSION = "signed-translation-v1"
VERSIONS = (PROMPT_VERSION, *compact.PROMPTS)
NAMESPACE = "bench"
INSTRUCTIONS = """
Return only a JSON object with the single key "draft". Do not use Markdown or explain.
Produce exactly one statement per sentence, with source_sentence_indexes=[its index].
Use one conclusion per rule. Use unary attributes and binary relations consistently,
symbol arguments for named entities and variable arguments for universally bound terms.
Use variable values such as "$x". Omit truth for categorical assertions (defaults to 1/1).
Use negated=true on the atom itself for explicit negation in any position, including
a rule condition, conclusion or query. Never encode negation in a predicate name.
Preserve the original polarity. Do not answer the question or add derived facts.
Translate the single question as a ground atom at source_query_index=0 even if unsupported.
"""


def request_for(inputs: ModelInput) -> TranslateRequest:
    if not isinstance(inputs, ModelInput):
        raise TypeError("formalization requires ModelInput")
    return TranslateRequest(
        sentences=[*inputs.facts, *inputs.rules], queries=[inputs.question],
        require_query_support=False, namespace=NAMESPACE,
    )


def format_request(request: TranslateRequest) -> Chat:
    # Use only the formatting API. No dspy.LM, Predict, JSON repair or fallback call.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import dspy
    from ...backends.dspy_backend import PeTTaTranslationSignature

    signature = PeTTaTranslationSignature.with_updated_fields("draft", type_=SignedTranslationDraft)
    system, user = dspy.JSONAdapter().format(
        signature=signature, demos=[], inputs={
            "sentences": request.sentences,
            "queries": request.queries,
            "context_statements": request.context.statements,
            "allowed_predicates": request.context.predicates,
            "predicate_schema": [p.model_dump() for p in request.context.predicate_schema],
            "require_query_support": request.require_query_support,
            "namespace": request.namespace,
            "validator_feedback": "",
        },
    )
    if (system["role"], user["role"]) != ("system", "user"):
        raise ValueError("unexpected DSPy message layout")
    return Chat(system["content"] + INSTRUCTIONS, user["content"])


def render(inputs: ModelInput, version: str) -> Chat:
    request = request_for(inputs)
    if version in compact.PROMPTS:
        return compact.format_chat(request, len(inputs.facts), version)
    if version != PROMPT_VERSION:
        raise ValueError("unsupported formalization version")
    return format_request(request)


def prompt_digest(version: str) -> str:
    probe = ModelInput("A.", ("A.",), (), "B.")
    return chat_digest(render(probe, version))


def chat_digest(chat: Chat) -> str:
    return hashlib.sha256(f"{chat.system}\0{chat.user}".encode()).hexdigest()


def parse_draft(
    request: TranslateRequest, completion: Completion, *, compact_facts: int | None = None,
    compact_version: str = compact.VERSION,
) -> SignedTranslationDraft:
    from ...service import TranslationService

    if completion.finish_reason not in ("eos", "stop"):
        raise ValueError(f"incomplete formalization: {completion.finish_reason}")
    obj = parse_object(completion.raw)
    if compact_facts is not None:
        obj = {"draft": compact.expand(obj, request, compact_facts, compact_version)}
    if set(obj) != {"draft"}:
        raise ValueError("expected exactly one draft field")
    draft = SignedTranslationDraft.model_validate(obj["draft"], strict=True)
    TranslationService.validate_draft_mapping(request, draft)
    indexes = [stmt.source_sentence_indexes for stmt in draft.statements]
    if sorted(indexes) != [[i] for i in range(len(request.sentences))]:
        raise ValueError("require one statement per input sentence with exact provenance")
    if len(draft.queries) != 1 or not draft.statements:
        raise ValueError("expected statements and one query")
    query = draft.queries[0].atom
    if any(isinstance(term, VariableTerm) for term in query.arguments):
        raise ValueError("benchmark query must be ground")

    atoms = [query]
    for statement in draft.statements:
        if isinstance(statement, FactDraft):
            atoms.append(statement.atom)
        else:
            if len(statement.conclusions) != 1:
                raise ValueError("expected a single rule conclusion")
            atoms.extend(statement.premises)
            atoms.extend(statement.conclusions)
    arities = {}
    for atom in atoms:
        if len(atom.arguments) not in (1, 2) or any(
            term.kind not in ("symbol", "variable") for term in atom.arguments
        ):
            raise ValueError("expected unary or binary atom with symbol/variable arguments")
        if arities.setdefault(atom.predicate, len(atom.arguments)) != len(atom.arguments):
            raise ValueError(f"inconsistent arity for {atom.predicate}")
    return draft


class Program(Settings):
    statements: list[str]
    query: str
    complement: str


def compile_program(draft: SignedTranslationDraft) -> Program:
    statements, queries = compile_translation(draft, NAMESPACE)
    atom = draft.queries[0].atom
    complement = atom.model_copy(update={"negated": not atom.negated})
    if len({s.proof_id for s in statements}) != len(statements):
        raise ValueError("ambiguous proof IDs with different truth values")
    return Program(
        statements=[s.source for s in statements], query=queries[0].source,
        complement=compile_query(complement, NAMESPACE),
    )


class FixtureConfig(Settings):
    model: Literal["synthetic/formalization"] = "synthetic/formalization"
    revision: str
    thinking: Literal[False] = False


class FixtureBackend:
    """Replay hand-authored JSON completions keyed by a hash of the rendered chat."""

    name = "fixture"
    synthetic = True

    def __init__(self, path: Path):
        data = path.read_bytes()
        self.config = FixtureConfig(revision=hashlib.sha256(data).hexdigest())
        self.responses = parse_object(data.decode())
        if not all(isinstance(raw, str) for raw in self.responses.values()):
            raise ValueError("fixture responses must be strings")

    def initialize(self) -> dict:
        return {"purpose": "synthetic formalization validation only"}

    def generate(self, chat: Chat, settings: Generation) -> Completion:
        return Completion(raw=self.responses[chat_digest(chat)], finish_reason="stop")
