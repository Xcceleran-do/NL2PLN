from __future__ import annotations

import dspy

from ..models import TranslateRequest, TranslationDraft, Usage
from .base import BackendError


class PeTTaTranslationSignature(dspy.Signature):
    """Translate natural language into a typed PeTTaChainer Horn-PLN AST.

    Preserve the meaning of the input; never add facts that are merely plausible.
    Reuse predicate and entity spellings from context whenever they have the same
    meaning. When a predicate schema or allowed_predicates is non-empty, use only
    that vocabulary and obey every declared arity and argument meaning.

    Prefer reusable relations with explicit property values over predicates that
    bake in one value. For example, represent "the article has a technological
    topic" as `(has_topic article technology)`, not
    `(is_technological_topic topic)`, and represent high engagement as
    `(has_engagement article high)`, not `(has_engagement article
    high_engagement)`. Attach topic, complexity, tone, and engagement properties
    to the article or entity being described. Create a separate topic entity only
    when the input explicitly talks about that topic as an independently queried
    entity. In a rule, use the same subject variable across related properties so
    its conclusion applies to the entity described by its premises.
    Mark invented request-local entities as `local`, named entities and ontology
    concepts as `symbol`, and logical variables as `variable`.

    Facts must be ground. Rules must bind every conclusion variable in at least
    one premise. Queries contain exactly one atom and use source_query_index to
    map to the input question.

    Every source_sentence_indexes entry is a zero-based position in the
    sentences input list. It is never the position of a sentence inside one list
    item. A caller may pass a whole passage as a single item, so when one item
    contains several sentences, every statement drawn from it repeats that one
    item's index. With a single input item the only valid index is 0.

    Use STV 1/1 for unqualified assertions; lower
    values only when the input explicitly expresses uncertainty. If the contract
    cannot represent a nuance faithfully, emit a warning rather than inventing
    an approximation.
    """

    sentences: list[str] = dspy.InputField(desc="Natural-language statements to translate")
    queries: list[str] = dspy.InputField(desc="Natural-language questions to translate")
    context_statements: list[str] = dspy.InputField(desc="Validated existing PLN statements for vocabulary alignment")
    allowed_predicates: list[str] = dspy.InputField(desc="Strict predicate allowlist; empty means infer conservatively")
    predicate_schema: list[dict] = dspy.InputField(desc="Strict predicate names, arities, and argument semantics")
    require_query_support: bool = dspy.InputField(desc="Whether translated sentences must structurally derive every query")
    namespace: str = dspy.InputField(desc="Namespace used by the deterministic compiler for local entities")
    validator_feedback: str = dspy.InputField(desc="Validation error from a previous attempt; empty on the first attempt")
    draft: TranslationDraft = dspy.OutputField(desc="Typed translation AST; never return executable code or prose here")


class DspyBackend:
    def __init__(self, *, model: str, temperature: float, max_tokens: int, retries: int = 1):
        self.name = model
        self._lm = dspy.LM(
            model,
            temperature=temperature,
            max_tokens=max_tokens,
            num_retries=retries,
            cache=True,
        )
        self._predict = dspy.Predict(PeTTaTranslationSignature)

    def ready(self) -> bool:
        return bool(self.name)

    def translate(self, request: TranslateRequest, *, feedback: str = "") -> tuple[TranslationDraft, Usage]:
        try:
            # A DSPy context is task-local, allowing bounded concurrent requests
            # without mutating process-global model configuration.
            with dspy.context(lm=self._lm, adapter=dspy.JSONAdapter(), track_usage=True):
                prediction = self._predict(
                    sentences=request.sentences,
                    queries=request.queries,
                    context_statements=request.context.statements,
                    allowed_predicates=request.context.predicates,
                    predicate_schema=[
                        spec.model_dump(mode="json") for spec in request.context.predicate_schema
                    ],
                    require_query_support=request.require_query_support,
                    namespace=request.namespace or "generated",
                    validator_feedback=feedback,
                )
            raw_draft = prediction.draft
            draft = raw_draft if isinstance(raw_draft, TranslationDraft) else TranslationDraft.model_validate(raw_draft)
            usage = self._prediction_usage(prediction)
            return draft, usage
        except Exception as exc:
            raise BackendError("translation model did not return a valid typed result") from exc

    def _prediction_usage(self, prediction) -> Usage:
        try:
            usage_by_model = prediction.get_lm_usage() or {}
            usage = next(iter(usage_by_model.values()), {})
            return Usage(
                input_tokens=usage.get("prompt_tokens") or usage.get("input_tokens") or 0,
                output_tokens=usage.get("completion_tokens") or usage.get("output_tokens") or 0,
            )
        except (AttributeError, TypeError):
            return Usage()
