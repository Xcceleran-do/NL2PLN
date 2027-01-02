from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SYMBOL_PATTERN = r"^[A-Za-z_][A-Za-z0-9_-]{0,127}$"
VARIABLE_PATTERN = r"^\$[A-Za-z_][A-Za-z0-9_-]{0,127}$"
NAMESPACE_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SymbolTerm(ApiModel):
    kind: Literal["symbol"]
    value: str = Field(pattern=SYMBOL_PATTERN)


class LocalTerm(ApiModel):
    """A request-local entity that the compiler must namespace."""

    kind: Literal["local"]
    value: str = Field(pattern=SYMBOL_PATTERN)


class VariableTerm(ApiModel):
    kind: Literal["variable"]
    value: str = Field(pattern=VARIABLE_PATTERN)


class StringTerm(ApiModel):
    kind: Literal["string"]
    value: str = Field(min_length=1, max_length=2_000)


class NumberTerm(ApiModel):
    kind: Literal["number"]
    value: float


Term = Annotated[
    Union[SymbolTerm, LocalTerm, VariableTerm, StringTerm, NumberTerm],
    Field(discriminator="kind"),
]


class Atom(ApiModel):
    predicate: str = Field(pattern=SYMBOL_PATTERN)
    arguments: list[Term] = Field(default_factory=list, max_length=16)


class TruthValue(ApiModel):
    strength: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)


SENTENCE_INDEX_DESCRIPTION = (
    "Zero-based positions in the sentences input list that this statement came "
    "from. Never the position of a sentence within one list item: when a single "
    "item holds several sentences, every statement from it repeats that item's "
    "index."
)


class FactDraft(ApiModel):
    kind: Literal["fact"]
    atom: Atom
    truth: TruthValue = Field(default_factory=lambda: TruthValue(strength=1.0, confidence=1.0))
    source_sentence_indexes: list[int] = Field(
        default_factory=list, max_length=100, description=SENTENCE_INDEX_DESCRIPTION
    )


class RuleDraft(ApiModel):
    kind: Literal["rule"]
    premises: list[Atom] = Field(min_length=1, max_length=32)
    conclusions: list[Atom] = Field(min_length=1, max_length=32)
    truth: TruthValue = Field(default_factory=lambda: TruthValue(strength=1.0, confidence=1.0))
    source_sentence_indexes: list[int] = Field(
        default_factory=list, max_length=100, description=SENTENCE_INDEX_DESCRIPTION
    )


StatementDraft = Annotated[Union[FactDraft, RuleDraft], Field(discriminator="kind")]


class QueryDraft(ApiModel):
    atom: Atom
    source_query_index: int = Field(ge=0)


class TranslationDraft(ApiModel):
    statements: list[StatementDraft] = Field(default_factory=list, max_length=1_000)
    queries: list[QueryDraft] = Field(default_factory=list, max_length=100)
    warnings: list[str] = Field(default_factory=list, max_length=100)


# Opt-in native literals. The HTTP/DSPy Horn contract keeps its original schema.
class SignedAtom(Atom):
    negated: bool = Field(default=False, strict=True, description="Explicit logical negation")


class SignedFact(FactDraft):
    atom: SignedAtom


class SignedRule(RuleDraft):
    premises: list[SignedAtom] = Field(min_length=1, max_length=32)
    conclusions: list[SignedAtom] = Field(min_length=1, max_length=32)


class SignedQuery(QueryDraft):
    atom: SignedAtom


class SignedTranslationDraft(TranslationDraft):
    statements: list[Annotated[SignedFact | SignedRule, Field(discriminator="kind")]] = Field(
        default_factory=list, max_length=1_000
    )
    queries: list[SignedQuery] = Field(default_factory=list, max_length=100)


class PredicateSpec(ApiModel):
    name: str = Field(pattern=SYMBOL_PATTERN)
    arity: int = Field(ge=0, le=16)
    description: str = Field(min_length=1, max_length=500)


class TranslationContext(ApiModel):
    statements: list[str] = Field(default_factory=list, max_length=500)
    predicates: list[str] = Field(default_factory=list, max_length=500)
    predicate_schema: list[PredicateSpec] = Field(default_factory=list, max_length=500)

    @field_validator("predicates")
    @classmethod
    def validate_predicates(cls, values: list[str]) -> list[str]:
        import re

        for value in values:
            if not re.fullmatch(SYMBOL_PATTERN, value):
                raise ValueError(f"invalid predicate name: {value!r}")
        return values

    @model_validator(mode="after")
    def validate_predicate_schema(self):
        names = [spec.name for spec in self.predicate_schema]
        if len(names) != len(set(names)):
            raise ValueError("predicate_schema cannot contain duplicate names")
        return self


class TranslateRequest(ApiModel):
    namespace: str | None = Field(default=None, pattern=NAMESPACE_PATTERN)
    sentences: list[str] = Field(default_factory=list, max_length=100)
    queries: list[str] = Field(default_factory=list, max_length=20)
    context: TranslationContext = Field(default_factory=TranslationContext)
    require_query_support: bool = False

    @field_validator("sentences", "queries")
    @classmethod
    def validate_text_items(cls, values: list[str]) -> list[str]:
        cleaned = []
        for value in values:
            value = value.strip()
            if not value:
                raise ValueError("text items cannot be blank")
            if len(value) > 10_000:
                raise ValueError("a text item cannot exceed 10,000 characters")
            cleaned.append(value)
        return cleaned

    @model_validator(mode="after")
    def require_input(self):
        if not self.sentences and not self.queries:
            raise ValueError("at least one sentence or query is required")
        return self


class CompiledStatement(ApiModel):
    kind: Literal["fact", "rule"]
    source: str
    proof_id: str
    idempotency_key: str
    source_sentence_indexes: list[int]


class CompiledQuery(ApiModel):
    source: str
    source_query_index: int


class Usage(ApiModel):
    input_tokens: int | None = None
    output_tokens: int | None = None


class TranslateResponse(ApiModel):
    contract_version: str
    namespace: str
    model: str
    statements: list[CompiledStatement]
    queries: list[CompiledQuery]
    warnings: list[str]
    usage: Usage = Field(default_factory=Usage)
    cached: bool = False
    attempts: int = Field(default=1, ge=1)


class ValidateRequest(ApiModel):
    kind: Literal["statement", "query"]
    source: str = Field(min_length=1, max_length=100_000)


class ValidateResponse(ApiModel):
    valid: bool
    kind: str
    canonical_source: str
