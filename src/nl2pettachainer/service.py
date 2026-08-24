from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import threading
import time

from .backends.base import BackendError, TranslationBackend
from .compiler import CONTRACT_VERSION, compile_translation, derive_namespace
from .contract import ContractError, validate_statement
from .models import RuleDraft, TranslateRequest, TranslateResponse, Usage
from .reachability import unsupported_query_indexes


class InputLimitError(ValueError):
    pass


class TranslationService:
    def __init__(
        self,
        backend: TranslationBackend,
        *,
        max_total_input_chars: int,
        repair_attempts: int,
        cache_entries: int,
        cache_ttl_seconds: int,
    ):
        self.backend = backend
        self.max_total_input_chars = max_total_input_chars
        self.repair_attempts = repair_attempts
        self.cache_entries = cache_entries
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._cache_lock = threading.Lock()

    def ready(self) -> bool:
        return self.backend.ready()

    def translate(self, request: TranslateRequest) -> TranslateResponse:
        if not request.sentences and not request.queries:
            raise ValueError("at least one sentence or query is required")
        total_chars = sum(map(len, request.sentences + request.queries + request.context.statements))
        if total_chars > self.max_total_input_chars:
            raise InputLimitError(f"total input exceeds {self.max_total_input_chars} characters")
        for source in request.context.statements:
            validate_statement(source)

        canonical_request = request.model_dump(mode="json", exclude_none=True)
        namespace_seed = json.dumps(canonical_request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        namespace = request.namespace or derive_namespace(namespace_seed)
        request = request.model_copy(update={"namespace": namespace})
        cache_key = self._cache_key(request)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return TranslateResponse.model_validate({**cached, "cached": True})

        feedback = ""
        last_error: Exception | None = None
        for attempt in range(1, self.repair_attempts + 2):
            draft, usage = self.backend.translate(request, feedback=feedback)
            try:
                self._normalize_single_item_provenance(request, draft)
                self._validate_draft_mapping(request, draft)
                statements, queries = compile_translation(draft, namespace)
                if request.sentences and not statements:
                    raise ContractError("translation produced no statements")
                if request.require_query_support:
                    unsupported = unsupported_query_indexes(draft)
                    if unsupported:
                        raise ContractError(
                            "translated premises do not structurally support query indexes "
                            f"{unsupported}; keep rule conclusions and facts on the entity "
                            "asked about, and do not invent a disconnected intermediate entity"
                        )
                response = TranslateResponse(
                    contract_version=CONTRACT_VERSION,
                    namespace=namespace,
                    model=self.backend.name,
                    statements=statements,
                    queries=queries,
                    warnings=draft.warnings,
                    usage=usage,
                    cached=False,
                    attempts=attempt,
                )
                self._cache_put(cache_key, response.model_dump(mode="json"))
                return response
            except (ContractError, ValueError) as exc:
                last_error = exc
                feedback = f"The deterministic PeTTaChainer validator rejected the draft: {exc}"
        raise ContractError(f"translation remained invalid after repair: {last_error}")

    @staticmethod
    def _normalize_single_item_provenance(request: TranslateRequest, draft) -> None:
        """Repair sentence provenance when the input holds exactly one item.

        Callers routinely pass a whole passage as a single item -- PeTTaChainer's
        add-knowledge endpoint always does. Models then tend to number the
        sentences they found inside that passage, producing indexes 1, 2, ... that
        no input position corresponds to, and the whole translation is rejected
        even though every statement is correct.

        With one input item there is nothing to disambiguate: 0 is the only
        position any statement can come from, so rewriting the provenance is
        restoring the one truthful answer rather than guessing at intent. Requests
        carrying several items keep strict validation, because there a wrong index
        genuinely does attribute a statement to the wrong sentence.
        """
        if len(request.sentences) != 1:
            return
        for statement in draft.statements:
            if statement.source_sentence_indexes != [0]:
                statement.source_sentence_indexes = [0]

    @staticmethod
    def _validate_draft_mapping(request: TranslateRequest, draft) -> None:
        expected_query_indexes = set(range(len(request.queries)))
        actual_query_indexes = {item.source_query_index for item in draft.queries}
        if actual_query_indexes != expected_query_indexes or len(draft.queries) != len(request.queries):
            raise ContractError(
                "query translations must map exactly once to every input query index"
            )

        for statement in draft.statements:
            invalid_indexes = [
                index
                for index in statement.source_sentence_indexes
                if index < 0 or index >= len(request.sentences)
            ]
            if invalid_indexes:
                # The message doubles as the repair prompt, so it has to say what
                # the valid range is and why. The common failure is a caller
                # passing a whole passage as one item: the model then numbers the
                # sentences it found inside that item instead of the item itself,
                # and a bare "out of range" gives it nothing to correct toward.
                count = len(request.sentences)
                raise ContractError(
                    f"statement provenance indexes are out of range: {invalid_indexes}; "
                    f"the sentences input holds {count} "
                    f"item{'' if count == 1 else 's'}, so every index must be "
                    f"between 0 and {count - 1}. Index the input list itself, not "
                    "the sentences inside one item: statements drawn from a "
                    "multi-sentence item all repeat that item's index."
                )

        schema = {spec.name: spec for spec in request.context.predicate_schema}
        if schema or request.context.predicates:
            allowed = set(schema) if schema else set(request.context.predicates)
            used = set()
            for statement in draft.statements:
                atoms = [statement.atom] if not isinstance(statement, RuleDraft) else [
                    *statement.premises,
                    *statement.conclusions,
                ]
                used.update(atom.predicate for atom in atoms)
            used.update(item.atom.predicate for item in draft.queries)
            disallowed = sorted(used - allowed)
            if disallowed:
                raise ContractError(f"translation used predicates outside the allowlist: {disallowed}")

        if schema:
            atoms = []
            for statement in draft.statements:
                atoms.extend([statement.atom] if not isinstance(statement, RuleDraft) else [
                    *statement.premises,
                    *statement.conclusions,
                ])
            atoms.extend(item.atom for item in draft.queries)
            wrong_arities = sorted({
                f"{atom.predicate}/{len(atom.arguments)} (expected {schema[atom.predicate].arity})"
                for atom in atoms
                if atom.predicate in schema and len(atom.arguments) != schema[atom.predicate].arity
            })
            if wrong_arities:
                raise ContractError(f"translation used incorrect predicate arities: {wrong_arities}")

    def _cache_key(self, request: TranslateRequest) -> str:
        payload = {
            "contract": CONTRACT_VERSION,
            "model": self.backend.name,
            "request": request.model_dump(mode="json", exclude_none=True),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> dict | None:
        if self.cache_entries == 0 or self.cache_ttl_seconds == 0:
            return None
        with self._cache_lock:
            item = self._cache.get(key)
            if item is None:
                return None
            created_at, value = item
            if time.monotonic() - created_at >= self.cache_ttl_seconds:
                self._cache.pop(key, None)
                return None
            self._cache.move_to_end(key)
            return dict(value)

    def _cache_put(self, key: str, value: dict) -> None:
        if self.cache_entries == 0 or self.cache_ttl_seconds == 0:
            return
        with self._cache_lock:
            self._cache[key] = (time.monotonic(), dict(value))
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_entries:
                self._cache.popitem(last=False)
