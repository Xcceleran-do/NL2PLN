from __future__ import annotations

import hashlib
import json
import math
import re

from .contract import ContractError, validate_query, validate_statement
from .models import (
    Atom,
    CompiledQuery,
    CompiledStatement,
    FactDraft,
    LocalTerm,
    NumberTerm,
    QueryDraft,
    RuleDraft,
    SignedAtom,
    SignedTranslationDraft,
    StringTerm,
    SymbolTerm,
    TranslationDraft,
    VariableTerm,
)


CONTRACT_VERSION = "pettachainer.horn.v1"


def compile_translation(draft: TranslationDraft, namespace: str) -> tuple[list[CompiledStatement], list[CompiledQuery]]:
    statements: list[CompiledStatement] = []
    seen_sources: set[str] = set()
    for item in draft.statements:
        body = _compile_fact(item, namespace) if isinstance(item, FactDraft) else _compile_rule(item, namespace)
        proof_id = _proof_id(namespace, body)
        source = f"(: {proof_id} {body} {_compile_tv(item.truth.strength, item.truth.confidence)})"
        validate_statement(source, signed=isinstance(draft, SignedTranslationDraft))
        if source in seen_sources:
            continue
        seen_sources.add(source)
        statements.append(
            CompiledStatement(
                kind=item.kind,
                source=source,
                proof_id=proof_id,
                idempotency_key=hashlib.sha256(source.encode("utf-8")).hexdigest(),
                source_sentence_indexes=item.source_sentence_indexes,
            )
        )

    queries = []
    seen_query_indexes: set[int] = set()
    for item in draft.queries:
        if item.source_query_index in seen_query_indexes:
            raise ContractError(f"multiple translations for query index {item.source_query_index}")
        seen_query_indexes.add(item.source_query_index)
        source = compile_query(item.atom, namespace)
        queries.append(CompiledQuery(source=source, source_query_index=item.source_query_index))
    return statements, sorted(queries, key=lambda item: item.source_query_index)


def compile_query(atom: Atom, namespace: str) -> str:
    source = f"(: $proof {_compile_atom(atom, namespace)} $tv)"
    return validate_query(source, signed=isinstance(atom, SignedAtom))


def derive_namespace(payload: str) -> str:
    return f"n_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]}"


def _compile_fact(item: FactDraft, namespace: str) -> str:
    atom = _compile_atom(item.atom, namespace)
    if _atom_variables(item.atom):
        raise ContractError("facts must be ground and cannot contain variables")
    return atom


def _compile_rule(item: RuleDraft, namespace: str) -> str:
    premise_variables = set().union(*(_atom_variables(atom) for atom in item.premises))
    conclusion_variables = set().union(*(_atom_variables(atom) for atom in item.conclusions))
    unbound = conclusion_variables - premise_variables
    if unbound:
        raise ContractError(f"conclusion variables are not bound by premises: {sorted(unbound)}")
    return (
        f"(Implication {_compile_rule_side(item.premises, namespace)} "
        f"{_compile_rule_side(item.conclusions, namespace)})"
    )


def _compile_rule_side(atoms, namespace: str) -> str:
    """One side of an Implication.

    PeTTaChainer takes the antecedent and consequent directly, so a single
    conjunct is emitted bare and a conjunction is wrapped in an explicit And.
    """
    if not atoms:
        raise ContractError("an implication side cannot be empty")
    compiled = [_compile_atom(atom, namespace) for atom in atoms]
    if len(compiled) == 1:
        return compiled[0]
    return f"(And {' '.join(compiled)})"


def _compile_atom(atom: Atom, namespace: str) -> str:
    arguments = " ".join(_compile_term(term, namespace) for term in atom.arguments)
    body = f"({atom.predicate}{(' ' + arguments) if arguments else ''})"
    return f"(Not {body})" if isinstance(atom, SignedAtom) and atom.negated else body


def _compile_term(term, namespace: str) -> str:
    if isinstance(term, SymbolTerm) or isinstance(term, VariableTerm):
        return term.value
    if isinstance(term, LocalTerm):
        return f"{namespace}_{term.value}"
    if isinstance(term, StringTerm):
        return json.dumps(term.value, ensure_ascii=False)
    if isinstance(term, NumberTerm):
        if not math.isfinite(term.value):
            raise ContractError("numeric terms must be finite")
        return format(term.value, ".15g")
    raise ContractError(f"unsupported term type: {type(term).__name__}")


def _compile_tv(strength: float, confidence: float) -> str:
    return f"(STV {format(strength, '.15g')} {format(confidence, '.15g')})"


def _atom_variables(atom: Atom) -> set[str]:
    return {
        term.value
        for term in atom.arguments
        if isinstance(term, VariableTerm)
    }


def _proof_id(namespace: str, body: str) -> str:
    safe_namespace = re.sub(r"[^A-Za-z0-9_-]", "_", namespace)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    return f"{safe_namespace}_{digest}"
