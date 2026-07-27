from __future__ import annotations

from .models import Atom, FactDraft, RuleDraft, TranslationDraft, VariableTerm


TermKey = tuple[str, str | float]
GroundAtom = tuple[str, tuple[TermKey, ...]]
MAX_DERIVED_ATOMS = 10_000
MAX_MATCH_ATTEMPTS = 250_000


def unsupported_query_indexes(draft: TranslationDraft) -> list[int]:
    """Return queries not structurally derivable from the generated Horn program.

    This deliberately ignores truth values. It checks that facts can bind every
    rule premise and eventually produce an atom matching each query.
    """

    known: set[GroundAtom] = {
        _ground_atom(statement.atom)
        for statement in draft.statements
        if isinstance(statement, FactDraft) and not _has_variables(statement.atom)
    }
    rules = [statement for statement in draft.statements if isinstance(statement, RuleDraft)]
    match_attempts = [0]

    changed = True
    while changed:
        changed = False
        for rule in rules:
            for bindings in _satisfying_bindings(rule.premises, known, match_attempts):
                for conclusion in rule.conclusions:
                    grounded = _instantiate(conclusion, bindings)
                    if grounded is not None and grounded not in known:
                        known.add(grounded)
                        if len(known) > MAX_DERIVED_ATOMS:
                            raise ValueError(
                                "query-support validation exceeded its derived-atom limit"
                            )
                        changed = True

    return [
        query.source_query_index
        for query in draft.queries
        if not any(_query_matches(query.atom, atom) for atom in known)
    ]


def _satisfying_bindings(
    premises: list[Atom], known: set[GroundAtom], match_attempts: list[int]
) -> list[dict[str, TermKey]]:
    bindings: list[dict[str, TermKey]] = [{}]
    for premise in premises:
        candidates = [
            atom
            for atom in known
            if atom[0] == premise.predicate and len(atom[1]) == len(premise.arguments)
        ]
        next_bindings: list[dict[str, TermKey]] = []
        for current in bindings:
            for candidate in candidates:
                match_attempts[0] += 1
                if match_attempts[0] > MAX_MATCH_ATTEMPTS:
                    raise ValueError(
                        "query-support validation exceeded its matching-work limit"
                    )
                matched = _match(premise, candidate, current)
                if matched is not None:
                    next_bindings.append(matched)
        bindings = next_bindings
        if not bindings:
            break
    return bindings


def _match(
    pattern: Atom, candidate: GroundAtom, bindings: dict[str, TermKey]
) -> dict[str, TermKey] | None:
    result = dict(bindings)
    for term, value in zip(pattern.arguments, candidate[1], strict=True):
        if isinstance(term, VariableTerm):
            existing = result.get(term.value)
            if existing is not None and existing != value:
                return None
            result[term.value] = value
        elif _term_key(term) != value:
            return None
    return result


def _instantiate(atom: Atom, bindings: dict[str, TermKey]) -> GroundAtom | None:
    values: list[TermKey] = []
    for term in atom.arguments:
        if isinstance(term, VariableTerm):
            value = bindings.get(term.value)
            if value is None:
                return None
            values.append(value)
        else:
            values.append(_term_key(term))
    return atom.predicate, tuple(values)


def _query_matches(query: Atom, candidate: GroundAtom) -> bool:
    return (
        query.predicate == candidate[0]
        and len(query.arguments) == len(candidate[1])
        and _match(query, candidate, {}) is not None
    )


def _ground_atom(atom: Atom) -> GroundAtom:
    return atom.predicate, tuple(_term_key(term) for term in atom.arguments)


def _term_key(term) -> TermKey:
    return term.kind, term.value


def _has_variables(atom: Atom) -> bool:
    return any(isinstance(term, VariableTerm) for term in atom.arguments)
