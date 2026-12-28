from __future__ import annotations

import math
import re

from .sexpr import QuotedString, SExpressionError, parse_one


class ContractError(ValueError):
    pass


SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,127}$")
VARIABLE_RE = re.compile(r"^\$[A-Za-z_][A-Za-z0-9_-]{0,127}$")
PROOF_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,127}$")
BLOCKED_HEADS = {
    "!",
    "CPU",
    "Predicate",
    "add-atom",
    "assertzPredicate",
    "bind!",
    "call",
    "case",
    "catch",
    "collapse",
    "eval",
    "get-atoms",
    "import!",
    "let",
    "let*",
    "load-ascii",
    "load-file",
    "match",
    "pragma!",
    "progn",
    "py-eval",
    "remove-all-atoms",
    "remove-atom",
    "superpose",
    "transfer!",
}


def validate_statement(source: str, *, signed: bool = False) -> str:
    term = _parse(source)
    if len(term) != 4 or term[0] != ":":
        raise ContractError("statement must have the form (: proof-id type (STV strength confidence))")
    proof = term[1]
    if not isinstance(proof, str) or not PROOF_RE.fullmatch(proof):
        raise ContractError("statement proof id is invalid")
    expression = term[2]
    if not isinstance(expression, list) or not expression:
        raise ContractError("statement type must be a non-empty expression")
    if expression[0] == "Implication":
        _validate_rule(expression, signed=signed)
    else:
        _validate_literal(expression, allow_variables=False, signed=signed)
    _validate_stv(term[3])
    return source.strip()


def validate_query(source: str, *, signed: bool = False) -> str:
    term = _parse(source)
    if len(term) != 4 or term[0] != ":":
        raise ContractError("query must have the form (: $proof atom $tv)")
    if not isinstance(term[1], str) or not VARIABLE_RE.fullmatch(term[1]):
        raise ContractError("query proof must be a variable")
    _validate_literal(term[2], allow_variables=True, signed=signed)
    if not isinstance(term[3], str) or not VARIABLE_RE.fullmatch(term[3]):
        raise ContractError("query truth value must be a variable")
    return source.strip()


def _parse(source: str):
    source = source.strip()
    if not source or len(source) > 100_000:
        raise ContractError("source length must be between 1 and 100,000 characters")
    if "\x00" in source:
        raise ContractError("NUL bytes are not allowed")
    try:
        return parse_one(source)
    except SExpressionError as exc:
        raise ContractError(str(exc)) from exc


def _rule_side(side, label: str) -> list:
    """The conjuncts of one implication side.

    PeTTaChainer's ``Implication`` takes its antecedent and consequent directly:
    a single conjunct is a bare atom and a conjunction is an explicit ``And``.
    The retired ``(Premises ...)``/``(Conclusions ...)`` wrappers are named in
    the rejection because a rule written that way still parses -- as a
    one-conjunct side whose only conjunct is the wrapper -- so it would be
    stored happily by the reasoner and then never fire.
    """
    if not isinstance(side, list) or not side:
        raise ContractError(f"{label} must be a non-empty expression")
    head = side[0]
    if head in {"Premises", "Conclusions"}:
        raise ContractError(
            "Implication takes its antecedent and consequent directly; "
            "use And for a conjunction instead of Premises/Conclusions"
        )
    if head == "And":
        if len(side) < 2:
            raise ContractError(f"{label} cannot be an empty And")
        return list(side[1:])
    return [side]


def _validate_rule(expression: list, *, signed: bool) -> None:
    if len(expression) != 3:
        raise ContractError("Implication requires exactly an antecedent and a consequent")
    premises = _rule_side(expression[1], "implication antecedent")
    conclusions = _rule_side(expression[2], "implication consequent")
    for atom in premises + conclusions:
        _validate_literal(atom, allow_variables=True, signed=signed)
    premise_variables = _variables(premises)
    conclusion_variables = _variables(conclusions)
    unbound = conclusion_variables - premise_variables
    if unbound:
        raise ContractError(f"conclusion variables are not bound by premises: {sorted(unbound)}")


def _validate_literal(atom, *, allow_variables: bool, signed: bool) -> None:
    if signed and isinstance(atom, list) and atom and atom[0] == "Not":
        if len(atom) != 2 or not isinstance(atom[1], list):
            raise ContractError("Not requires exactly one atomic expression")
        atom = atom[1]
    if not isinstance(atom, list) or not atom:
        raise ContractError("atom must be a non-empty expression")
    head = atom[0]
    if not isinstance(head, str) or not SYMBOL_RE.fullmatch(head):
        raise ContractError("predicate name is invalid")
    if signed and head in {"Not", "And", "Or", "Implication", "Premises", "Conclusions"}:
        raise ContractError(f"reserved logical operator {head!r} cannot be an atom")
    if head in BLOCKED_HEADS or head.endswith("!"):
        raise ContractError(f"predicate {head!r} is blocked")
    if len(atom) > 17:
        raise ContractError("an atom cannot have more than 16 arguments")
    for argument in atom[1:]:
        if isinstance(argument, list):
            raise ContractError("nested expressions are outside contract pettachainer.horn.v1")
        if isinstance(argument, QuotedString):
            continue
        if not isinstance(argument, str):
            raise ContractError("atom argument is invalid")
        if argument.startswith("$"):
            if not allow_variables or not VARIABLE_RE.fullmatch(argument):
                raise ContractError("variable is invalid or not allowed here")
        elif not SYMBOL_RE.fullmatch(argument) and not _is_number(argument):
            raise ContractError(f"symbol argument is invalid: {argument!r}")


def _validate_stv(term) -> None:
    if not isinstance(term, list) or len(term) != 3 or term[0] != "STV":
        raise ContractError("truth value must be (STV strength confidence)")
    for label, value in zip(("strength", "confidence"), term[1:]):
        if not isinstance(value, str) or not _is_number(value):
            raise ContractError(f"STV {label} must be numeric")
        numeric = float(value)
        if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            raise ContractError(f"STV {label} must be between 0 and 1")


def _variables(value) -> set[str]:
    if isinstance(value, str):
        return {value} if value.startswith("$") else set()
    if isinstance(value, list):
        result: set[str] = set()
        for item in value:
            result.update(_variables(item))
        return result
    return set()


def _is_number(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
