"""Interpret only the provenance returned by native PLN. Never search for new proofs."""

from __future__ import annotations

from math import isclose
from typing import Literal

from ...sexpr import parse_one
from ..inference import Settings
from ..proofwriter import Label
from .formalization import Program
from .native import Search, Trace

Policy = Literal["bounded-owa-v1", "abstain-v1"]


class Decision(Settings):
    status: str
    label: Label | None
    rationale: str


def _support(node, sources: dict, issues: set[str]) -> set[bool]:
    """Signs of a returned proof relative to its native result, before the query flip."""
    if isinstance(node, str) and node in sources:
        expression, certain = sources[node]
        if not certain or expression[0] == "Implication":
            issues.add("non-unit or unexpected leaf")
            return set()
        # Native storage normalizes explicit Not facts to zero-strength positives.
        return {expression[0] != "Not"}
    if not isinstance(node, list) or not node:
        issues.add("unrecognized provenance")
        return set()
    op, *args = node
    if (isinstance(op, list) and op and op[0] == "inverted") or op == "inverted":
        issues.add("Bayesian inversion")
        return set()
    if op == "negated" and len(args) == 1:
        return {not sign for sign in _support(args[0], sources, issues)}
    if op == "merge/revision" and len(args) >= 2:
        signs = set().union(*(_support(child, sources, issues) for child in args))
        if len(signs) > 1:
            issues.add("conflict")
        return signs
    if op == "by" and len(args) == 2 and isinstance(args[0], str) and args[0] in sources:
        rule, certain = sources[args[0]]
        if not certain or rule[0] != "Implication":
            issues.add("non-unit or unexpected rule")
            return set()
        premise = args[1]
        children = [premise]
        if rule[1][0] == "And":
            if (
                not isinstance(premise, list) or len(premise) != len(rule[1])
                or premise[0] != "conjunction"
            ):
                issues.add("unrecognized conjunction")
                return set()
            children = premise[1:]
        supports = [_support(child, sources, issues) for child in children]
        if all(signs == {True} for signs in supports):
            return {True}
        # A native 'by' can also use the probabilistic negative branch of an STV rule.
        issues.add("antecedent lacks affirmative support")
        return set()
    issues.add("unrecognized provenance")
    return set()


def classify(program: Program, trace: Trace, search: Search, policy: Policy) -> Decision:
    if trace.error:
        status = "timeout" if trace.error.type == "Timeout" else "native_error"
        return Decision(status=status, label=None, rationale=trace.error.message)
    expected = [(side, search.steps) for side in ("query", "complement")]
    if not any(q.raw for q in trace.queries[:2]):
        expected += [(side, search.confirm_steps) for side in ("query", "complement")]
    if [(q.side, q.steps) for q in trace.queries] != expected or any(
        len(q.raw) != len(q.answers) for q in trace.queries
    ):
        return Decision(status="incomplete_search", label=None, rationale="missing query or answer")
    if not any(q.answers for q in trace.queries):
        bounded = policy == "bounded-owa-v1"
        return Decision(
            status="bounded_unknown" if bounded else "no_evidence",
            label="Unknown" if bounded else None,
            rationale="Both polarities empty at both budgets. Exhaustion is unobservable.",
        )

    sources = {}
    for statement in program.statements:
        _, key, expression, tv = parse_one(statement)
        sources[key] = (expression, float(tv[1]) == float(tv[2]) == 1)
    signs = set()
    issues = set()
    for result in trace.queries:
        for answer in result.answers:
            support = _support(answer.proof, sources, issues)
            if len(support) == 1:
                sign = next(iter(support))
                if answer.confidence <= 0 or not isclose(
                    answer.strength, float(sign), rel_tol=0, abs_tol=1e-9
                ):
                    issues.add("truth value inconsistent with categorical support")
                signs.add(sign if result.side == "query" else not sign)
    if len(signs) > 1 or "conflict" in issues:
        return Decision(status="conflict", label=None, rationale="opposing proof support")
    if issues or not signs:
        return Decision(status="non_deductive", label=None, rationale=", ".join(sorted(issues)))
    label = "True" if True in signs else "False"
    reason = "consistent unit-source proof with positive confidence"
    if len(trace.queries) == 4:
        reason += " recovered at the larger search budget"
    return Decision(status="deductive", label=label, rationale=reason)
