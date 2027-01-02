"""Synthetic reference slots for the post-scoring M7 audit."""

import runpy
from pathlib import Path

import pytest


# The standalone research script is outside the installed package.
script = runpy.run_path(str(Path(__file__).parents[1] / "research/proofwriter/final/summarize.py"))
Audit = script["Audit"]
audit_counts = script["audit_counts"]
audit_draft = script["audit_draft"]


def reference_fact(property_name):
    return {"representation": f'("Ada" "is" "{property_name}" "+")'}


def literal(predicate, name="ada", kind="symbol"):
    return {"predicate": predicate, "arguments": [{"kind": kind, "value": name}], "negated": False}


THEORY = {"triples": {"t1": reference_fact("bright"), "t2": reference_fact("calm")}, "rules": {}}
QUESTION = reference_fact("calm")


def draft(first="bright", second="calm", query="calm"):
    return {
        "statements": [{"kind": "fact", "atom": literal(p)} for p in (first, second)],
        "queries": [{"atom": literal(query)}],
    }


@pytest.mark.parametrize("generated, expected", [
    (draft(second="is_calm", query="is_calm"), Audit((), False)),
    (draft(first="tall"), Audit(("F1",), False)),
    (draft(query="is_calm"), Audit((), True)),
    # F1 differs before either spelling of the later predicate is seen.
    (draft(first="tall", query="is_calm"), Audit(("F1",), True)),
    (draft(first="calm", second="is_calm", query="quick"), Audit(("F1", "Q"), True)),
])
def test_independent_slot_and_naming_checks(generated, expected):
    assert audit_draft(THEORY, QUESTION, generated) == expected


def test_rule_aliases_are_collected_even_after_a_fact_disagrees():
    rule = {"representation": '("someone" "is" "calm" "+") -> ("someone" "is" "bright" "+")'}
    generated = draft(first="tall")
    generated["statements"].append({
        "kind": "rule", "premises": [literal("is_calm", "x", "variable")],
        "conclusions": [literal("tall", "x", "variable")],
    })
    result = audit_draft({**THEORY, "rules": {"r1": rule}}, QUESTION, generated)
    assert result == Audit(("F1", "R1"), True)


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_early_difference_cannot_hide_slot_count_errors(change):
    generated = draft(first="tall")
    if change == "missing":
        generated["statements"].pop()
    else:
        generated["statements"].append({"kind": "fact", "atom": literal("cold")})
    with pytest.raises(ValueError):
        audit_draft(THEORY, QUESTION, generated)


def test_row_totals_count_overlap_once_and_exclude_invalid_drafts():
    assert audit_counts([
        None, Audit((), False), Audit(("F2", "R1"), False), Audit((), True), Audit(("Q",), True),
    ]) == {
        "valid": 4, "invalid": 1, "clean": 1,
        "rows_with_slot_differences": 2, "rows_with_inconsistent_naming": 2, "rows_with_both": 1,
        "differing_slots": {"facts": 1, "rules": 1, "queries": 1},
    }
