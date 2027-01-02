"""Synthetic translations only. The same compiler and native engine serve both formats."""

import json

import pytest

from nl2pettachainer.benchmarks.augmented import compact
from nl2pettachainer.benchmarks.augmented.formalization import (
    PROMPT_VERSION, compile_program, parse_draft, prompt_digest, render, request_for,
)
from nl2pettachainer.benchmarks.augmented.native import Search, reason
from nl2pettachainer.benchmarks.augmented.policy import classify
from nl2pettachainer.benchmarks.augmented.runner import translate
from nl2pettachainer.benchmarks.inference import Completion, Inference
from nl2pettachainer.benchmarks.proofwriter import ModelInput
from nl2pettachainer.models import SignedTranslationDraft

INPUT = ModelInput(
    "hidden context", ("Ada sees Bo.", "Bo is not cold."),
    ("If someone sees Bo and Bo is not cold then they are not lonely.",),
    "Ada is not lonely.",
)
SLOTS = {
    "Q": "!lonely(ada)", "R1": "sees($x, bo) & !cold(bo) -> !lonely($x)",
    "F2": "!cold(bo)", "F1": "sees(ada,bo)",
}


def parse(raw, finish="eos"):
    result = Completion(raw=raw, finish_reason=finish)
    return parse_draft(request_for(INPUT), result, compact_facts=len(INPUT.facts))


def test_slots_round_trip_through_production_contract():
    chat = render(INPUT, compact.VERSION)
    assert json.loads(chat.user) == dict(
        F1=INPUT.facts[0], F2=INPUT.facts[1], R1=INPUT.rules[0], Q=INPUT.question,
    )
    assert "hidden" not in str(chat)
    assert prompt_digest(compact.VERSION) != prompt_digest(PROMPT_VERSION)
    draft = parse(json.dumps(SLOTS))
    assert isinstance(draft, SignedTranslationDraft)
    assert [s.source_sentence_indexes for s in draft.statements] == [[0], [1], [2]]
    assert draft.queries[0].source_query_index == 0
    program = compile_program(draft)
    assert "(sees ada bo) (STV 1 1)" in program.statements[0]
    assert "(Not (cold bo))" in program.statements[1]
    assert "(Implication (And (sees $x bo) (Not (cold bo))) (Not (lonely $x)))" in program.statements[2]
    assert program.query == "(: $proof (Not (lonely ada)) $tv)"
    assert program.complement == "(: $proof (lonely ada) $tv)"
    # Existing full signed JSON accepts the same draft with identical proof IDs and STVs.
    original = Completion(raw=json.dumps({"draft": draft.model_dump()}), finish_reason="eos")
    assert compile_program(parse_draft(request_for(INPUT), original)) == program


@pytest.mark.parametrize("bad", [
    {"R1": {"atom": "blue(ada)"}}, {"atom": "extra"}, {"F1": "sees(local(ada),bo)"},
    {"R1": "lonely(ada)"}, {"R1": "cold($x) -> red($x) -> blue($x)"},
    {"R1": "cold($x) & -> red($x)"}, {"F2": "red(ada) -> cold(bo)"},
    {"F1": "sees(ada)"}, {"F1": "sees(a,b,c)"}, {"Q": "!lonely($x)"},
    {"Q": "Unknown"}, {"Q": "lonely(ada) extra"}, {"R1": 12}, {"F1": "sees(ada,)"},
])
def test_reject_invalid_compact_structure(bad):
    with pytest.raises(ValueError):
        parse(json.dumps(SLOTS | bad))


@pytest.mark.parametrize("raw,finish", [
    ('{"F1":"a(b)","F1":"p(q)"}', "eos"),
    (json.dumps(SLOTS).replace('", "R1"', '" "R1"'), "eos"),
    (json.dumps(SLOTS), "length"),
    ("<think>thinking</think>" + json.dumps(SLOTS), "eos"),
    (json.dumps({k: v for k, v in SLOTS.items() if k != "R1"}), "eos"),
])
def test_reject_incomplete_or_contaminated_completions(raw, finish):
    with pytest.raises(ValueError):
        parse(raw, finish)


@pytest.mark.parametrize("bad", [
    {"F1": "sees($x,bo)"}, {"R1": "sees($x,bo) -> !lonely($y)"}, {"F1": "eval(ada)"},
])
def test_production_compiler_still_rejects_unsafe_translations(bad):
    completion = Completion(raw=json.dumps(SLOTS | bad), finish_reason="eos")
    result = translate(request_for(INPUT), Inference(seconds=1, completion=completion), compact_facts=2)
    assert result.draft and result.error and result.program is None


def test_original_schema_still_rejects_observed_failure_modes():
    draft = parse(json.dumps(SLOTS)).model_dump()
    rule = draft["statements"][-1]
    rule["atom"] = rule["premises"][0]
    with pytest.raises(ValueError, match="Extra inputs"):
        parse_draft(request_for(INPUT), Completion(raw=json.dumps({"draft": draft}), finish_reason="eos"))
    del rule["atom"]
    draft["statements"][0]["atom"]["arguments"][0]["kind"] = "local"
    with pytest.raises(ValueError, match="symbol/variable"):
        parse_draft(request_for(INPUT), Completion(raw=json.dumps({"draft": draft}), finish_reason="eos"))


def test_signed_conjunction_through_native_pln():
    for package in ("janus_swi", "petta", "pettachainer"):
        pytest.importorskip(package, reason="install the native PLN runtime")
    program = compile_program(parse(json.dumps(SLOTS)))
    search = Search()
    trace = reason(program, search)
    assert not trace.error and [query.side for query in trace.queries] == ["query", "complement"]
    decision = classify(program, trace, search, "bounded-owa-v1")
    assert (decision.status, decision.label) == ("deductive", "True")


NAMES = ModelInput(
    "", ("Ivy does not follow North Star.", "North Star is bright."),
    ("If someone sees Ivy and North Star is bright then they visit North Star.",),
    "Ivy does not follow North Star.",
)
NAMED = {
    "F1": "!follows(ivy,north star)", "F2": "bright(north star)",
    "R1": "sees($x,ivy) & bright(north star) -> visits($x,north star)",
    "Q": "!follows(ivy,north star)",
}


def named_draft(version=compact.VERSION_V2, **changes):
    completion = Completion(raw=json.dumps(NAMED | changes), finish_reason="eos")
    return parse_draft(request_for(NAMES), completion, compact_facts=2, compact_version=version)


def test_v2_entity_identity_and_rule_scope():
    assert prompt_digest(compact.VERSION) != prompt_digest(compact.VERSION_V2)
    chat = render(NAMES, compact.VERSION_V2)
    assert json.loads(chat.user)["Q"] == NAMES.question
    assert "subject,object" in chat.system and "helps(jo,red_fox)" in chat.system
    draft = named_draft()
    program = compile_program(draft)
    assert "(Not (follows ivy north_star))" in program.statements[0]
    assert "(bright north_star)" in program.statements[1]
    assert "(And (sees $x ivy) (bright north_star)) (visits $x north_star)" in program.statements[2]
    assert program.query == "(: $proof (Not (follows ivy north_star)) $tv)"
    assert draft.queries[0].atom.arguments[1].kind == "symbol"
    assert compile_program(named_draft()) == program
    with pytest.raises(ValueError):
        named_draft(compact.VERSION)


@pytest.mark.parametrize("change", [
    {"Q": "!follows(ivy,north_star)"}, {"F1": "follows(ivy,north_star)"},
    {"R1": "sees($x,north_star) -> visits($x,ivy)"},
])
def test_v2_rejects_normalization_collisions_in_either_order(change):
    with pytest.raises(ValueError, match="collision"):
        named_draft(**change)


@pytest.mark.parametrize("value", [
    "$north star", "north $x", "north\tstar", "north (star)", "north!star",
    "a) (eval x", "x -> y", "north " + "s" * 128,
])
def test_v2_rejects_invalid_terms(value):
    with pytest.raises(ValueError):
        named_draft(Q=f"follows(ivy,{value})")
