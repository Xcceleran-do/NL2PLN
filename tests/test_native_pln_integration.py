"""Exercise native PeTTaChainer in-process, without the HTTP worker or Horn fallback."""

import pytest

from nl2pettachainer.compiler import compile_translation
from nl2pettachainer.models import TranslationDraft
from nl2pettachainer.sexpr import parse_one


janus = pytest.importorskip("janus_swi", reason="Native PLN requires Janus-SWI and SWI-Prolog")
petta = pytest.importorskip("petta", reason="Native PLN requires PeTTaChainer's pinned PeTTa runtime")
pettachainer = pytest.importorskip("pettachainer", reason="Install the sibling PeTTaChainer checkout")

HUMAN = "(: h (Human Socrates) (STV 1.0 1.0))"
MORTAL_RULE = "(: hm (Implication (Human $x) (Mortal $x)) (STV 1.0 1.0))"
CHAIN = (
    HUMAN,
    "(: r1 (Implication (Human $x) (Mammal $x)) (STV 1.0 1.0))",
    "(: r2 (Implication (Mammal $x) (Animal $x)) (STV 1.0 1.0))",
    "(: r3 (Implication (Animal $x) (Mortal $x)) (STV 1.0 1.0))",
)


def native_engine(*statements):
    engine = pettachainer.PeTTaChainer(logic_config="pln")
    assert isinstance(engine.handler, petta.PeTTa)
    for statement in statements:
        engine.add_atom(statement)
    return engine


def query(engine, proposition, steps=200):
    # A timed Python query spawns a worker and replays inputs, losing live KB state.
    return engine.query(f"(: $proof {proposition} $tv)", steps=steps, timeout_sec=0)


def proof_symbols(term):
    if isinstance(term, list):
        for child in term:
            yield from proof_symbols(child)
    else:
        yield term


def read_result(results, proposition):
    """Check the grounded answer and extract evidence without matching rendered proofs."""
    assert len(results) == 1, results
    tag, proof, answer, tv = parse_one(results[0])
    assert tag == ":"
    assert answer == parse_one(proposition)
    kind, strength, confidence = tv
    assert kind == "STV"
    return set(proof_symbols(proof)), float(strength), float(confidence)


def require_answer(engine, proposition, steps=200):
    return read_result(query(engine, proposition, steps), proposition)


def test_native_handler_and_pln_configuration():
    assert janus.query_once("current_prolog_flag(version, V)")["truth"]
    engine = native_engine()
    assert engine.handler.process_metta_string("!(current-logic)") == ["PLN"]


def test_direct_fact_retrieval():
    engine = native_engine(HUMAN)
    proof, strength, confidence = require_answer(engine, "(Human Socrates)")
    assert "h" in proof
    assert (strength, confidence) == pytest.approx((1, 1))


def test_compiled_single_step_deduction():
    socrates = {"kind": "symbol", "value": "Socrates"}
    x = {"kind": "variable", "value": "$x"}
    draft = TranslationDraft.model_validate(
        {
            "statements": [
                {"kind": "fact", "atom": {"predicate": "Human", "arguments": [socrates]}},
                {
                    "kind": "rule",
                    "premises": [{"predicate": "Human", "arguments": [x]}],
                    "conclusions": [{"predicate": "Mortal", "arguments": [x]}],
                },
            ],
            "queries": [
                {"atom": {"predicate": "Mortal", "arguments": [socrates]}, "source_query_index": 0}
            ],
        }
    )
    statements, queries = compile_translation(draft, "native")
    assert {statement.kind for statement in statements} == {"fact", "rule"}
    engine = native_engine(*(statement.source for statement in statements))
    results = engine.query(queries[0].source, steps=200, timeout_sec=0)
    proof, strength, confidence = read_result(results, "(Mortal Socrates)")
    assert {statement.proof_id for statement in statements} <= proof
    assert strength == pytest.approx(1)
    assert 0.99 < confidence < 1


def test_multi_step_deduction():
    engine = native_engine(*CHAIN)
    proof, strength, confidence = require_answer(engine, "(Mortal Socrates)")
    assert {"h", "r1", "r2", "r3"} <= proof
    assert strength == pytest.approx(1)
    assert 0.99 < confidence < 1


def test_missing_evidence_for_both_polarities():
    engine = native_engine(HUMAN)
    assert query(engine, "(Musician Socrates)") == []
    assert query(engine, "(Not (Musician Socrates))") == []


def test_explicit_negation_complements_strength_and_preserves_evidence():
    engine = native_engine("(: nm (Not (Musician Socrates)) (STV 1.0 1.0))")
    positive = "(Musician Socrates)"
    negative = "(Not (Musician Socrates))"
    [stored] = engine.all_facts()
    atom, _, source, tv = parse_one(stored)
    assert atom == parse_one(positive)
    assert source == "nm"
    assert tv[0] == "STV"
    assert tuple(map(float, tv[1:])) == pytest.approx((0, 1))

    proof, strength, confidence = require_answer(engine, positive)
    assert "nm" in proof
    assert (strength, confidence) == pytest.approx((0, 1))
    proof, strength, confidence = require_answer(engine, negative)
    assert {"negated", "nm"} <= proof
    assert (strength, confidence) == pytest.approx((1, 1))


def test_conditional_modus_ponens_propagates_uncertainty():
    engine = native_engine(
        "(: rain (Rain Athens) (STV 0.7 0.8))",
        "(: rw (Implication (Rain $x) (Wet $x)) (CTV (STV 0.9 0.85) (STV 0.2 0.6)))",
    )
    proof, strength, confidence = require_answer(engine, "(Wet Athens)")
    assert {"rain", "rw"} <= proof

    # Independently propagate Beta variances for the two branches and the antecedent.
    # PeTTaChainer/pettachainer/metta/tv_formulas.metta uses evidence constant K=800.
    def variance(mean, conf):
        return mean * (1 - mean) / (800 * conf / (1 - conf) + 1)

    rain, wet_if_rain, wet_without_rain = 0.7, 0.9, 0.2
    vr = variance(rain, 0.8)
    vp = variance(wet_if_rain, 0.85)
    vn = variance(wet_without_rain, 0.6)
    mean = rain * wet_if_rain + (1 - rain) * wet_without_rain
    contrast = wet_if_rain - wet_without_rain
    var = rain**2 * vp + (1 - rain) ** 2 * vn + vr * (contrast**2 + vp + vn)
    count = mean * (1 - mean) / var - 1
    assert strength == pytest.approx(mean, abs=1e-12)
    assert confidence == pytest.approx(count / (count + 800), abs=1e-12)


def test_observed_base_rates_enable_bayesian_inversion():
    mortal = "(: m (Mortal Socrates) (STV 1.0 1.0))"
    assert query(native_engine(mortal, MORTAL_RULE), "(Human Socrates)") == []
    engine = native_engine(
        mortal,
        MORTAL_RULE,
        "(: hp (Human Plato) (STV 1.0 1.0))",
        "(: hn (Not (Human Zeus)) (STV 1.0 1.0))",
        "(: mn (Not (Mortal Zeus)) (STV 1.0 1.0))",
    )
    proof, strength, confidence = require_answer(engine, "(Human Socrates)")
    # Both observed rates are 1/2. Inversion yields unit strength with very weak
    # confidence even though the premises do not deductively entail Human(Socrates).
    assert {"inverted", "hm", "m", "hp", "hn", "mn"} <= proof
    assert strength == pytest.approx(1)
    assert confidence == pytest.approx(1e-6, abs=1e-10)


def test_small_search_budget_can_miss_a_provable_goal():
    goal = "(Mortal Socrates)"
    assert query(native_engine(*CHAIN), goal, steps=1) == []
    proof, strength, _ = require_answer(native_engine(*CHAIN), goal, steps=200)
    assert {"h", "r1", "r2", "r3"} <= proof
    assert strength == pytest.approx(1)


def test_sequential_knowledge_bases_isolate_facts_rules_and_materialized_proofs():
    first = native_engine(HUMAN, MORTAL_RULE)
    results = first.query_many_materialization(["(: $proof (Mortal Socrates) $tv)"], steps=200)
    proof, strength, _ = read_result(results[0], "(Mortal Socrates)")
    assert {"hm", "h"} <= proof
    assert strength == pytest.approx(1)
    assert len(first.select_facts("(Mortal Socrates)")) == 1

    second = native_engine()
    assert second.kb != first.kb
    assert second.all_facts() == []
    assert query(second, "(Human Socrates)") == []
    assert query(second, "(Mortal Socrates)") == []

    second.add_atom("(: p (Human Plato) (STV 1.0 1.0))")
    proof, strength, _ = require_answer(second, "(Human Plato)")
    assert "p" in proof
    assert strength == pytest.approx(1)
    assert query(second, "(Mortal Plato)") == []
    assert query(first, "(Human Plato)") == []
    second.add_atom(MORTAL_RULE)
    proof, strength, _ = require_answer(second, "(Mortal Plato)")
    assert {"hm", "p"} <= proof
    assert strength == pytest.approx(1)
    assert query(second, "(Mortal Socrates)") == []
    assert len(first.select_facts("(Mortal Socrates)")) == 1
