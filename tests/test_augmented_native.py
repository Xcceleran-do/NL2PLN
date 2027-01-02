"""Synthetic programs against real PeTTaChainer with all native rules enabled."""

from types import SimpleNamespace

import pytest

from nl2pettachainer.benchmarks.augmented import worker
from nl2pettachainer.benchmarks.augmented.formalization import Program
from nl2pettachainer.benchmarks.augmented.native import Search, _trace, parse_answer, reason
from nl2pettachainer.benchmarks.augmented.policy import classify

pytest.importorskip("janus_swi", reason="native integration requires Janus and SWI-Prolog")
pytest.importorskip("petta", reason="native integration requires PeTTa")
engine = pytest.importorskip("pettachainer", reason="install the sibling native checkout")

HUMAN = "(Human Socrates)"
MORTAL = "(Mortal Socrates)"
RULE = "(Implication (Human $x) (Mortal $x))"
CHAIN = [
    HUMAN, "(Implication (Human $x) (Mammal $x))",
    "(Implication (Mammal $x) (Animal $x))", "(Implication (Animal $x) (Mortal $x))",
]


def program(*expressions, goal=MORTAL, negative=False):
    pair = [f"(: $proof {body} $tv)" for body in (goal, f"(Not {goal})")]
    return Program(
        statements=[f"(: id{i} {body} (STV 1 1))" for i, body in enumerate(expressions)],
        query=pair[negative], complement=pair[not negative],
    )


def evaluate(capsys, compiled, search=Search()):
    worker.execute(compiled, search)
    trace = _trace(capsys.readouterr().out.encode(), 0, None)
    assert trace.error is None and trace.exhausted is None
    return classify(compiled, trace, search, "bounded-owa-v1"), trace


@pytest.mark.parametrize("facts,negative,label", [
    ([MORTAL], False, "True"),
    ([f"(Not {MORTAL})"], False, "False"),
    ([f"(Not {MORTAL})"], True, "True"),
    ([HUMAN, RULE], True, "False"),
    ([HUMAN, "(Implication (Human $x) (Not (Mortal $x)))"], False, "False"),
    (["(Not (Human Socrates))", "(Sees Socrates Bob)",
      "(Implication (And (Not (Human $x)) (Sees $x Bob)) (Mortal $x))"], False, "True"),
    (CHAIN, False, "True"),
])
def test_native_signed_proofs(capsys, facts, negative, label):
    decision, trace = evaluate(capsys, program(*facts, negative=negative))
    assert (decision.status, decision.label) == ("deductive", label)
    query, complement = trace.queries
    assert query.answers[0].strength == float(label == "True")
    assert complement.answers[0].strength == float(label != "True")
    if len(facts) > 1:
        assert 0 < query.answers[0].confidence < 1


def test_inversion_is_recorded_without_categorical_credit(capsys):
    compiled = program(
        MORTAL, RULE, "(Human Plato)", "(Not (Human Zeus))", "(Not (Mortal Zeus))",
        goal=HUMAN,
    )
    decision, trace = evaluate(capsys, compiled)
    assert decision.label is None and decision.status == "non_deductive"
    assert "inversion" in decision.rationale
    answer = trace.queries[0].answers[0]
    assert answer.strength == 1 and answer.confidence == pytest.approx(1e-6)


def test_by_does_not_prove_denial_of_antecedent(capsys):
    decision, trace = evaluate(capsys, program("(Not (Human Socrates))", RULE))
    assert trace.queries[1].answers[0].strength == 1
    assert decision.status == "non_deductive" and decision.label is None
    assert "antecedent" in decision.rationale


def test_conflict_and_nonunit(capsys):
    decision, _ = evaluate(capsys, program(MORTAL, f"(Not {MORTAL})"))
    assert decision.status == "conflict" and decision.label is None
    compiled = program(MORTAL)
    compiled.statements[0] = compiled.statements[0].replace("STV 1 1", "STV 1 0.7")
    decision, _ = evaluate(capsys, compiled)
    assert decision.status == "non_deductive" and decision.label is None


def test_budget_recovery_and_no_leakage(capsys):
    search = Search(steps=1, confirm_steps=200)
    decision, trace = evaluate(capsys, program(*CHAIN), search)
    assert decision.label == "True" and "recovered" in decision.rationale
    assert [q.steps for q in trace.queries] == [1, 1, 200, 200]
    assert not any(q.answers for q in trace.queries[:2])
    compiled = program(HUMAN)
    decision, trace = evaluate(capsys, compiled, search)
    assert decision.status == "bounded_unknown" and decision.label == "Unknown"
    assert classify(compiled, trace, search, "abstain-v1").label is None
    trace.queries.pop()
    assert classify(compiled, trace, search, "bounded-owa-v1").status == "incomplete_search"


def test_timeout_is_not_unknown():
    compiled, search = program(HUMAN), Search(timeout_seconds=0.001)
    decision = classify(compiled, reason(compiled, search), search, "bounded-owa-v1")
    assert decision.status == "timeout" and decision.label is None
    with pytest.raises(ValueError):
        Search(steps=200, confirm_steps=200)


def test_no_fallback_or_unrelated_answers(monkeypatch):
    monkeypatch.setattr(engine, "PeTTaChainer", lambda **kw: SimpleNamespace(handler=object()))
    with pytest.raises(RuntimeError, match="native PeTTa"):
        worker.execute(program(HUMAN), Search())
    with pytest.raises(ValueError, match="conclusion"):
        parse_answer("(: a (Human Socrates) (STV 1 1))", program(HUMAN).query)


def test_partial_worker_output_survives_timeout():
    from nl2pettachainer.benchmarks.inference import ExecutionError

    partial = (
        b'PLN:{"stage":"initialization","seconds":0.3}\n'
        b'PLN:{"stage":"query","side":"query","steps":200,"raw":[],"answers":[],"seconds":1}\n'
        b'PLN:{"stage":"query"'
    )
    trace = _trace(partial, 5, ExecutionError(type="Timeout", message="cut off"))
    assert trace.initialization_seconds == 0.3 and trace.reasoning_seconds == 1
    assert len(trace.queries) == 1
    assert classify(program(HUMAN), trace, Search(), "bounded-owa-v1").status == "timeout"


@pytest.mark.parametrize("kind_source", ["Red", "Young"])
def test_native_conjunction_with_shared_or_independent_facts(capsys, kind_source):
    # Both entail Happy classically. Pin the observed overlap behavior at d8c2d778.
    statements = [
        "(Red Ada)", "(Young Ada)",
        "(Implication (Red $x) (Warm $x))",
        f"(Implication ({kind_source} $x) (Kind $x))",
        "(Implication (And (Warm $x) (Kind $x)) (Happy $x))",
    ]
    compiled = program(*statements, goal="(Happy Ada)")
    search = Search(steps=200, confirm_steps=400)
    _, trace = evaluate(capsys, compiled, search)
    bounded = classify(compiled, trace, search, "bounded-owa-v2")
    abstain = classify(compiled, trace, search, "abstain-v2")
    if kind_source == "Red":
        assert [q.steps for q in trace.queries] == [200, 200, 400, 400]
        assert all(not q.raw and not q.answers for q in trace.queries)
        assert (bounded.status, bounded.label) == ("bounded_unknown", "Unknown")
        assert (abstain.status, abstain.label) == ("no_evidence", None)
        # Each branch succeeds separately, even though their conjunction fails.
        for goal in ("(Warm Ada)", "(Kind Ada)"):
            premise = program(*statements, goal=goal)
            _, branch = evaluate(capsys, premise, search)
            assert classify(premise, branch, search, "bounded-owa-v2").label == "True"
    else:
        query, complement = trace.queries
        answer = query.answers[0]
        assert answer.proof[0] == "by"
        assert answer.strength == 1 and answer.confidence > 0
        assert complement.answers[0].strength == 0
        for decision in (bounded, abstain):
            assert (decision.status, decision.label) == ("deductive", "True")


@pytest.mark.parametrize("negative", [False, True])
def test_v2_accepts_independent_native_support_inside_conjunction(capsys, negative):
    facts = [
        "(Not (Windy Pier))", "(Open Pier)", "(Lit Pier)",
        "(Implication (Windy $x) (Open $x))",
        "(Implication (And (Open $x) (Lit $x)) (Visible $x))",
    ]
    compiled = program(*facts, goal="(Visible Pier)", negative=negative)
    v1, trace = evaluate(capsys, compiled)
    assert "merge/revision" in trace.queries[0].raw[0]
    assert v1.status == "non_deductive"
    for policy in ("bounded-owa-v2", "abstain-v2"):
        decision = classify(compiled, trace, Search(), policy)
        assert decision.status == "deductive"
        assert decision.label == ("False" if negative else "True")


@pytest.mark.parametrize("compiled,status", [
    (program(MORTAL, RULE, "(Human Plato)", "(Not (Human Zeus))", "(Not (Mortal Zeus))",
             goal=HUMAN), "non_deductive"),
    (program("(Not (Human Socrates))", RULE), "non_deductive"),
    (program(MORTAL, f"(Not {MORTAL})"), "conflict"),
    (program("(Not (Human Socrates))", "(Not (Wise Socrates))", RULE,
             "(Implication (Wise $x) (Mortal $x))"), "non_deductive"),
])
def test_v2_does_not_credit_unsupported_or_conflicting_native_evidence(capsys, compiled, status):
    _, trace = evaluate(capsys, compiled)
    for policy in ("bounded-owa-v2", "abstain-v2"):
        decision = classify(compiled, trace, Search(), policy)
        assert decision.status == status and decision.label is None


def test_v2_native_negative_conclusion_and_empty_search(capsys):
    negative = program(HUMAN, "(Implication (Human $x) (Not (Mortal $x)))")
    _, trace = evaluate(capsys, negative)
    assert classify(negative, trace, Search(), "bounded-owa-v2").label == "False"
    empty = program(HUMAN)
    _, trace = evaluate(capsys, empty)
    assert classify(empty, trace, Search(), "bounded-owa-v2").label == "Unknown"
    assert classify(empty, trace, Search(), "abstain-v2").label is None


def test_v2_merge_must_not_clear_unrelated_issues(capsys):
    # An independently established subgoal cannot rescue another false premise.
    compiled = program(
        "(Not (Windy Pier))", "(Open Pier)", "(Not (Lit Pier))",
        "(Implication (Windy $x) (Open $x))",
        "(Implication (And (Lit $x) (Open $x)) (Visible $x))", goal="(Visible Pier)",
    )
    _, trace = evaluate(capsys, compiled)
    assert "merge/revision" in trace.queries[0].raw[0]
    decision = classify(compiled, trace, Search(), "bounded-owa-v2")
    assert decision.status == "non_deductive" and decision.label is None
