import pytest
from pydantic import ValidationError

from nl2pettachainer.compiler import compile_translation
from nl2pettachainer.contract import ContractError, validate_query, validate_statement
from nl2pettachainer.models import SignedAtom, SignedTranslationDraft, TranslationDraft


def atom(name, *args, negated=False):
    return {
        "predicate": name, "negated": negated,
        "arguments": [
            {"kind": "variable" if x.startswith("$") else "symbol", "value": x} for x in args
        ],
    }


def test_signed_compilation_preserves_polarity_and_binding():
    draft = SignedTranslationDraft.model_validate({
        "statements": [
            {"kind": "fact", "atom": atom("Tall", "A", negated=True)},
            {"kind": "rule", "premises": [
                atom("Tall", "$x", negated=True), atom("Sees", "$x", "B"),
            ], "conclusions": [atom("Likes", "$x", "B", negated=True)]},
        ],
        "queries": [{"atom": atom("Likes", "A", "B", negated=True), "source_query_index": 0}],
    })
    statements, queries = compile_translation(draft, "n")
    assert "(Not (Tall A))" in statements[0].source
    assert "(Implication (And (Not (Tall $x)) (Sees $x B)) (Not (Likes $x B)))" in statements[1].source
    assert queries[0].source == "(: $proof (Not (Likes A B)) $tv)"
    assert compile_translation(draft, "n") == (statements, queries)
    with pytest.raises(ContractError):
        validate_statement(statements[0].source)
    with pytest.raises(ContractError):
        validate_query(queries[0].source)


def test_positive_contract_unchanged():
    positive = atom("Tall", "A")
    del positive["negated"]
    data = {"statements": [{"kind": "fact", "atom": positive}]}
    original = compile_translation(TranslationDraft.model_validate(data), "n")
    assert compile_translation(SignedTranslationDraft.model_validate(data), "n") == original
    positive["negated"] = True
    with pytest.raises(ValidationError):
        TranslationDraft.model_validate(data)
    assert compile_translation(SignedTranslationDraft.model_validate(data), "n")[0][0].proof_id != original[0][0].proof_id
    with pytest.raises(ValidationError):
        SignedAtom.model_validate(atom("A", negated="false"))


@pytest.mark.parametrize("expression", [
    "(Not (Tall $x))", "(Not (Not (Tall A)))", "(Not A)", "(Not (eval A))",
    "(Not (Tall (call B)))", "(Not (And (A x) (B x)))", "(Not (A x) (B x))",
    "(Implication (Not (A $x)) (Not (B $y)))",
])
def test_signed_contract_still_rejects_unsafe_or_unbound_forms(expression):
    with pytest.raises(ContractError):
        validate_statement(f"(: id {expression} (STV 1 1))", signed=True)
