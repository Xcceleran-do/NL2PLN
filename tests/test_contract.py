import pytest

from nl2pettachainer.contract import ContractError, validate_query, validate_statement
from nl2pettachainer.sexpr import QuotedString, parse_one


def test_parser_preserves_spaces_and_escapes_inside_strings():
    parsed = parse_one('(topic article "artificial intelligence")')

    assert parsed == ["topic", "article", QuotedString("artificial intelligence")]


def test_statement_contract_accepts_canonical_horn_rule():
    source = (
        '(: rule_1 (Implication (length $x "short") '
        '(engagement $x "low")) (STV 0.8 0.9))'
    )

    assert validate_statement(source) == source


def test_statement_contract_accepts_conjunctive_antecedent():
    source = (
        '(: rule_1 (Implication (And (length $x "short") (tone $x "clear")) '
        '(engagement $x "low")) (STV 0.8 0.9))'
    )

    assert validate_statement(source) == source


@pytest.mark.parametrize(
    "source",
    [
        '(: rule_1 (Implication (Premises (length $x "short")) (Conclusions (engagement $x "low"))) (STV 1 1))',
        '(: fact_1 (topic $x "AI") (STV 1 1))',
        '(: fact_1 (eval dangerous) (STV 1 1))',
        '(: fact_1 (topic article "AI") (STV 1.1 1))',
        '(: fact_1 (topic article "AI") (STV 1 1)) (: second (x) (STV 1 1))',
    ],
)
def test_statement_contract_rejects_unsafe_or_noncanonical_sources(source):
    with pytest.raises(ContractError):
        validate_statement(source)


def test_rule_contract_rejects_unbound_conclusion_variable():
    source = (
        '(: rule_1 (Implication (parent $x $y) '
        '(parent $y $z)) (STV 1 1))'
    )

    with pytest.raises(ContractError, match="not bound"):
        validate_statement(source)


def test_query_contract_requires_variable_proof_and_truth_value():
    assert validate_query('(: $proof (engagement article $level) $tv)')

    with pytest.raises(ContractError):
        validate_query('(: proof (engagement article $level) (STV 1 1))')
