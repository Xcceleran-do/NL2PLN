import pytest

from nl2pettachainer.compiler import compile_translation
from nl2pettachainer.contract import ContractError
from nl2pettachainer.models import TranslationDraft


def draft(payload) -> TranslationDraft:
    return TranslationDraft.model_validate(payload)


def test_compiler_emits_canonical_server_sources_and_stable_ids():
    translation = draft(
        {
            "statements": [
                {
                    "kind": "fact",
                    "atom": {
                        "predicate": "length",
                        "arguments": [
                            {"kind": "local", "value": "article"},
                            {"kind": "string", "value": "short value"},
                        ],
                    },
                    "truth": {"strength": 1, "confidence": 1},
                    "source_sentence_indexes": [0],
                },
                {
                    "kind": "rule",
                    "premises": [
                        {
                            "predicate": "length",
                            "arguments": [
                                {"kind": "variable", "value": "$x"},
                                {"kind": "string", "value": "short value"},
                            ],
                        }
                    ],
                    "conclusions": [
                        {
                            "predicate": "engagement",
                            "arguments": [
                                {"kind": "variable", "value": "$x"},
                                {"kind": "symbol", "value": "low"},
                            ],
                        }
                    ],
                    "truth": {"strength": 0.8, "confidence": 0.9},
                },
            ],
            "queries": [
                {
                    "atom": {
                        "predicate": "engagement",
                        "arguments": [
                            {"kind": "local", "value": "article"},
                            {"kind": "variable", "value": "$level"},
                        ],
                    },
                    "source_query_index": 0,
                }
            ],
        }
    )

    statements, queries = compile_translation(translation, "doc_1")

    assert '(length doc_1_article "short value")' in statements[0].source
    assert "(Implication (length" in statements[1].source
    assert "Premises" not in statements[1].source
    assert statements[0].idempotency_key
    assert queries[0].source == "(: $proof (engagement doc_1_article $level) $tv)"

    repeated, _ = compile_translation(translation, "doc_1")
    assert repeated[0].proof_id == statements[0].proof_id
    assert repeated[0].idempotency_key == statements[0].idempotency_key


def test_compiler_rejects_unbound_rule_variables():
    translation = draft(
        {
            "statements": [
                {
                    "kind": "rule",
                    "premises": [
                        {"predicate": "dog", "arguments": [{"kind": "variable", "value": "$x"}]}
                    ],
                    "conclusions": [
                        {"predicate": "likes", "arguments": [{"kind": "variable", "value": "$y"}]}
                    ],
                }
            ]
        }
    )

    with pytest.raises(ContractError, match="not bound"):
        compile_translation(translation, "doc")
