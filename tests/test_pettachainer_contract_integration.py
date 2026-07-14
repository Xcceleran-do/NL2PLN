import pytest

from nl2pettachainer.compiler import compile_translation
from nl2pettachainer.models import TranslationDraft


policy = pytest.importorskip("pettachainer.server.policy")
worker = pytest.importorskip("pettachainer.server.worker")


def test_compiler_output_is_accepted_by_pettachainer_server_policy():
    draft = TranslationDraft.model_validate(
        {
            "statements": [
                {
                    "kind": "fact",
                    "atom": {
                        "predicate": "length",
                        "arguments": [
                            {"kind": "symbol", "value": "article"},
                            {"kind": "string", "value": "short"},
                        ],
                    },
                },
                {
                    "kind": "rule",
                    "premises": [
                        {
                            "predicate": "length",
                            "arguments": [
                                {"kind": "variable", "value": "$x"},
                                {"kind": "string", "value": "short"},
                            ],
                        }
                    ],
                    "conclusions": [
                        {
                            "predicate": "engagement",
                            "arguments": [
                                {"kind": "variable", "value": "$x"},
                                {"kind": "string", "value": "low"},
                            ],
                        }
                    ],
                },
            ],
            "queries": [
                {
                    "atom": {
                        "predicate": "engagement",
                        "arguments": [
                            {"kind": "symbol", "value": "article"},
                            {"kind": "variable", "value": "$level"},
                        ],
                    },
                    "source_query_index": 0,
                }
            ],
        }
    )

    statements, queries = compile_translation(draft, "integration")

    for statement in statements:
        assert policy.validate_statement_source(statement.source, 100_000).source == statement.source
    assert policy.validate_query_source(queries[0].source, 100_000) == queries[0].source

    results = worker._horn_reason(
        {
            "statements": [
                {"source": statement.source, "mine_patterns": []}
                for statement in statements
            ],
            "query": queries[0].source,
            "steps": 3,
            "max_derivations": 100,
        }
    )
    assert len(results) == 1
    assert '(engagement article "low")' in results[0]
    assert "rule-proof" in results[0]
