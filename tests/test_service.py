from nl2pettachainer.models import TranslateRequest, TranslationContext, TranslationDraft, Usage
from nl2pettachainer.service import TranslationService


GOOD_DRAFT = {
    "statements": [
        {
            "kind": "fact",
            "atom": {
                "predicate": "type",
                "arguments": [
                    {"kind": "symbol", "value": "Fido"},
                    {"kind": "symbol", "value": "dog"},
                ],
            },
        }
    ],
    "queries": [
        {
            "atom": {
                "predicate": "type",
                "arguments": [
                    {"kind": "symbol", "value": "Fido"},
                    {"kind": "variable", "value": "$kind"},
                ],
            },
            "source_query_index": 0,
        }
    ],
}


class FakeBackend:
    name = "fake-model"

    def __init__(self, drafts):
        self.drafts = list(drafts)
        self.calls = []

    def ready(self):
        return True

    def translate(self, request, *, feedback=""):
        self.calls.append(feedback)
        return TranslationDraft.model_validate(self.drafts.pop(0)), Usage(input_tokens=10, output_tokens=5)


def make_service(backend):
    return TranslationService(
        backend,
        max_total_input_chars=10_000,
        repair_attempts=1,
        cache_entries=10,
        cache_ttl_seconds=60,
    )


def test_service_compiles_and_caches_exact_requests():
    backend = FakeBackend([GOOD_DRAFT])
    service = make_service(backend)
    request = TranslateRequest(sentences=["Fido is a dog."], queries=["What is Fido?"])

    first = service.translate(request)
    second = service.translate(request)

    assert first.cached is False
    assert second.cached is True
    assert len(backend.calls) == 1
    assert first.namespace == second.namespace
    assert first.usage.input_tokens == 10


def test_service_repairs_a_contract_failure_once():
    bad = {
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
        ],
        "queries": GOOD_DRAFT["queries"],
    }
    backend = FakeBackend([bad, GOOD_DRAFT])
    service = make_service(backend)

    result = service.translate(
        TranslateRequest(sentences=["Fido is a dog."], queries=["What is Fido?"])
    )

    assert result.attempts == 2
    assert len(backend.calls) == 2
    assert "not bound" in backend.calls[1]


def test_predicate_allowlist_is_enforced_and_repaired():
    repaired = {
        **GOOD_DRAFT,
        "statements": [
            {
                **GOOD_DRAFT["statements"][0],
                "atom": {
                    **GOOD_DRAFT["statements"][0]["atom"],
                    "predicate": "category",
                },
            }
        ],
        "queries": [
            {
                **GOOD_DRAFT["queries"][0],
                "atom": {**GOOD_DRAFT["queries"][0]["atom"], "predicate": "category"},
            }
        ],
    }
    backend = FakeBackend([GOOD_DRAFT, repaired])
    service = make_service(backend)

    result = service.translate(
        TranslateRequest(
            sentences=["Fido is a dog."],
            queries=["What is Fido?"],
            context=TranslationContext(predicates=["category"]),
        )
    )

    assert result.attempts == 2
    assert "outside the allowlist" in backend.calls[1]
    assert "(category Fido dog)" in result.statements[0].source


def test_query_indexes_must_map_exactly_to_inputs():
    wrong_index = {
        **GOOD_DRAFT,
        "queries": [{**GOOD_DRAFT["queries"][0], "source_query_index": 1}],
    }
    backend = FakeBackend([wrong_index, GOOD_DRAFT])
    service = make_service(backend)

    result = service.translate(
        TranslateRequest(sentences=["Fido is a dog."], queries=["What is Fido?"])
    )

    assert result.attempts == 2
    assert "map exactly once" in backend.calls[1]
