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


def test_predicate_schema_enforces_arity_and_repairs():
    wrong_arity = {
        **GOOD_DRAFT,
        "statements": [
            {
                **GOOD_DRAFT["statements"][0],
                "atom": {
                    "predicate": "type",
                    "arguments": [{"kind": "symbol", "value": "Fido"}],
                },
            }
        ],
    }
    backend = FakeBackend([wrong_arity, GOOD_DRAFT])
    service = make_service(backend)

    result = service.translate(
        TranslateRequest(
            sentences=["Fido is a dog."],
            queries=["What is Fido?"],
            context=TranslationContext(
                predicate_schema=[
                    {
                        "name": "type",
                        "arity": 2,
                        "description": "entity, then its category",
                    }
                ]
            ),
        )
    )

    assert result.attempts == 2
    assert "incorrect predicate arities" in backend.calls[1]


def test_required_query_support_repairs_disconnected_topic_entity():
    article = {"kind": "local", "value": "post_demystifying_zkp"}
    topic = {"kind": "local", "value": "topic_demystifying_zkp"}
    variable = {"kind": "variable", "value": "$subject"}
    technology = {"kind": "symbol", "value": "technology"}
    high = {"kind": "symbol", "value": "high"}
    analytical = {"kind": "symbol", "value": "analytical"}

    disconnected = {
        "statements": [
            {
                "kind": "rule",
                "premises": [
                    {"predicate": "has_topic", "arguments": [variable, technology]},
                    {"predicate": "has_complexity", "arguments": [variable, high]},
                    {"predicate": "has_tone", "arguments": [variable, analytical]},
                ],
                "conclusions": [
                    {"predicate": "has_engagement", "arguments": [variable, high]}
                ],
                "source_sentence_indexes": [0],
            },
            {
                "kind": "fact",
                "atom": {"predicate": "has_topic", "arguments": [topic, technology]},
                "source_sentence_indexes": [1],
            },
            {
                "kind": "fact",
                "atom": {"predicate": "has_complexity", "arguments": [topic, high]},
                "source_sentence_indexes": [1],
            },
            {
                "kind": "fact",
                "atom": {"predicate": "has_tone", "arguments": [topic, analytical]},
                "source_sentence_indexes": [1],
            },
        ],
        "queries": [
            {
                "atom": {"predicate": "has_engagement", "arguments": [article, high]},
                "source_query_index": 0,
            }
        ],
    }
    repaired = {
        **disconnected,
        "statements": [
            disconnected["statements"][0],
            *[
                {
                    **statement,
                    "atom": {
                        **statement["atom"],
                        "arguments": [article, statement["atom"]["arguments"][1]],
                    },
                }
                for statement in disconnected["statements"][1:]
            ],
        ],
    }
    backend = FakeBackend([disconnected, repaired])
    service = make_service(backend)

    result = service.translate(
        TranslateRequest(
            namespace="task_13",
            sentences=[
                "Technological topics with high complexity and analytical tone tend to get high engagement.",
                "The post discusses a technological topic with high complexity and analytical tone.",
            ],
            queries=["Does the post have high engagement?"],
            require_query_support=True,
        )
    )

    assert result.attempts == 2
    assert "do not structurally support" in backend.calls[1]
    assert "(has_topic task_13_post_demystifying_zkp technology)" in result.statements[1].source


def _passage_draft(indexes_per_statement):
    """A draft asserting one fact per entry, tagged with the given provenance."""
    return {
        "statements": [
            {
                "kind": "fact",
                "atom": {
                    "predicate": "type",
                    "arguments": [
                        {"kind": "symbol", "value": name},
                        {"kind": "symbol", "value": "dog"},
                    ],
                },
                "source_sentence_indexes": indexes,
            }
            for name, indexes in zip(("Fido", "Rex", "Bella"), indexes_per_statement)
        ],
        "queries": [],
    }


def test_multi_sentence_passage_keeps_its_single_input_index():
    # A caller passing a whole passage as one item is the normal case for
    # PeTTaChainer's add-knowledge endpoint. The model numbers the sentences it
    # found inside that item, which points at input positions that do not exist.
    # Only position 0 can be the source, so the translation must survive with
    # every statement attributed there rather than being rejected outright.
    backend = FakeBackend([_passage_draft([[0], [1], [2]])])
    service = make_service(backend)

    result = service.translate(
        TranslateRequest(sentences=["Fido is a dog. Rex is a dog. Bella is a dog."])
    )

    assert len(result.statements) == 3
    assert [item.source_sentence_indexes for item in result.statements] == [[0], [0], [0]]
    # Repaired in place, so no second model call was billed.
    assert result.attempts == 1
    assert len(backend.calls) == 1


def test_out_of_range_index_still_fails_when_several_items_are_sent():
    # With more than one item the model's intent is genuinely ambiguous, so a bad
    # index has to stay an error: silently moving it would attribute a statement
    # to the wrong sentence.
    backend = FakeBackend([_passage_draft([[0], [7], [1]]), _passage_draft([[0], [1], [1]])])
    service = make_service(backend)

    result = service.translate(
        TranslateRequest(sentences=["Fido is a dog.", "Rex is a dog."])
    )

    assert result.attempts == 2
    feedback = backend.calls[1]
    assert "[7]" in feedback
    assert "must be between 0 and 1" in feedback
