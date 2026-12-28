import json

import pytest

from nl2pettachainer.benchmarks.augmented.formalization import (
    FixtureBackend, chat_digest, compile_program, format_request, parse_draft, request_for,
)
from nl2pettachainer.benchmarks.inference import Completion, Generation, invoke
from nl2pettachainer.benchmarks.proofwriter import ModelInput
from nl2pettachainer.models import TranslationDraft


def simple_draft():
    atom = {"predicate": "Blue", "arguments": [{"kind": "symbol", "value": "Ada"}]}
    return {
        "statements": [{"kind": "fact", "atom": atom, "source_sentence_indexes": [0]}],
        "queries": [{"source_query_index": 0, "atom": dict(atom, negated=True)}],
    }


@pytest.fixture
def request_data():
    return request_for(ModelInput("Ada is blue.", ("Ada is blue.",), (), "Ada is not blue."))


def test_production_signature_and_compiler_with_local_backend(tmp_path, request_data):
    chat = format_request(request_data)
    assert "Translate natural language into a typed PeTTaChainer" in chat.system
    assert "SignedTranslationDraft" in chat.system and "negated" in chat.system
    assert "Ada is blue." in chat.user and "Ada is not blue." in chat.user
    assert "require_query_support" in chat.user and not request_data.require_query_support
    path = tmp_path / "fixture.json"
    raw = json.dumps({"draft": simple_draft()})
    path.write_text(json.dumps({chat_digest(chat): raw}))
    backend = FixtureBackend(path)
    result = invoke(backend, chat, Generation(max_new_tokens=4096))
    assert result.completion.raw == raw and backend.synthetic
    draft = parse_draft(request_data, result.completion)
    assert isinstance(draft, TranslationDraft)
    program = compile_program(draft)
    assert program.query == "(: $proof (Not (Blue Ada)) $tv)"
    assert program.complement == "(: $proof (Blue Ada) $tv)"
    assert "(Blue Ada) (STV 1 1)" in program.statements[0]
    with pytest.raises(TypeError):
        request_for({"label": "False", "proof": "hidden"})


@pytest.mark.parametrize("raw", [
    "", "not JSON", "{} trailing", '["True"]', '{"draft": {}, "draft": {}}',
    '{"draft": {}, "label":"True"}', '{"draft":{}}', "<think>text</think>{}",
])
def test_strict_parse_never_repairs(request_data, raw):
    with pytest.raises(ValueError):
        parse_draft(request_data, Completion(raw=raw, finish_reason="eos"))


@pytest.mark.parametrize("bad", ["truncated", "variable", "provenance", "duplicate", "arity"])
def test_failed_formalizations(request_data, bad):
    data = simple_draft()
    if bad == "variable":
        data["queries"][0]["atom"]["arguments"] = [{"kind": "variable", "value": "$x"}]
    if bad == "provenance":
        data["statements"][0]["source_sentence_indexes"] = []
    if bad == "duplicate":
        data["queries"] *= 2
    if bad == "arity":
        data["queries"][0]["atom"]["arguments"] *= 2
        data["statements"][0]["atom"]["arguments"] = [{"kind": "symbol", "value": "Ada"}]
    completion = Completion(
        raw=json.dumps({"draft": data}), finish_reason="length" if bad == "truncated" else "stop"
    )
    with pytest.raises(ValueError):
        parse_draft(request_data, completion)
