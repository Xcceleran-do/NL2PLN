from fastapi.testclient import TestClient

from nl2pettachainer.api import create_app
from nl2pettachainer.config import Settings
from nl2pettachainer.models import TranslationDraft, Usage


class FakeBackend:
    name = "fake-model"

    def __init__(self):
        self.calls = 0

    def ready(self):
        return True

    def translate(self, request, *, feedback=""):
        self.calls += 1
        return TranslationDraft.model_validate(
            {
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
                "queries": [],
            }
        ), Usage()


def test_translate_and_validate_endpoints():
    backend = FakeBackend()
    app = create_app(Settings.for_test(), backend)
    with TestClient(app) as client:
        translated = client.post("/v1/translate", json={"sentences": ["Fido is a dog."]})
        validated = client.post(
            "/v1/validate",
            json={"kind": "statement", "source": translated.json()["statements"][0]["source"]},
        )

    assert translated.status_code == 200
    assert translated.json()["contract_version"] == "pettachainer.horn.v1"
    assert validated.status_code == 200
    assert validated.json()["valid"] is True


def test_production_authentication_rejects_missing_or_wrong_tokens():
    secret = "a" * 32
    settings = Settings.for_test(
        environment="production",
        api_keys={"owner": secret},
        allowed_hosts=("testserver",),
    )
    app = create_app(settings, FakeBackend())
    with TestClient(app) as client:
        missing = client.post("/v1/translate", json={"sentences": ["Fido is a dog."]})
        wrong = client.post(
            "/v1/translate",
            headers={"Authorization": "Bearer wrong"},
            json={"sentences": ["Fido is a dog."]},
        )
        accepted = client.post(
            "/v1/translate",
            headers={"Authorization": f"Bearer {secret}"},
            json={"sentences": ["Fido is a dog."]},
        )

    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert accepted.status_code == 200


def test_request_schema_and_size_errors_are_structured():
    app = create_app(Settings.for_test(max_request_bytes=32), FakeBackend())
    with TestClient(app) as client:
        response = client.post("/v1/translate", json={"sentences": ["x" * 100]})

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert response.json()["error"]["request_id"]


def test_empty_translation_is_rejected_by_the_api_schema():
    app = create_app(Settings.for_test(), FakeBackend())
    with TestClient(app) as client:
        response = client.post("/v1/translate", json={})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_invalid_pln_is_rejected_without_execution():
    app = create_app(Settings.for_test(), FakeBackend())
    with TestClient(app) as client:
        response = client.post(
            "/v1/validate",
            json={
                "kind": "statement",
                "source": "(: bad (eval dangerous) (STV 1 1))",
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_pln"
