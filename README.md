# NL2PeTTaChainer

NL2PeTTaChainer is a headless natural-language compiler for the independently
deployed [PeTTaChainer](https://github.com/rTreutlein/PeTTaChainer) reasoning
server. It translates statements and questions into a conservative, validated
Horn-PLN subset and never executes generated model text.

## Reliability architecture

The production path is deliberately different from direct text generation:

```text
natural language
    -> typed semantic AST from the configured model
    -> deterministic namespace and proof-id assignment
    -> deterministic PeTTa source compiler
    -> local security/grammar validator
    -> optional one-shot repair using validator feedback
    -> API response
```

The model cannot choose executable operators or emit raw MeTTa. The compiler
supports ground facts, Horn rules with explicit `Premises` and `Conclusions`,
bounded `STV` values, typed terms, and one atom per query. Constructs outside
`pettachainer.horn.v1` are rejected instead of approximated silently.
When `context.predicates` is non-empty it is a strict ontology allowlist, not a
suggestion; an out-of-vocabulary model result is rejected and repaired once.

This design follows the AST-guided generation results reported by
[NL2LOGIC](https://arxiv.org/abs/2602.13237), the solver-feedback refinement
pattern in [Logic-LM](https://arxiv.org/abs/2305.12295), neurosymbolic separation
in [LINC](https://arxiv.org/abs/2310.15164), and constrained-output work such as
[Outlines](https://github.com/dottxt-ai/outlines) and
[llguidance](https://github.com/guidance-ai/llguidance). The gold-corpus roadmap
uses resources such as [FOLIO](https://github.com/Yale-LILY/FOLIO) while keeping
PeTTa semantics as the final executable contract.

## Configuration

Copy `.env.example` to `.env`. Required production values are:

```dotenv
NL2PC_BEDROCK_MODEL_ID=deepseek.v3.2
NL2PC_API_KEYS=mindplex:GENERATE_AT_LEAST_32_RANDOM_CHARACTERS
AWS_REGION=us-east-1
```

`NL2PC_API_KEYS` is an owner-to-secret allowlist. Clients send only the secret:

```http
Authorization: Bearer GENERATE_AT_LEAST_32_RANDOM_CHARACTERS
```

The service defaults to temperature zero, one provider retry, one
validator-feedback repair, two concurrent translations, a 45-second deadline,
and a bounded exact-request cache. See `.env.example` for all limits.

## Run with Docker

```bash
cp .env.example .env
docker compose up --build
```

The API listens on `http://127.0.0.1:8080`.

## Translate

```bash
curl -sS http://127.0.0.1:8080/v1/translate \
  -H 'Authorization: Bearer YOUR_SECRET' \
  -H 'Content-Type: application/json' \
  -d '{
    "namespace": "example",
    "sentences": [
      "Fido is a dog.",
      "If something is a dog, it is an animal."
    ],
    "queries": ["What type of thing is Fido?"],
    "require_query_support": true,
    "context": {
      "predicate_schema": [
        {"name": "type", "arity": 2, "description": "entity, then category"}
      ]
    }
  }'
```

`predicate_schema` is a strict vocabulary and arity contract. Set
`require_query_support` when the translated sentences are intended to prove the
translated query; the service will repair or reject disconnected translations.

Each returned statement includes a deterministic proof ID and SHA-256
idempotency key suitable for PeTTaChainer's bulk ingestion endpoint. The service
does not write to a knowledge base; the caller controls that operation.

## Validate without invoking a model

```bash
curl -sS http://127.0.0.1:8080/v1/validate \
  -H 'Authorization: Bearer YOUR_SECRET' \
  -H 'Content-Type: application/json' \
  -d '{
    "kind": "statement",
    "source": "(: dog-fido (type Fido dog) (STV 1 1))"
  }'
```

## Development and training

Production code lives in `src/nl2pettachainer`. The older DSPy optimization
experiments remain in `src/nl2pln.py`, `src/simba.py`, and `src/gepa_opt.py` and
are intentionally excluded from the runtime package.

```bash
uv sync --extra dev
uv run pytest -q
```

Training dependencies are isolated behind `uv sync --extra training`. A model
artifact is not promoted to production until it passes contract validation,
PeTTaChainer policy compatibility, proof/no-proof gold cases, adversarial input,
determinism, and cost/latency gates.
