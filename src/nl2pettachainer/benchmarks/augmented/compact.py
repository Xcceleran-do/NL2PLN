"""Compact, keyed serialization of categorical signed translation drafts."""

import json
import re

from ...models import TranslateRequest
from ..inference import Chat

VERSION = "compact-signed-v1"
SYSTEM = """Translate each sentence into logic. Return only one flat JSON object with exactly
the same keys as the input and one string per key. No Markdown, explanations or answers.
F keys are ground facts. Q is the ground proposition to check, even if unsupported.
R keys are rules: join all conditions with & and use -> before the single conclusion.
Use unary properties like blue(ada) and binary relations like sees(ada,bob) in
subject,object order. Use consistent lowercase identifiers, spelling and arity.
Use names for individuals (the owl = owl). For someone, something or every, use
$x throughout the rule for that individual. Bind each conclusion variable in a condition.
Preserve explicit negation with ! directly before the predicate in any position.
Translate only what is stated. Never infer extra facts.

Example input:
{"F1":"Mira helps Jo.","F2":"Jo is not tired.","R1":"Anyone who helps Jo and is not tired is not idle.","Q":"Mira is not idle."}
Example output:
{"F1":"helps(mira,jo)","F2":"!tired(jo)","R1":"helps($x,jo) & !tired($x) -> !idle($x)","Q":"!idle(mira)"}"""


def _keys(request: TranslateRequest, facts: int) -> list[str]:
    if not 0 <= facts <= len(request.sentences) or len(request.queries) != 1:
        raise ValueError("expected a fact/rule partition and one query")
    return [f"F{i+1}" if i < facts else f"R{i-facts+1}" for i in range(len(request.sentences))]


def format_chat(request: TranslateRequest, facts: int) -> Chat:
    items = dict(zip(_keys(request, facts), request.sentences, strict=True))
    items["Q"] = request.queries[0]
    return Chat(SYSTEM, json.dumps(items, ensure_ascii=False, separators=(",", ":")))


def _atom(text: str) -> dict:
    # The production term models validate identifier spelling and length.
    match = re.fullmatch(r"(!?)([A-Za-z_][A-Za-z0-9_-]*)\s*\(([^()]*)\)", text.strip())
    if not match:
        raise ValueError(f"invalid compact atom: {text[:100]!r}")
    sign, predicate, arguments = match.groups()
    terms = []
    for arg in arguments.split(","):
        value = arg.strip()
        terms.append({"kind": "variable" if value.startswith("$") else "symbol", "value": value})
    return {"predicate": predicate, "arguments": terms, "negated": bool(sign)}


def expand(obj: dict, request: TranslateRequest, facts: int) -> dict:
    """Reconstruct provenance from input slots, regardless of JSON key order."""
    keys = _keys(request, facts)
    if set(obj) != {*keys, "Q"} or not all(isinstance(v, str) for v in obj.values()):
        raise ValueError("expected exactly the input slots with string values")
    statements = []
    for index, key in enumerate(keys):
        if index < facts:
            statement = {"kind": "fact", "atom": _atom(obj[key])}
        else:
            if obj[key].count("->") != 1:
                raise ValueError(f"{key} requires conditions -> conclusion")
            body, head = obj[key].split("->")
            statement = {
                "kind": "rule",
                "premises": [_atom(item) for item in body.split("&")],
                "conclusions": [_atom(head)],
            }
        statements.append({**statement, "source_sentence_indexes": [index]})
    return {"statements": statements, "queries": [{"atom": _atom(obj["Q"]), "source_query_index": 0}]}
