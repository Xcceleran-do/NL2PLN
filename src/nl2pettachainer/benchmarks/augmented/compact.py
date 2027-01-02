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


VERSION_V2 = "compact-signed-v2"
SYSTEM_V2 = """Translate each input sentence into logic. Return only a flat JSON object with the
same keys and one string per key. No Markdown, explanations, answers or inferred facts.
F keys are ground facts. Q is the ground proposition to check even if unsupported.
R keys are rules. Join every condition with & and use -> before one conclusion.
Use unary properties like blue(jo) and binary relations in subject,object order.
For explicit negation prefix ! to the predicate. Keep the arguments in the same order.
Use consistent lowercase names and arity. Join words of an entity with underscores.
Each named individual stays a constant everywhere, including inside quantified rules.
Use $x for a universally quantified individual and repeat $x only for that same
individual. Keep other subjects distinct. Bind every conclusion variable in a condition.

Example input:
{"F1":"Jo does not follow the red fox.","R1":"If someone follows Jo and Jo helps the red fox then they do not trust Jo.","Q":"Jo helps the red fox."}
Example output:
{"F1":"!follows(jo,red_fox)","R1":"follows($x,jo) & helps(jo,red_fox) -> !trusts($x,jo)","Q":"helps(jo,red_fox)"}"""
PROMPTS = {VERSION: SYSTEM, VERSION_V2: SYSTEM_V2}


def _keys(request: TranslateRequest, facts: int) -> list[str]:
    if not 0 <= facts <= len(request.sentences) or len(request.queries) != 1:
        raise ValueError("expected a fact/rule partition and one query")
    return [f"F{i+1}" if i < facts else f"R{i-facts+1}" for i in range(len(request.sentences))]


def format_chat(request: TranslateRequest, facts: int, version: str = VERSION) -> Chat:
    items = dict(zip(_keys(request, facts), request.sentences, strict=True))
    items["Q"] = request.queries[0]
    return Chat(PROMPTS[version], json.dumps(items, ensure_ascii=False, separators=(",", ":")))


def _constant(value: str, originals: dict[str, str]) -> str:
    # Never rewrite a variable or interpret text as an expression. Pydantic
    # checks the resulting symbol, including its production length bound.
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*(?: +[A-Za-z0-9_-]+)*", value):
        raise ValueError(f"invalid entity identifier: {value[:100]!r}")
    symbol = re.sub(" +", "_", value)
    previous = originals.setdefault(symbol, value)
    if previous != value:
        raise ValueError(f"entity collision: {previous!r} and {value!r} map to {symbol!r}")
    return symbol


def _atom(text: str, originals: dict[str, str] | None) -> dict:
    # The production term models validate identifier spelling and length.
    match = re.fullmatch(r"(!?)([A-Za-z_][A-Za-z0-9_-]*)\s*\(([^()]*)\)", text.strip())
    if not match:
        raise ValueError(f"invalid compact atom: {text[:100]!r}")
    sign, predicate, arguments = match.groups()
    terms = []
    for arg in arguments.split(","):
        value = arg.strip()
        variable = value.startswith("$")
        if originals is not None and not variable:
            value = _constant(value, originals)
        terms.append({"kind": "variable" if variable else "symbol", "value": value})
    return {"predicate": predicate, "arguments": terms, "negated": bool(sign)}


def expand(obj: dict, request: TranslateRequest, facts: int, version: str = VERSION) -> dict:
    """Reconstruct provenance from input slots, regardless of JSON key order."""
    if version not in PROMPTS:
        raise ValueError("unsupported compact version")
    originals = {} if version == VERSION_V2 else None
    keys = _keys(request, facts)
    if set(obj) != {*keys, "Q"} or not all(isinstance(v, str) for v in obj.values()):
        raise ValueError("expected exactly the input slots with string values")
    statements = []
    for index, key in enumerate(keys):
        if index < facts:
            statement = {"kind": "fact", "atom": _atom(obj[key], originals)}
        else:
            if obj[key].count("->") != 1:
                raise ValueError(f"{key} requires conditions -> conclusion")
            body, head = obj[key].split("->")
            statement = {
                "kind": "rule",
                "premises": [_atom(item, originals) for item in body.split("&")],
                "conclusions": [_atom(head, originals)],
            }
        statements.append({**statement, "source_sentence_indexes": [index]})
    return {"statements": statements, "queries": [{"atom": _atom(obj["Q"], originals), "source_query_index": 0}]}
