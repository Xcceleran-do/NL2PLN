"""Rebuild M7 proof-structure aggregates from a private, completed evaluation."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

TEST_SHA256 = "c09fad796aaf546d6fcbfc77ecf91f935ffed3c936c2b0e96f4aa57211fad842"
MANIFEST_SHA256 = "5a8e8eb796b82292fe767068c1d9c7243510fec324aa775d42e1edddfe26b530"
VERBS = {s[:-1]: s for s in ("visits", "needs", "likes", "eats", "chases", "sees")}


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def reuse(question, depth):
    if depth is None:
        return "unknown"

    def repeated(proof):
        facts = re.findall(r"triple[0-9]+", proof)
        if not facts:
            raise ValueError("Successful proof without fact IDs")
        return len(facts) != len(set(facts))

    flags = [repeated(p["representation"]) for p in question["proofsWithIntermediates"]]
    alternative = [repeated(p) for p in question["proofs"].split("OR")]
    if not flags or sorted(flags) != sorted(alternative):
        raise ValueError("Inconsistent reference proof annotations")
    return "all" if all(flags) else "some" if any(flags) else "none"


def reference(raw):
    def term(value):
        if value in ("someone", "something"):
            return "$x"
        return value.lower().replace(" ", "_")

    parts = []
    for subject, verb, obj, sign in re.findall(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([-+~])"\)', raw):
        args = (term(subject),) if verb == "is" else (term(subject), term(obj))
        parts.append((sign != "+", obj if verb == "is" else verb, args))
    if not parts or ("->" in raw) != (len(parts) > 1):
        raise ValueError("Unrecognized reference expression")
    return sorted(parts[:-1]), parts[-1]


def matches(theory, question, draft):
    """The original structural screen checks every source slot, including unused rules."""
    aliases = defaultdict(set)

    def expression(statement):
        variables = {}

        def atom(value):
            raw = value["predicate"]
            args = []
            for arg in value["arguments"]:
                name = arg["value"]
                if arg["kind"] == "variable":
                    name = variables.setdefault(name, "$x" if not variables else f"$v{len(variables)}")
                args.append(name)
            pred = raw.removeprefix("is_") if len(args) == 1 else VERBS.get(raw, raw)
            aliases[pred, len(args)].add(raw)
            return value["negated"], pred, tuple(args)

        if statement.get("kind") == "rule":
            head, = statement["conclusions"]
            return sorted(map(atom, statement["premises"])), atom(head)
        return [], atom(statement["atom"])

    source = [*theory["triples"].values(), *theory["rules"].values(), question]
    generated = [*draft["statements"], *draft["queries"]]
    equal = all(reference(s["representation"]) == expression(g)
                for s, g in zip(source, generated, strict=True))
    return equal and all(len(names) == 1 for names in aliases.values())


def summarize(source, checkpoint, evaluation):
    if hashlib.sha256(source.read_bytes()).hexdigest() != TEST_SHA256:
        raise ValueError("Expected the original OWA depth-5 test file")
    metrics = json.loads((evaluation / "metrics.json").read_text())["evaluation"]
    if (metrics["manifest_sha256"] != MANIFEST_SHA256 or metrics["synthetic"]
            or metrics["incomplete"] or metrics["policy"] != "bounded-owa-v2"):
        raise ValueError("Expected a complete real M7 evaluation")
    scores = list(records(evaluation / "per-example-results.jsonl"))
    predictions = records(checkpoint / "augmented/predictions.jsonl")
    ids = {e["theory_id"] for e in scores}
    if len({e["example_id"] for e in scores}) != 1000 or len(ids) != 614:
        raise ValueError("Unexpected sample size")
    theories = {t["id"]: t for t in records(source) if t["id"] in ids}
    groups = defaultdict(list)
    for score, pred in zip(scores, predictions, strict=True):
        if (score["example_id"] != pred["example_id"] or score["augmented"]["status"] != pred["status"]
                or score["augmented"]["predicted_label"] != pred["predicted_label"]):
            raise ValueError("Prediction and score mismatch")
        theory = theories[score["theory_id"]]
        q = theory["questions"][pred["example_id"].split("/")[-1]]
        if str(q["answer"]) != score["gold"]:
            raise ValueError("Source and score mismatch")
        depth = score["proof_depth"]
        tag = reuse(q, depth)
        draft = pred["translation"]["draft"]
        ok = bool(draft) and matches(theory, q, draft)
        native = bool(pred["native"] and not pred["native"]["error"])
        correct = score["augmented"]["correct"]
        row = dict(bare_correct=score["baseline"]["correct"], aug_correct=correct,
                   valid=bool(draft), native=native, bounded_unknown=False,
                   non_deductive=False, deductive=False, formalization_error=False,
                   clean=ok, clean_correct=ok and correct)
        if pred["status"] not in ("bounded_unknown", "non_deductive", "deductive", "formalization_error"):
            raise ValueError("Additional failure category requires separate reporting")
        row[pred["status"]] = True
        groups[tag].append((score["theory_id"], depth, row))
    groups["any_disjoint"] = groups["none"] + groups["some"]
    for tag in ("none", "some", "all", "unknown", "any_disjoint"):
        for level in ("total", *range(6)):
            subset = [(t, r) for t, d, r in groups[tag] if level == "total" or d == level]
            if subset:
                yield dict(reuse=tag, depth=level, n=len(subset), theories=len({t for t, _ in subset}),
                           **{k: sum(r[k] for _, r in subset) for k in subset[0][1]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "evaluation", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = list(summarize(args.source, args.checkpoint, args.evaluation))
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
