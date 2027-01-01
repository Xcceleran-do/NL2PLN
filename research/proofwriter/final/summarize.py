"""Rebuild M7 proof-structure aggregates from a private, completed evaluation."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Audit:
    mismatch_slots: tuple[str, ...]
    inconsistent_naming: bool

    @property
    def clean(self):
        return not self.mismatch_slots and not self.inconsistent_naming


def audit_draft(theory, question, draft) -> Audit:
    """Visit every slot so a mismatch never hides aliases in later expressions."""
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

    source = {f"F{i}": fact for i, fact in enumerate(theory["triples"].values(), 1)}
    source.update({f"R{i}": rule for i, rule in enumerate(theory["rules"].values(), 1)})
    query, = draft["queries"]
    source["Q"] = question
    differences = []
    for (slot, original), generated in zip(source.items(), [*draft["statements"], query], strict=True):
        if reference(original["representation"]) != expression(generated):
            differences.append(slot)
    return Audit(tuple(differences), any(len(names) > 1 for names in aliases.values()))


def audit_counts(audits):
    valid = [a for a in audits if a is not None]
    slots = Counter(slot[0] for a in valid for slot in a.mismatch_slots)
    return dict(
        valid=len(valid), invalid=len(audits) - len(valid),
        clean=sum(a.clean for a in valid),
        rows_with_slot_differences=sum(bool(a.mismatch_slots) for a in valid),
        rows_with_inconsistent_naming=sum(a.inconsistent_naming for a in valid),
        rows_with_both=sum(a.inconsistent_naming for a in valid if a.mismatch_slots),
        differing_slots=dict(facts=slots["F"], rules=slots["R"], queries=slots["Q"]),
    )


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
    audits = []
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
        audit = audit_draft(theory, q, draft) if draft else None
        audits.append(audit)
        ok = audit is not None and audit.clean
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
    return list(group_rows(groups)), audit_counts(audits)


def group_rows(groups):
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
    rows, counts = summarize(args.source, args.checkpoint, args.evaluation)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(counts, sort_keys=True))
