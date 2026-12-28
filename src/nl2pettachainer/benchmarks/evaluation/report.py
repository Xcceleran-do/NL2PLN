"""Publish a complete offline evaluation to a fresh directory."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .diagnostics import costs, measurements, outcomes, replay
from .groups import annotations, breakdowns
from .inputs import Pair, align
from .metrics import score
from .paired import compare


def _summary(meta: dict, metrics: dict, comparison: dict, costs_by_run: dict, sensitivity: dict) -> str:
    def percent(value):
        return "unavailable" if value is None else f"{100 * value:.2f}%"

    lines = [
        f"# {meta['mode']}", "",
        f"Evaluated {meta['evaluated']} of {meta['manifest_size']} ordered questions "
        f"from {comparison['theory_clusters']} theories. Policy `{meta['policy']}`.", "",
        "| Pipeline | Correct | Incorrect | Null | Accuracy | Coverage | Conditional accuracy | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in metrics.items():
        lines.append(
            f"| {name} | {m['correct']} | {m['incorrect']} | {m['null']} | {percent(m['accuracy'])} "
            f"| {percent(m['coverage'])} | {percent(m['conditional_accuracy'])} | {percent(m['macro_f1'])} |"
        )
    lines += [
        "", "Null predictions count as incorrect. The observed majority share is "
        f"{percent(metrics['baseline']['majority_accuracy'])}.",
        "", "## Paired comparison", "",
        f"Augmented minus baseline is {comparison['improvement_pp']:+.2f} percentage points. "
        f"Relative error reduction is {percent(comparison['relative_error_reduction'])}.",
        f"Both correct {comparison['both_correct']}, both incorrect {comparison['both_incorrect']}, "
        f"baseline only {comparison['baseline_only']}, augmented only {comparison['augmented_only']}.",
    ]
    if comparison["test"]:
        low, high = comparison["ci95_pp"]
        lines += [
            f"The paired theory bootstrap 95% interval is [{low:.2f}, {high:.2f}] points. "
            f"The two-sided theory sign-flip p-value is {comparison['test']['p_two_sided']:.6g}.",
            "Inference assumes independent theories and the test requires within-theory condition "
            "exchangeability under the null. Few clusters can give unreliable intervals.",
        ]
    else:
        lines.append(comparison["limitation"])
    if meta["incomplete"] or meta["synthetic"]:
        lines += ["", "**Validation only. Do not interpret these figures as research evidence.**"]
    lines += [
        "", "## Policy sensitivity", "",
        f"Replayed {sensitivity['replayed']} rows under `{sensitivity['policy']}`. "
        f"{sensitivity['unavailable']} lacked complete native evidence and retain null outcomes. "
        f"Alternative accuracy is {percent(sensitivity['metrics']['accuracy'])} "
        f"with {percent(sensitivity['metrics']['coverage'])} coverage.",
        "Bounded Unknown cannot certify search exhaustion. See sensitivity.json for paired results.",
        "", "## Recorded cost", "",
    ]
    for name, data in costs_by_run.items():
        lines.append(
            f"- {name} used a maximum of {meta['token_caps'][name]} generated tokens per call. "
            f"Initialization plus summed `{data['example_timer']}` was {data['recorded_seconds']:.4f} s."
        )
    lines += [
        "", "The baseline measures model invocation only. Augmented total includes native execution. "
        "These totals exclude unmeasured overhead and do not represent experiment wall time.",
        "", "See failures.json for status counts, costs.json for missing measurements, "
        "subgroups.csv for depth and other breakdowns, and provenance.json for run identities.",
    ]
    return "\n".join(lines) + "\n"


def _csv(path: Path, meta: dict, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["mode", *rows[0]])
        writer.writeheader()
        for row in rows:
            writer.writerow({"mode": meta["mode"], **row})


def _write(directory: Path, pair: Pair, seed: int, repetitions: int) -> None:
    runs = {"baseline": pair.baseline, "augmented": pair.augmented}
    labels = {k: [r.predicted_label for r in run.rows] for k, run in runs.items()}
    gold = [e.label for e in pair.examples]
    theories = [e.theory_id for e in pair.examples]
    policy = pair.augmented.metadata["config"]["options"]["policy"]
    other = "abstain-v1" if policy == "bounded-owa-v1" else "bounded-owa-v1"
    alternative = [replay(row, other) for row in pair.augmented.rows]
    alt_labels = [r["predicted_label"] for r in alternative]
    mode = "SYNTHETIC VALIDATION ONLY" if pair.synthetic else "Recorded model evaluation"
    mode += " / INCOMPLETE DEV PREFIX" if pair.incomplete else " / COMPLETE"
    meta = {
        "schema": 1, "mode": mode, "synthetic": pair.synthetic, "incomplete": pair.incomplete,
        "evaluated": len(gold), "manifest_size": pair.manifest_size,
        "manifest_sha256": pair.baseline.metadata["config"]["manifest_sha256"],
        "split": pair.examples[0].source.split, "subset": pair.examples[0].source.subset,
        "policy": policy, "token_caps": {
            k: v.metadata["config"]["generation"]["max_new_tokens"] for k, v in runs.items()
        },
    }

    def write(name: str, payload: dict):
        text = json.dumps({"evaluation": meta, **payload}, indent=2, sort_keys=True, allow_nan=False)
        (directory / name).write_text(text + "\n", encoding="utf-8")

    def paired(guesses):
        return compare(
            theories, [a == g for a, g in zip(labels["baseline"], gold, strict=True)],
            [b == g for b, g in zip(guesses, gold, strict=True)],
            seed=seed, repetitions=repetitions,
        )

    metrics = {k: score(gold, values) for k, values in labels.items()}
    comparison = paired(labels["augmented"])
    costs_by_run = {k: costs(v) for k, v in runs.items()}
    replayed = sum(r["replayed"] for r in alternative)
    sensitivity = {
        "policy": other, "replayed": replayed, "unavailable": len(gold) - replayed,
        "metrics": score(gold, alt_labels), "comparison": paired(alt_labels),
    }
    write("metrics.json", metrics)
    write("comparison.json", comparison)
    write("costs.json", costs_by_run)
    write("failures.json", {k: outcomes(v, gold) for k, v in runs.items()})
    write("provenance.json", {
        k: {"run": v.metadata, "predictions_sha256": v.predictions_sha256}
        for k, v in runs.items()
    })
    write("sensitivity.json", sensitivity)
    _csv(directory / "confusion.csv", meta, [
        {"pipeline": name, "gold": truth, **counts}
        for name, m in metrics.items() for truth, counts in m["confusion"].items()
    ])
    _csv(directory / "subgroups.csv", meta, [
        {"pipeline": name, **row} for name, guesses in labels.items()
        for row in breakdowns(pair.examples, guesses)
    ])
    manual = []
    with (
        (directory / "per-example-results.jsonl").open("w", encoding="utf-8") as primary,
        (directory / "alternative-policy.jsonl").open("w", encoding="utf-8") as secondary,
    ):
        for i, example in enumerate(pair.examples):
            identity = {"mode": mode, "example_id": example.id}
            result = {**identity, **annotations(example)}
            for name, run in runs.items():
                row = run.rows[i]
                result[name] = {
                    "status": row.status, "predicted_label": row.predicted_label,
                    "correct": row.predicted_label == example.label, **measurements(row),
                }
            alt = {
                **identity, "policy": other, **alternative[i], "correct": alt_labels[i] == example.label,
            }
            primary.write(json.dumps(result, allow_nan=False) + "\n")
            secondary.write(json.dumps(alt, allow_nan=False) + "\n")
            manual.append({
                "example_id": example.id, "gold": example.label,
                "baseline": labels["baseline"][i], "baseline_status": pair.baseline.rows[i].status,
                "augmented": labels["augmented"][i], "augmented_status": pair.augmented.rows[i].status,
                "review_error": not all(result[k]["correct"] for k in runs),
                "manual_category": "", "reviewer": "", "notes": "",
            })
    _csv(directory / "manual-review.csv", meta, manual)
    text = _summary(meta, metrics, comparison, costs_by_run, sensitivity)
    (directory / "report.md").write_text(text, encoding="utf-8")


def evaluate(
    root: Path, manifest: Path, baseline: Path, augmented: Path, output: Path, *,
    seed: int = 42, repetitions: int = 10_000, synthetic: bool = False, partial: bool = False,
) -> Path:
    """Verify before writing. Publish the directory only after all reports succeed."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a fresh evaluation directory: {output}")
    for source in (root, manifest.parent, baseline, augmented):
        if output.resolve().is_relative_to(source.resolve()):
            raise ValueError("evaluation output must be outside input directories")
    pair = align(root, manifest, baseline, augmented, synthetic=synthetic, partial=partial)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        _write(Path(temp), pair, seed, repetitions)
        Path(temp).rename(output)
    return output / "report.md"
