import hashlib
import json

import pytest

from nl2pettachainer.benchmarks.evaluation.inputs import align
from nl2pettachainer.benchmarks.evaluation.metrics import score


def test_hand_calculated_metrics():
    m = score(["True", "True", "False", "Unknown"], ["True", None, "True", "Unknown"])
    assert (m["correct"], m["incorrect"], m["null"], m["wrong_label"]) == (2, 2, 1, 1)
    assert m["accuracy"] == 0.5 and m["coverage"] == 0.75
    assert m["conditional_accuracy"] == pytest.approx(2/3)
    assert m["majority_labels"] == ["True"] and m["majority_accuracy"] == 0.5
    assert m["confusion"]["True"] == {"True": 1, "False": 0, "Unknown": 0, "null": 1}
    assert m["classes"]["True"] == {
        "support": 2, "predicted": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5,
    }
    assert m["classes"]["False"]["precision"] is None
    assert m["classes"]["False"]["f1"] == 0 and m["macro_f1"] == 0.5


def test_empty_and_all_null():
    assert score([], [])["accuracy"] is None and score([], [])["macro_f1"] is None
    m = score(["True", "False"], [None, None])
    assert m["accuracy"] == m["coverage"] == m["macro_f1"] == 0
    assert m["conditional_accuracy"] is None and m["classes"]["Unknown"]["recall"] is None
    assert m["majority_labels"] == ["True", "False"]
    with pytest.raises(ValueError):
        score(["True"], [])


def test_alignment_and_explicit_mode(runs):
    pair = runs.read()
    assert not pair.incomplete and pair.synthetic
    assert [x.id for x in pair.examples] == [r.example_id for r in pair.augmented.rows]
    with pytest.raises(ValueError, match="synthetic"):
        align(*runs.args)


@pytest.mark.parametrize("field,value", [
    ("example_id", "unseen"), ("seed", 0), ("synthetic", False),
    ("predicted_label", "False"), ("status", "other"), ("config_sha256", "invalid"),
])
def test_malformed_row(runs, field, value):
    lines = runs.bare.read_text().splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), field: value})
    runs.bare.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        runs.read()


@pytest.mark.parametrize("case", ["duplicate", "order", "unequal", "torn"])
def test_no_salvage(runs, case):
    lines = runs.bare.read_bytes().splitlines(keepends=True)
    content = {
        "duplicate": lines[0] * 2, "order": b"".join(reversed(lines)),
        "unequal": lines[0], "torn": lines[0] + b'{"seed":',
    }[case]
    runs.bare.write_bytes(content)
    with pytest.raises(ValueError):
        runs.read(partial=True)
    assert runs.bare.read_bytes() == content


def test_incomplete_requires_opt_in(runs):
    for path in (runs.bare, runs.aug):
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="missing"):
        runs.read()
    pair = runs.read(partial=True)
    assert len(pair.examples) == 1 and pair.manifest_size == 3 and pair.incomplete


@pytest.mark.parametrize("case", ["manifest", "source", "inputs", "journal", "decision"])
def test_integrity(runs, case):
    if case == "decision":
        runs.aug.write_text(runs.aug.read_text().replace("bounded_unknown", "deductive"))
    else:
        path = {
            "manifest": runs.args[1], "source": runs.root / "OWA/depth-5/meta-dev.jsonl",
            "inputs": runs.args[1].with_name("inputs.jsonl"), "journal": runs.root / "aug/calls/42.json",
        }[case]
        path.write_bytes(path.read_bytes() + (b"{}" if case == "journal" else b" "))
    with pytest.raises(ValueError):
        runs.read()


@pytest.mark.parametrize("key", ["temperature", "repository_revision", "benchmark_code_sha256"])
def test_reject_incompatible_even_with_updated_fingerprint(runs, key):
    path = runs.bare.with_name("run.json")
    meta = json.loads(path.read_text())
    config = meta["config"]
    if key == "temperature":
        config["generation"][key] = 0.6
    else:
        config[key] = "a" * len(config[key])
    path.write_text(json.dumps(meta))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    runs.bare.write_text("".join(
        json.dumps({**json.loads(line), "config_sha256": digest}) + "\n"
        for line in runs.bare.read_text().splitlines()
    ))
    with pytest.raises(ValueError, match="incompatible"):
        runs.read()


def test_complete_failure_counts_as_incorrect(runs):
    lines = runs.bare.read_text().splitlines()
    first = json.loads(lines[0])
    first["inference"] = {"seconds": 1, "error": {"type": "RuntimeError", "message": "offline"}}
    first.update(status="backend_error", predicted_label=None)
    lines[0] = json.dumps(first)
    runs.bare.write_text("\n".join(lines) + "\n")
    pair = runs.read()
    assert not pair.incomplete and pair.baseline.rows[0].predicted_label is None
    result = score([e.label for e in pair.examples], [r.predicted_label for r in pair.baseline.rows])
    assert result["n"] == 3 and result["null"] == 1 and result["incorrect"] >= 1


def test_synthetic_backend_cannot_be_relabelled_by_mode(runs):
    path = runs.bare.with_name("run.json")
    meta = json.loads(path.read_text())
    meta["config"]["synthetic"] = False
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="research backend"):
        align(*runs.args)


def test_real_runtime_requires_matching_model_and_device(runs):
    # Simulate the real-provider metadata format only, without any real provider or file export.
    from nl2pettachainer.benchmarks.evaluation.inputs import Config, _provider

    base = json.loads(runs.bare.with_name("run.json").read_text())["config"]
    revision = "a" * 40
    base.update(backend="transformers", synthetic=False, model={
        "model": "org/example", "revision": revision, "thinking": False,
        "precision": "float16", "device": "balanced",
    })
    config = Config.model_validate(base)
    runtime = {
        "torch": "test", "transformers": "test", "accelerate": "test", "cuda": "test",
        "device_map": {"a": "0", "b": "1"}, "gpus": [{"index": 0}, {"index": 1}],
        "template_sha256": "b" * 64, "eos_ids": [1], "resolved_revision": revision,
    }
    _provider(config, runtime)
    with pytest.raises(ValueError, match="revision"):
        _provider(config, {**runtime, "resolved_revision": "c" * 40})
    with pytest.raises(ValueError, match="thinking"):
        _provider(Config.model_validate({
            **base, "model": {**base["model"], "thinking": True},
        }), runtime)


def test_reject_partial_outside_development(runs, monkeypatch):
    from dataclasses import replace

    from nl2pettachainer.benchmarks.evaluation import inputs
    from nl2pettachainer.benchmarks.proofwriter import Source

    examples = [replace(e, source=Source("test")) for e in runs.read().examples]
    monkeypatch.setattr(inputs, "load_manifest", lambda *a: examples)
    for path in (runs.bare, runs.aug):
        first = path.read_text().splitlines()[0]
        path.write_text(first.replace("/dev/", "/test/") + "\n")
    with pytest.raises(ValueError, match="only dev"):
        runs.read(partial=True)


def test_malformed_trace_timing(runs):
    lines = runs.aug.read_text().splitlines()
    row = json.loads(lines[0])
    row["native"]["reasoning_seconds"] = 500
    lines[0] = json.dumps(row)
    runs.aug.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="timing"):
        runs.read()
