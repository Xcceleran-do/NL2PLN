import csv
import json
import sys

import pytest

from nl2pettachainer.benchmarks.augmented import runner
from nl2pettachainer.benchmarks.evaluation.__main__ import main
from nl2pettachainer.benchmarks.evaluation.report import evaluate
from nl2pettachainer.benchmarks.inference import FakeBackend


def test_cli_offline_artifacts_and_no_overwrite(runs, tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("evaluation invoked a provider or native runtime")
    monkeypatch.setattr(runner, "reason", forbidden)
    monkeypatch.setattr(runner, "invoke", forbidden)
    monkeypatch.setattr(runner, "native_metadata", forbidden)
    monkeypatch.setattr(FakeBackend, "generate", forbidden)
    out = tmp_path / "report"
    args = ["evaluate", "--out", str(out), "--seed", "5", "--repetitions", "20"]
    for key, path in zip(("root", "manifest", "baseline", "augmented"), runs.args):
        args.extend(["--" + key, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        main()
    assert not out.exists()
    before = {p: p.read_bytes() for p in runs.root.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", args + ["--synthetic"])
    main()
    assert "SYNTHETIC VALIDATION ONLY" in capsys.readouterr().out
    assert all(p.read_bytes() == content for p, content in before.items())
    assert {p.name for p in out.iterdir()} == {
        "report.md", "metrics.json", "comparison.json", "costs.json", "failures.json",
        "provenance.json", "sensitivity.json", "per-example-results.jsonl",
        "alternative-policy.jsonl", "confusion.csv", "subgroups.csv", "manual-review.csv",
    }
    for p in out.iterdir():
        text = p.read_text()
        assert "SYNTHETIC VALIDATION ONLY" in text
        assert "hidden-logic" not in text and "hidden-proof" not in text
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["evaluation"]["synthetic"] and not metrics["evaluation"]["incomplete"]
    assert metrics["baseline"]["accuracy"] == pytest.approx(1/3)
    assert metrics["augmented"]["coverage"] == 1
    assert json.loads((out / "comparison.json").read_text())["seed"] == 5
    alt = json.loads((out / "sensitivity.json").read_text())
    assert alt["policy"] == "abstain-v1" and alt["metrics"]["null"] == 3
    assert alt["replayed"] == 3
    with (out / "manual-review.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and all(not r["manual_category"] for r in rows)
    assert sum(r["review_error"] == "True" for r in rows) == 2
    with pytest.raises(FileExistsError):
        evaluate(*runs.args, out, synthetic=True)


def test_partial_output_marked_and_failed_publish_leaves_no_report(runs, tmp_path):
    for path in (runs.bare, runs.aug):
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    out = tmp_path / "report"
    with pytest.raises(ValueError, match="repetitions"):
        evaluate(*runs.args, out, partial=True, synthetic=True, repetitions=0)
    assert not out.exists()
    evaluate(*runs.args, out, partial=True, synthetic=True)
    for p in out.iterdir():
        assert "INCOMPLETE DEV PREFIX" in p.read_text()
    info = json.loads((out / "metrics.json").read_text())["evaluation"]
    assert info["evaluated"] == 1 and info["manifest_size"] == 3


def test_no_generated_outputs_inside_inputs(runs):
    with pytest.raises(ValueError, match="outside"):
        evaluate(*runs.args, runs.root / "report", synthetic=True)
