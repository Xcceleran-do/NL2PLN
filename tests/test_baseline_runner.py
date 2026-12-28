import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nl2pettachainer.benchmarks.baseline.__main__ import main
from nl2pettachainer.benchmarks.baseline.runner import run
from nl2pettachainer.benchmarks.inference import Completion, FakeBackend, Generation
from nl2pettachainer.benchmarks.proofwriter import Source
from nl2pettachainer.benchmarks.sampling import Sampling, export_sample


@pytest.fixture
def sample(tmp_path):
    source = Source("dev")
    path = tmp_path / source.path
    path.parent.mkdir(parents=True)
    theory = {
        "id": "hidden-theory", "theory": "A sees B.", "NFact": 1, "NRule": 0, "maxD": 9,
        "triples": {"triple1": {"text": "A sees B.", "representation": "hidden-logic"}},
        "rules": {}, "proofDetails": [{"text": "hidden-conclusion"}],
        "questions": {
            f"Q{i}": {
                "question": f"A sees item {i}.", "answer": label, "QDep": 4,
                "representation": "hidden-logic", "proofs": "hidden-proof", "strategy": "hidden",
            }
            for i, label in enumerate([True, False, "Unknown"], 1)
        },
    }
    path.write_text(json.dumps(theory) + "\n")
    prepared = tmp_path / "prepared"
    data = export_sample(tmp_path, source, Sampling(size=3), prepared)
    out = tmp_path / "out"
    return SimpleNamespace(
        root=tmp_path, manifest=prepared / "manifest.json", out=out, ids=data["ids"],
        log=out / "predictions.jsonl", metadata=out / "run.json", source=path,
    )


def execute(sample, backend, generation=Generation(), **kwargs):
    return run(sample.root, sample.manifest, sample.out, backend, generation, **kwargs)


def read_rows(sample):
    return [json.loads(line) for line in sample.log.read_text().splitlines()]


def test_order_isolation_accounting_and_invalid_answers(sample):
    backend = FakeBackend()
    backend.generate = Mock(side_effect=[
        Completion(raw=text, finish_reason="eos", input_tokens=25, output_tokens=3)
        for text in ("True", "False because...", "<think>hidden</think>True")
    ])
    assert execute(sample, backend) == 3
    rows = read_rows(sample)
    assert [r["example_id"] for r in rows] == sample.ids
    assert [r["predicted_label"] for r in rows] == ["True", None, None]
    assert [r["status"] for r in rows] == ["ok", "invalid", "thinking"]
    assert all(r["attempts"] == 1 and r["synthetic"] for r in rows)
    assert rows[1]["inference"]["completion"]["raw"] == "False because..."
    assert rows[0]["inference"]["seconds"] >= 0
    assert rows[0]["inference"]["completion"]["input_tokens"] == 25
    assert rows[0]["inference"]["completion"]["output_tokens"] == 3
    assert backend.generate.call_count == 3
    for i, call in enumerate(backend.generate.call_args_list):
        chat, settings = call.args
        assert settings.seed == 42 + i
        assert "hidden" not in str(call)
        assert chat.user == f"Premises\nA sees B.\n\nProposition\nA sees item {sample.ids[i][-1]}."
    assert "hidden-proof" not in sample.log.read_text()
    assert all("label" not in row and "answer" not in row for row in rows)
    metadata = json.loads(sample.metadata.read_text())
    config = metadata["config"]
    assert config["model"]["thinking"] is False and config["synthetic"]
    assert config["prompt_version"] == "owa-v1" and len(config["prompt_sha256"]) == 64
    assert len(config["manifest_sha256"]) == 64 and config["repository_revision"]
    assert metadata["sessions"][0]["initialization_seconds"] >= 0


def test_interrupt_flush_and_resume_without_repeating_persisted_rows(sample):
    backend = FakeBackend()
    backend.generate = Mock(side_effect=[
        Completion(raw="bad", finish_reason="stop"), KeyboardInterrupt(),
    ])
    with pytest.raises(KeyboardInterrupt):
        execute(sample, backend)
    before = sample.log.read_bytes()
    assert read_rows(sample)[0]["status"] == "invalid"
    assert execute(sample, FakeBackend(), resume=True) == 3
    assert sample.log.read_bytes().startswith(before)
    assert [row["seed"] for row in read_rows(sample)] == [42, 43, 44]
    inactive = FakeBackend()
    inactive.initialize = Mock()
    assert execute(sample, inactive, resume=True) == 3
    inactive.initialize.assert_not_called()


@pytest.mark.parametrize("tail", [b'{"partial":', b'{"text":"\xc3', b""])
def test_resume_after_partial_write_or_missing_newline(sample, tail):
    execute(sample, FakeBackend(), limit=1)
    previous = sample.log.read_bytes()
    sample.log.write_bytes(previous + tail if tail else previous.rstrip())
    execute(sample, FakeBackend(), resume=True)
    assert [row["example_id"] for row in read_rows(sample)] == sample.ids
    if tail:
        assert next(sample.out.glob("predictions.1.*.partial")).read_bytes() == tail


@pytest.mark.parametrize("problem", ["duplicate", "order", "invalid", "config", "label"])
def test_resume_rejects_corrupt_history(sample, problem):
    execute(sample, FakeBackend(), limit=2)
    rows = read_rows(sample)
    if problem == "duplicate":
        rows[1] = rows[0]
    elif problem == "order":
        rows.reverse()
    elif problem == "config":
        rows[0]["config_sha256"] = "wrong"
    elif problem == "label":
        rows[0]["predicted_label"] = "True"
    sample.log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if problem == "invalid":
        with sample.log.open("a") as stream:
            stream.write("{broken\n")
    before = sample.log.read_bytes()
    with pytest.raises(ValueError):
        execute(sample, FakeBackend(), resume=True)
    assert sample.log.read_bytes() == before


def test_no_overwrite_and_resume_configuration_checks(sample):
    execute(sample, FakeBackend(), limit=1)
    with pytest.raises(FileExistsError):
        execute(sample, FakeBackend())
    with pytest.raises(ValueError, match="configuration mismatch"):
        execute(sample, FakeBackend(), Generation(seed=3), resume=True)
    other = FakeBackend()
    other.initialize = Mock(return_value={"hardware": "different"})
    with pytest.raises(RuntimeError, match="runtime"):
        execute(sample, other, resume=True)
    sample.manifest.write_text(sample.manifest.read_text() + " ")
    with pytest.raises(ValueError, match="configuration mismatch"):
        execute(sample, FakeBackend(), resume=True)


def test_manifest_source_checked_before_initialization(sample):
    sample.source.write_text("{}")
    backend = FakeBackend()
    backend.initialize = Mock()
    with pytest.raises(ValueError, match="checksum"):
        execute(sample, backend)
    backend.initialize.assert_not_called()
    assert not sample.out.exists()


def test_initialization_error_is_explicit_and_resumable(sample):
    backend = FakeBackend()
    backend.initialize = Mock(side_effect=RuntimeError("missing runtime"))
    with pytest.raises(RuntimeError, match="initialization failed"):
        execute(sample, backend)
    session = json.loads(sample.metadata.read_text())["sessions"][0]
    assert session["error"]["type"] == "RuntimeError"
    assert not read_rows(sample)
    assert execute(sample, FakeBackend(), resume=True) == 3


def test_generation_error_is_saved_once_before_stopping(sample):
    backend = FakeBackend()
    backend.generate = Mock(side_effect=RuntimeError("failed"))
    with pytest.raises(RuntimeError, match="backend error saved"):
        execute(sample, backend)
    row, = read_rows(sample)
    assert row["status"] == "backend_error" and row["predicted_label"] is None
    assert row["inference"]["error"]["message"] == "failed"
    assert backend.generate.call_count == 1
    execute(sample, FakeBackend(), resume=True)
    assert read_rows(sample)[0] == row


def test_cli_requires_explicit_provider_and_never_substitutes_fake(sample, monkeypatch, capsys):
    args = [
        "baseline", "--root", str(sample.root), "--manifest", str(sample.manifest),
        "--out", str(sample.out), "--limit", "1",
    ]
    for extra in ([], ["--backend", "transformers"], ["--backend", "fake", "--model", "other"]):
        monkeypatch.setattr(sys, "argv", args + extra)
        with pytest.raises(SystemExit):
            main()
        assert not sample.out.exists()
    monkeypatch.setattr(sys, "argv", args + ["--backend", "fake"])
    main()
    assert "SYNTHETIC VALIDATION ONLY" in capsys.readouterr().out
    assert len(read_rows(sample)) == 1


def test_thinking_cannot_be_enabled_in_baseline(sample):
    backend = FakeBackend()
    backend.config = SimpleNamespace(thinking=True)
    with pytest.raises(ValueError, match="thinking disabled"):
        execute(sample, backend)
    assert not sample.out.exists()


def test_conflicting_limits_rejected(sample):
    for limit in (0, 4):
        with pytest.raises(ValueError, match="limit"):
            execute(sample, FakeBackend(), limit=limit)
    execute(sample, FakeBackend(), limit=2)
    with pytest.raises(ValueError, match="limit"):
        execute(sample, FakeBackend(), resume=True, limit=1)
