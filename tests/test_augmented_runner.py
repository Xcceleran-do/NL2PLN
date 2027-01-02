"""Synthetic validation only. No prediction here is a research result."""

import json
from unittest.mock import Mock

import pytest

from nl2pettachainer.benchmarks.augmented import runner
from nl2pettachainer.benchmarks.augmented.native import Search, Trace
from nl2pettachainer.benchmarks.augmented.runner import AugmentedPrediction, Options
from nl2pettachainer.benchmarks.inference import Completion, ExecutionError, FakeBackend, Generation
from nl2pettachainer.benchmarks.proofwriter import Source
from nl2pettachainer.benchmarks.sampling import Sampling, export_sample


def response(predicate="Sees"):
    atom = {"predicate": predicate, "arguments": [
        {"kind": "symbol", "value": "Ada"}, {"kind": "symbol", "value": "Bob"},
    ]}
    draft = {
        "statements": [{"kind": "fact", "atom": atom, "source_sentence_indexes": [0]}],
        "queries": [{"source_query_index": 0, "atom": dict(atom, negated=True)}],
    }
    return Completion(
        raw=json.dumps({"draft": draft}), finish_reason="eos", input_tokens=120, output_tokens=80,
    )


@pytest.fixture
def sample(tmp_path):
    source = Source("dev")
    path = tmp_path / source.path
    path.parent.mkdir(parents=True)
    theory = {
        "id": "hidden-theory", "theory": "Ada sees Bob.", "NFact": 1, "NRule": 0, "maxD": 0,
        "triples": {"triple1": {"text": "Ada sees Bob.", "representation": "hidden-logic"}},
        "rules": {}, "proofDetails": [{"text": "hidden-conclusion"}],
        "questions": {
            f"Q{i}": {
                "question": "Ada does not see Bob.", "answer": False, "QDep": 0,
                "representation": "hidden-logic", "proofs": "hidden-proof", "strategy": "hidden",
            }
            for i in range(1, 4)
        },
    }
    path.write_text(json.dumps(theory) + "\n")
    return export_sample(tmp_path, source, Sampling(size=3), tmp_path / "prepared")


def execute(root, backend, **kwargs):
    return runner.run(
        root, root / "prepared/manifest.json", root / "out", backend,
        Generation(max_new_tokens=4096), **kwargs,
    )


def rows(root):
    return [
        AugmentedPrediction.model_validate_json(line)
        for line in (root / "out/predictions.jsonl").read_text().splitlines()
    ]


def test_end_to_end_native_and_gold_isolation(tmp_path, sample):
    for package in ("janus_swi", "petta", "pettachainer"):
        pytest.importorskip(package, reason="install the native PLN runtime")
    backend = FakeBackend()
    backend.generate = Mock(return_value=response())
    assert execute(tmp_path, backend, limit=1) == 1
    row, = rows(tmp_path)
    assert row.synthetic and row.example_id == sample["ids"][0]
    assert row.predicted_label == "False" and row.status == "deductive"
    assert row.model_calls == backend.generate.call_count == 1 and row.retries == row.repairs == 0
    chat, settings = backend.generate.call_args.args
    assert settings.seed == 42 and settings.max_new_tokens == row.max_new_tokens == 4096
    assert "hidden" not in str(chat) and "hidden" not in row.translation.model_dump_json()
    assert "Ada does not see Bob." in chat.user
    assert row.inference.completion == response()
    assert row.formalization_seconds >= row.inference.seconds >= 0
    assert row.total_seconds >= row.native.seconds >= row.native.initialization_seconds > 0
    assert row.native.insertion_seconds > 0 and row.translation.compilation_seconds > 0
    assert [q.answers[0].strength for q in row.native.queries] == [0, 1]
    metadata = json.loads((tmp_path / "out/run.json").read_text())
    assert metadata["config"]["engine"]["logic"] == "pln"
    assert metadata["config"]["model"]["thinking"] is False
    assert metadata["config"]["generation"]["max_new_tokens"] == 4096
    assert execute(tmp_path, backend, resume=True, limit=1) == 1
    assert backend.generate.call_count == 1


@pytest.fixture
def offline(sample, monkeypatch):
    monkeypatch.setattr(runner, "native_metadata", lambda: {"logic": "mock"})
    native = Mock(return_value=Trace(seconds=0, error=ExecutionError(type="Timeout", message="slow")))
    monkeypatch.setattr(runner, "reason", native)
    return native


def test_resume_order_and_nonretryable_failures(tmp_path, sample, offline):
    backend = FakeBackend()
    backend.generate = Mock(side_effect=[
        Completion(raw="not JSON", finish_reason="stop"), response(), response("call"),
    ])
    offline.side_effect = [KeyboardInterrupt, offline.return_value]
    with pytest.raises(KeyboardInterrupt):
        execute(tmp_path, backend)
    first, = rows(tmp_path)
    assert first.status == "formalization_error" and first.translation.error
    log = tmp_path / "out/predictions.jsonl"
    with log.open("ab") as stream:
        stream.write(b'{"example_id":')
    assert execute(tmp_path, backend, resume=True) == 3
    results = rows(tmp_path)
    assert results[0] == first and [row.example_id for row in results] == sample["ids"]
    assert results[2].status == "compilation_error" and results[2].translation.draft
    assert results[1].status == "timeout" and results[1].restored_call
    assert all(row.predicted_label is None for row in results)
    assert [call.args[1].seed for call in backend.generate.call_args_list] == [42, 43, 44]
    assert offline.call_count == 2 and "hidden" not in str(offline.call_args)
    assert execute(tmp_path, backend, resume=True) == 3
    assert offline.call_count == 2
    with log.open("ab") as stream:
        stream.write(log.read_bytes().splitlines()[0] + b"\n")
    with pytest.raises(ValueError, match="duplicate"):
        execute(tmp_path, backend, resume=True)


def test_options_and_prediction_must_match(tmp_path, offline):
    backend = FakeBackend()
    backend.generate = Mock(return_value=response())
    execute(tmp_path, backend, limit=1)
    for options in (Options(policy="abstain-v1"), Options(search=Search(steps=100))):
        with pytest.raises(ValueError, match="configuration mismatch"):
            execute(tmp_path, backend, options=options, resume=True)
    path = tmp_path / "out/predictions.jsonl"
    data = json.loads(path.read_text())
    data["predicted_label"] = "Unknown"
    path.write_text(json.dumps(data) + "\n")
    with pytest.raises(ValueError, match="inconsistent"):
        execute(tmp_path, backend, resume=True)
    assert backend.generate.call_count == 1


@pytest.mark.parametrize("failure", ["native", "backend"])
def test_fail_stop_after_recording_error(tmp_path, offline, failure):
    backend = FakeBackend()
    backend.generate = Mock(return_value=response())
    if failure == "backend":
        backend.generate.side_effect = RuntimeError("unavailable")
    offline.return_value = Trace(seconds=1, error=ExecutionError(type="ValueError", message="failed"))
    with pytest.raises(RuntimeError, match=f"{failure} error saved"):
        execute(tmp_path, backend)
    row, = rows(tmp_path)
    assert row.status == f"{failure}_error" and row.predicted_label is None
    assert row.model_calls == backend.generate.call_count == 1
    assert offline.call_count == int(failure == "native")


def test_interrupted_generation_is_audited_and_never_resampled(tmp_path, offline):
    backend = FakeBackend()
    backend.generate = Mock(side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        execute(tmp_path, backend)
    assert not rows(tmp_path)
    with pytest.raises(RuntimeError, match="backend error saved"):
        execute(tmp_path, backend, resume=True)
    row, = rows(tmp_path)
    assert row.restored_call and row.inference.error.type == "KeyboardInterrupt"
    assert backend.generate.call_count == 1 and not offline.called


def test_unfinished_call_refuses_ambiguous_replay(tmp_path, offline):
    backend = FakeBackend()
    backend.generate = Mock(side_effect=SystemExit)
    with pytest.raises(SystemExit):
        execute(tmp_path, backend)
    with pytest.raises(RuntimeError, match="refusing to resample"):
        execute(tmp_path, backend, resume=True)
    assert backend.generate.call_count == 1 and not offline.called


def test_cli_shares_transformers_settings_without_loading_weights(tmp_path, monkeypatch):
    import sys
    from nl2pettachainer.benchmarks.augmented import __main__ as cli
    from nl2pettachainer.benchmarks.transformers_backend import TransformersBackend

    command = [
        "augmented", "--root", str(tmp_path), "--manifest", "unused", "--out", "unused",
        "--backend", "transformers", "--model", "org/checkpoint", "--revision", "f" * 40,
        "--device", "balanced", "--precision", "float16",
    ]
    monkeypatch.setattr(cli, "run", Mock(return_value=0))
    monkeypatch.setattr(sys, "argv", command)
    cli.main()
    backend, generation = cli.run.call_args.args[-2:]
    assert isinstance(backend, TransformersBackend)
    assert backend.config.model == "org/checkpoint" and backend.config.revision == "f" * 40
    assert backend.config.thinking is False and backend.config.device == "balanced"
    assert backend.config.precision == "float16" and generation == Generation(max_new_tokens=4096)
    monkeypatch.setattr(sys, "argv", command + ["--responses", "forbidden"])
    with pytest.raises(SystemExit):
        cli.main()
    assert cli.run.call_count == 1


def test_compact_native_replay_and_version_isolation(tmp_path, sample):
    for package in ("janus_swi", "petta", "pettachainer"):
        pytest.importorskip(package, reason="install the native PLN runtime")
    backend = FakeBackend()
    backend.generate = Mock(return_value=Completion(
        raw='{"F1":"sees(ada,bob)","Q":"!sees(ada,bob)"}', finish_reason="eos",
    ))
    version = "compact-signed-v1"
    assert execute(tmp_path, backend, prompt_version=version, limit=1) == 1
    row, = rows(tmp_path)
    assert row.native and not row.native.error and row.predicted_label == "False"
    assert row.retries == row.repairs == 0
    assert "hidden" not in str(backend.generate.call_args.args[0])
    assert execute(tmp_path, backend, prompt_version=version, resume=True, limit=1) == 1
    with pytest.raises(ValueError, match="configuration mismatch"):
        execute(tmp_path, backend, resume=True, limit=1)
    assert backend.generate.call_count == 1
