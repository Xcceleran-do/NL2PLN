"""Replay the opt-in compact prompt using the offline evaluator."""

import json

from nl2pettachainer.benchmarks.augmented import compact, runner
from nl2pettachainer.benchmarks.augmented.formalization import FixtureBackend, chat_digest, render
from nl2pettachainer.benchmarks.augmented.native import Trace
from nl2pettachainer.benchmarks.evaluation.inputs import align
from nl2pettachainer.benchmarks.inference import ExecutionError, Generation
from nl2pettachainer.benchmarks.sampling import load_manifest


def test_evaluation_reconstructs_compact_messages(runs, monkeypatch):
    root, manifest, bare, legacy = runs.args
    metadata = json.loads((legacy / "run.json").read_text())
    monkeypatch.setattr(runner, "native_metadata", lambda: metadata["config"]["engine"])
    timeout = Trace(seconds=1, error=ExecutionError(type="Timeout", message="synthetic"))
    monkeypatch.setattr(runner, "reason", lambda *args: timeout)
    responses = {}
    for example in load_manifest(root, manifest):
        chat = render(example.inputs, compact.VERSION)
        assert "hidden" not in str(chat)
        responses[chat_digest(chat)] = '{"F1":"blue(ada)","Q":"blue(ada)"}'
    path = root / "compact.json"
    path.write_text(json.dumps(responses))
    out = root / "compact"
    runner.run(root, manifest, out, FixtureBackend(path), Generation(max_new_tokens=4096),
               prompt_version=compact.VERSION)
    pair = align(root, manifest, bare, out, synthetic=True)
    assert pair.augmented.metadata["config"]["prompt_version"] == compact.VERSION
    assert [r.status for r in pair.augmented.rows] == ["timeout"] * 3
