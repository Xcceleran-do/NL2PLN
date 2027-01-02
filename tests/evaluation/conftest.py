"""Generate tiny synthetic M3/M4 artifacts using the actual writers and a stub native trace."""

import json
import shutil
from types import SimpleNamespace

import pytest

from nl2pettachainer.benchmarks.augmented import runner
from nl2pettachainer.benchmarks.augmented.formalization import (
    FixtureBackend, chat_digest, format_request, request_for,
)
from nl2pettachainer.benchmarks.augmented.native import QueryResult, Trace
from nl2pettachainer.benchmarks.baseline.runner import run as baseline
from nl2pettachainer.benchmarks.evaluation.inputs import align
from nl2pettachainer.benchmarks.inference import FakeBackend, Generation
from nl2pettachainer.benchmarks.proofwriter import Source, load_examples
from nl2pettachainer.benchmarks.sampling import Sampling, export_sample


def _empty(program, search):
    return Trace(
        seconds=10, initialization_seconds=3, insertion_seconds=1, reasoning_seconds=4,
        queries=[
            QueryResult(side=side, steps=steps, seconds=1, raw=[], answers=[])
            for steps in (search.steps, search.confirm_steps) for side in ("query", "complement")
        ],
    )


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    source = Source("dev")
    path = root / source.path
    path.parent.mkdir(parents=True)
    theory = {
        "id": "hidden-theory", "theory": "Ada is blue.", "NFact": 1, "NRule": 0, "maxD": 2,
        "triples": {"triple1": {"text": "Ada is blue.", "representation": "hidden-logic"}},
        "rules": {}, "questions": {},
    }
    for i, (prop, label, sign) in enumerate([
        ("blue", True, "+"), ("not blue", False, "-"), ("red", "Unknown", "+"),
    ], 1):
        theory["questions"][f"Q{i}"] = {
            "question": f"Ada is {prop}.", "answer": label, "QDep": 2, "QLen": 4,
            "representation": f'("Ada" "is" "color" "{sign}")',
            "strategy": "hidden-strategy", "proofs": "hidden-proof",
        }
    path.write_text(json.dumps(theory) + "\n")
    export_sample(root, source, Sampling(size=3), root / "prepared")
    manifest = root / "prepared/manifest.json"
    atom = {"predicate": "Blue", "arguments": [{"kind": "symbol", "value": "Ada"}]}
    responses = {}
    for example in load_examples(root, source):
        chat = format_request(request_for(example.inputs))
        assert "hidden" not in str(chat)
        raw = json.dumps({"draft": {
            "statements": [{"kind": "fact", "atom": atom, "source_sentence_indexes": [0]}],
            "queries": [{"source_query_index": 0, "atom": atom}],
        }})
        responses[chat_digest(chat)] = raw
    fixture = root / "responses.json"
    fixture.write_text(json.dumps(responses))
    baseline(root, manifest, root / "bare", FakeBackend(), Generation())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "native_metadata", lambda: {
            "handler": "PeTTa", "logic": "pln", "isolation": "process-per-example",
            "pettachainer_revision": "a" * 40, "petta_revision": None,
            "swipl": "stub", "versions": {},
        })
        patch.setattr(runner, "reason", _empty)
        runner.run(root, manifest, root / "aug", FixtureBackend(fixture), Generation(max_new_tokens=4096))
    return root


@pytest.fixture
def runs(tmp_path, artifacts):
    root = tmp_path / "copy"
    shutil.copytree(artifacts, root)
    paths = (root, root / "prepared/manifest.json", root / "bare", root / "aug")
    return SimpleNamespace(
        root=root, args=paths, read=lambda **kw: align(*paths, synthetic=True, **kw),
        bare=paths[2] / "predictions.jsonl", aug=paths[3] / "predictions.jsonl",
    )
