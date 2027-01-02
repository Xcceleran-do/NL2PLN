"""Poll the published notebook's sync function without starting a Kaggle session."""

import ast
import json
from pathlib import Path

import pytest

from nl2pettachainer.benchmarks.execution import save_json


@pytest.fixture
def journal(tmp_path):
    notebook = Path(__file__).parents[1] / "research/proofwriter/final/proofwriter-final.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    # Load only sync, excluding notebook setup, downloads and inference.
    sync_def, = (
        node for cell in cells if cell["cell_type"] == "code"
        for node in ast.parse("".join(cell["source"])).body
        if isinstance(node, ast.FunctionDef) and node.name == "sync"
    )
    frames = []
    namespace = dict(
        STATE=tmp_path, LIMIT=2, json=json, sent={}, sent_meta={}, call_index=0,
        load=lambda path: json.loads(path.read_text()),
        verify_runtime=lambda arm, meta: None,
        echo_frame=lambda data, reset: frames.append(data),
    )
    exec(compile(ast.Module([sync_def], []), str(notebook), "exec"), namespace)
    arm = tmp_path / "augmented"
    (arm / "calls").mkdir(parents=True)
    save_json(arm / "run.json", {})
    (arm / "predictions.jsonl").touch()
    return arm / "calls", namespace["sync"], frames


@pytest.mark.parametrize("outcome", [
    {"completion": {"raw": "{}", "finish_reason": "eos"}, "error": None},
    {"completion": None, "error": {"type": "BackendError", "message": "interrupted"}},
])
def test_pending_call_then_terminal_outcome_logged_once(journal, outcome):
    calls, sync, frames = journal
    path = calls / "42.json"
    pending = {"identity": {"prompt_sha256": "test"}}
    save_json(path, pending)
    sync("augmented")
    assert all("calls" not in frame for frame in frames)

    save_json(path, {**pending, "inference": {"seconds": 1.0, **outcome}})
    sync("augmented")  # A prediction row is still unavailable.
    sync("augmented")
    assert [f["calls"] for f in frames if "calls" in f] == [{"42.json": path.read_text()}]


def test_pending_call_blocks_later_calls_without_losing_them(journal):
    calls, sync, frames = journal
    save_json(calls / "42.json", {"identity": {}})
    complete = {"identity": {}, "inference": {
        "seconds": 1.0, "completion": {"raw": "{}", "finish_reason": "eos"},
    }}
    save_json(calls / "43.json", complete)
    sync("augmented")
    assert all("calls" not in f for f in frames)
    save_json(calls / "42.json", complete)
    sync("augmented")
    sync("augmented")
    assert [key for f in frames for key in f.get("calls", {})] == ["42.json", "43.json"]


@pytest.mark.parametrize("inference", [None, {}, {"completion": None, "error": None}])
def test_incomplete_inference_does_not_advance(journal, inference):
    calls, sync, frames = journal
    path = calls / "42.json"
    save_json(path, {"identity": {}, "inference": inference})
    sync("augmented")
    assert all("calls" not in f for f in frames)
    save_json(path, {"identity": {}, "inference": {
        "seconds": 1.0, "error": {"type": "BackendError", "message": "failed"},
    }})
    sync("augmented")
    assert list(frames[-1]["calls"]) == ["42.json"]
