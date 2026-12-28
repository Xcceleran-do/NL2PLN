import json
import sys

import pytest
from pydantic import ValidationError

from nl2pettachainer.benchmarks.__main__ import main
from nl2pettachainer.benchmarks.proofwriter import Source, load_examples, statistics
from nl2pettachainer.benchmarks.sampling import Sampling, export_sample, load_manifest, sample_ids


@pytest.fixture
def dataset(tmp_path):
    source = Source("test")
    path = tmp_path / source.path
    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8") as stream:
        for i in range(12):
            name = f"Agent{i}"
            text = f"{name} is fast."
            fact = {"text": text, "representation": f'("{name}" "is" "fast" "+")'}
            theory = {
                "id": name, "maxD": 1, "NFact": 1, "NRule": 1,
                "theory": text + " Fast things move.",
                "triples": {"triple1": fact},
                "rules": {"rule1": {"text": "Fast things move.", "representation": "gold-rule"}},
                "questions": {
                    "Q1": {"question": text, "answer": True, "QDep": 0, "representation": "gold"},
                    "Q2": {"question": f"{name} moves.", "answer": True, "QDep": 1,
                           "representation": "gold"},
                    "Q3": {"question": f"{name} is not fast.", "answer": False, "QDep": 0,
                           "representation": "gold"},
                    "Q4": {"question": f"{name} is loud.", "answer": "Unknown", "QDep": 1,
                           "representation": "gold"},
                },
            }
            stream.write(json.dumps(theory) + "\n")
    return source


def test_seeded_stable_without_replacement(tmp_path, dataset):
    examples = list(load_examples(tmp_path, dataset))
    config = Sampling(size=19)
    ids = sample_ids(examples, config)
    assert ids == sample_ids(reversed(examples), Sampling(size=19, seed=42))
    assert len(ids) == len(set(ids)) == 19
    assert ids != sample_ids(examples, Sampling(size=19, seed=0))
    assert len(sample_ids(examples, Sampling(size=48))) == 48
    with pytest.raises(ValueError, match="duplicate example"):
        sample_ids(examples * 2, config)


@pytest.mark.parametrize("mode", ["none", "label", "depth", "joint"])
def test_proportional_allocation(tmp_path, dataset, mode):
    config = Sampling(size=12, stratify=mode)
    examples = list(load_examples(tmp_path, dataset))
    ids = sample_ids(examples, config)
    stats = statistics(e for e in examples if e.id in ids)
    assert stats["questions"] == 12
    if mode in ("label", "joint"):
        assert stats["labels"] == {"True": 6, "False": 3, "Unknown": 3}
    if mode in ("depth", "joint"):
        assert stats["depths"] == {"0": 6, "1": 3, "NA": 3}


def test_filter_and_insufficient_population(tmp_path, dataset):
    examples = list(load_examples(tmp_path, dataset))
    config = Sampling(size=12, depths=(1,), labels=("True", "Unknown"))
    assert all(key.endswith("/Q2") for key in sample_ids(examples, config))
    with pytest.raises(ValueError, match="only 0 eligible"):
        sample_ids(examples, Sampling(size=1, depths=(1,), labels=("Unknown",)))
    with pytest.raises(ValueError, match="only 12 eligible"):
        sample_ids(examples, Sampling(size=13, labels=("False",)))
    with pytest.raises(ValidationError):
        Sampling(size=0)


def test_manifest_round_trip_and_reproduction(tmp_path, dataset):
    one, two = tmp_path / "one", tmp_path / "two"
    config = Sampling(size=17, seed=17)
    manifest = export_sample(tmp_path, dataset, config, one)
    export_sample(tmp_path, dataset, config, two)
    for filename in ("manifest.json", "inputs.jsonl"):
        assert (one / filename).read_bytes() == (two / filename).read_bytes()
    examples = load_manifest(tmp_path, one / "manifest.json")
    assert [e.id for e in examples] == manifest["ids"]
    assert manifest["statistics"] == statistics(examples)
    lines = (one / "inputs.jsonl").read_text().splitlines()
    assert len(lines) == len(examples) == 17
    for line, e in zip(lines, examples):
        assert set(json.loads(line)) == {"context", "facts", "rules", "question"}
        assert json.loads(line)["question"] == e.inputs.question
        assert "gold" not in line
    with pytest.raises(FileExistsError):
        export_sample(tmp_path, dataset, config, one)


@pytest.mark.parametrize("target", ["source", "inputs", "ids", "statistics"])
def test_detect_modified_artifacts(tmp_path, dataset, target):
    out = tmp_path / "sample"
    manifest = export_sample(tmp_path, dataset, Sampling(size=8), out)
    path = out / "manifest.json"
    if target in ("source", "inputs"):
        changed = tmp_path / dataset.path if target == "source" else out / "inputs.jsonl"
        with changed.open("ab") as stream:
            stream.write(b" ")
    else:
        manifest[target] = []
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="mismatch|selected IDs"):
        load_manifest(tmp_path, path)


def test_cli(tmp_path, dataset, monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["benchmarks", "--root", str(tmp_path), *args])
        main()
        return json.loads(capsys.readouterr().out)

    assert run("validate", "--split", "test") == {"validated": 48}
    assert run("stats", "--split", "test")["unique_theories"] == 12
    assert "answer" not in run("inspect", "--split", "test")
    out = tmp_path / "out"
    run("sample", "--split", "test", "--size", "8", "--out", str(out))
    assert run("verify", str(out / "manifest.json"))["questions"] == 8
