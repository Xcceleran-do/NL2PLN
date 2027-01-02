import json
from dataclasses import asdict

import pytest

from nl2pettachainer.benchmarks.proofwriter import Source, load_examples, statistics


@pytest.fixture
def theory():
    return {
        "id": "T-1",
        "maxD": 2,
        "NFact": 2,
        "NRule": 1,
        "theory": "Ava is not tall. Ava  sees Bo. If someone sees Bo then they are kind.",
        "triples": {
            "triple1": {"text": "Ava is not tall.", "representation": '("Ava" "is" "tall" "-")'},
            "triple2": {"text": "Ava  sees Bo.", "representation": '("Ava" "sees" "Bo" "+")'},
        },
        "rules": {
            "rule1": {
                "text": "If someone sees Bo then they are kind.",
                "representation": '((("someone" "sees" "Bo" "+")) -> ("someone" "is" "kind" "+"))',
            }
        },
        "questions": {
            "Q1": {
                "question": "Ava is not tall.", "answer": True, "QDep": 0,
                "representation": '("Ava" "is" "tall" "-")',
            },
            "Q2": {
                "question": "Ava is not kind.", "answer": False, "QDep": 1,
                "representation": '("Ava" "is" "kind" "-")',
                "proofsWithIntermediates": [{"intermediates": {"int1": {"text": "Ava is kind."}}}],
            },
            "Q3": {
                "question": "Bo sees Ava.", "answer": "Unknown", "QDep": 3,
                "representation": '("Bo" "sees" "Ava" "+")', "proofs": "failed search",
            },
        },
        "proofDetails": [{"text": "Ava is kind."}],
        "allProofs": "gold",
    }


def write(root, *rows):
    source = Source("dev")
    path = root / source.path
    path.parent.mkdir(parents=True)
    path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    return load_examples(root, source)


def test_flatten_and_separate_annotations(tmp_path, theory):
    examples = list(write(tmp_path, json.dumps(theory)))
    assert [e.question_id for e in examples] == ["Q1", "Q2", "Q3"]
    assert [e.label for e in examples] == ["True", "False", "Unknown"]
    assert [e.depth for e in examples] == [0, 1, None]
    assert examples[2].question_annotations["QDep"] == 3
    example = examples[1]
    assert example.id == "proofwriter/V2020.12.3/OWA/depth-5/dev/T-1/Q2"
    assert example.theory_depth == 2
    assert example.question_annotations == theory["questions"]["Q2"]
    assert example.theory_annotations["proofDetails"] == theory["proofDetails"]
    assert asdict(example.inputs) == {
        "context": theory["theory"],
        "facts": ("Ava is not tall.", "Ava  sees Bo."),
        "rules": ("If someone sees Bo then they are kind.",),
        "question": "Ava is not kind.",
    }
    assert statistics(examples) == {
        "questions": 3, "unique_theories": 1,
        "labels": {"True": 1, "False": 1, "Unknown": 1},
        "depths": {"0": 1, "1": 1, "NA": 1}, "theory_depths": {"2": 3},
    }


@pytest.mark.parametrize("value", [None, "", 0, "absent"])
def test_unknown_has_no_proof_depth(tmp_path, theory, value):
    question = theory["questions"]["Q3"]
    if value == "absent":
        del question["QDep"]
    else:
        question["QDep"] = value
    example = list(write(tmp_path, json.dumps(theory)))[-1]
    assert example.depth is None
    assert example.question_annotations == question


@pytest.mark.parametrize("value", [0, 1, "true", "False", "unknown", " Unknown", None, [], {}])
def test_reject_noncanonical_answers(tmp_path, theory, value):
    theory["questions"]["Q2"]["answer"] = value
    with pytest.raises(ValueError, match="T-1: Q2: invalid OWA answer"):
        list(write(tmp_path, json.dumps(theory)))


@pytest.mark.parametrize("key", ["id", "theory", "triples", "rules", "maxD", "questions", "NRule"])
def test_missing_field(tmp_path, theory, key):
    del theory[key]
    with pytest.raises(ValueError, match=key):
        list(write(tmp_path, json.dumps(theory)))


@pytest.mark.parametrize("value", [-1, 3, True, "1", None])
def test_invalid_proof_depth(tmp_path, theory, value):
    theory["questions"]["Q1"]["QDep"] = value
    with pytest.raises(ValueError, match="QDep"):
        list(write(tmp_path, json.dumps(theory)))


@pytest.mark.parametrize("row", ["", "{", "null", '{"Q1": {}, "Q1": {}}', '{"id": NaN}'])
def test_bad_line_reports_location(tmp_path, theory, row):
    with pytest.raises(ValueError, match="meta-dev.jsonl:2"):
        list(write(tmp_path, json.dumps(theory), row))


def test_reject_duplicate_theory(tmp_path, theory):
    line = json.dumps(theory)
    with pytest.raises(ValueError, match="duplicate theory id"):
        list(write(tmp_path, line, line))


def test_reject_extra_context(tmp_path, theory):
    theory["theory"] += " Ava is kind."
    with pytest.raises(ValueError, match="does not match"):
        list(write(tmp_path, json.dumps(theory)))


def test_validate_source_before_reading():
    with pytest.raises(ValueError, match="Unsupported"):
        Source("test", "../CWA")


@pytest.mark.parametrize("key", ["question", "answer", "representation", "QDep"])
def test_missing_proven_question_field(tmp_path, theory, key):
    del theory["questions"]["Q1"][key]
    with pytest.raises(ValueError, match=key):
        list(write(tmp_path, json.dumps(theory)))


def test_corrupt_annotations_are_reported(tmp_path, theory):
    theory["questions"]["Q2"]["proofsWithIntermediates"] = "bad"
    with pytest.raises(ValueError, match="Q2: .*proofsWithIntermediates"):
        list(write(tmp_path, json.dumps(theory)))


def test_inconsistent_fact_count(tmp_path, theory):
    theory["NFact"] = 1
    with pytest.raises(ValueError, match="NFact"):
        list(write(tmp_path, json.dumps(theory)))
