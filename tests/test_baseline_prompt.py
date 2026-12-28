from types import SimpleNamespace

import pytest

from nl2pettachainer.benchmarks.baseline.prompt import SYSTEM, VERSION, build_prompt, parse_answer
from nl2pettachainer.benchmarks.inference import Completion, ExecutionError, Inference
from nl2pettachainer.benchmarks.proofwriter import ModelInput


def test_owa_contract_and_original_text_only():
    inputs = ModelInput("A is  red.\nA sees B.", ("unused",), (), "A sees B.")
    messages = build_prompt(inputs).messages()
    assert VERSION == "owa-v1"
    assert messages == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Premises\nA is  red.\nA sees B.\n\nProposition\nA sees B."},
    ]
    for instruction in (
        "Use only the supplied premises", "Do not use external world knowledge",
        "True means the proposition follows", "False means its negation follows",
        "Unknown means neither the proposition nor its negation follows",
        "exactly one of True, False or Unknown",
    ):
        assert instruction in SYSTEM
    with pytest.raises(TypeError, match="ModelInput"):
        build_prompt(SimpleNamespace(context=inputs.context, question=inputs.question, label="True"))


@pytest.mark.parametrize(
    "text, reason, expected",
    [
        ("True", "eos", ("ok", "True")),
        ("\tFalse\n", "stop", ("ok", "False")),
        (" Unknown ", "eos", ("ok", "Unknown")),
        ("", "eos", ("empty", None)),
        ("   ", "stop", ("empty", None)),
        ("true", "eos", ("invalid", None)),
        ("True.", "eos", ("invalid", None)),
        ("True because A.", "eos", ("invalid", None)),
        ("False\nTrue", "eos", ("invalid", None)),
        ("False False", "eos", ("invalid", None)),
        ("<think>...</think>True", "eos", ("thinking", None)),
        ("</think>Unknown", "eos", ("thinking", None)),
        ("<think>", "length", ("thinking", None)),
        ("True", "length", ("truncated", None)),
        ("Unk", "length", ("truncated", None)),
        ("True", "other", ("unfinished", None)),
    ],
)
def test_exact_answer_grammar(text, reason, expected):
    result = Inference(seconds=0, completion=Completion(raw=text, finish_reason=reason))
    assert parse_answer(result) == expected
    assert result.completion.raw == text


def test_error_has_no_label():
    error = ExecutionError(type="RuntimeError", message="failed")
    assert parse_answer(Inference(seconds=0, error=error)) == ("backend_error", None)
