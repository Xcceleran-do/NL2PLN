"""Bare language model inference over an ordered manifest."""

from pathlib import Path

from ..execution import Prediction as BasePrediction, execute
from ..inference import Backend, Generation, invoke
from ..proofwriter import ModelInput
from .prompt import PROMPT_SHA256, VERSION, Status, build_prompt, parse_answer


class Prediction(BasePrediction):
    status: Status


class Baseline:
    row_type = Prediction

    def metadata(self) -> dict:
        return {"prompt_version": VERSION, "prompt_sha256": PROMPT_SHA256}

    def predict(self, inputs: ModelInput, backend: Backend, settings: Generation) -> dict:
        inference = invoke(backend, build_prompt(inputs), settings)
        status, label = parse_answer(inference)
        return dict(status=status, predicted_label=label, inference=inference)

    def consistent(self, row: BasePrediction, inputs: ModelInput, config: dict) -> bool:
        return parse_answer(row.inference) == (row.status, row.predicted_label)


def run(
    root: Path,
    manifest: Path,
    output: Path,
    backend: Backend,
    generation: Generation,
    *,
    limit: int | None = None,
    resume: bool = False,
) -> int:
    return execute(
        Baseline(), root, manifest, output, backend, generation, limit=limit, resume=resume,
    )
