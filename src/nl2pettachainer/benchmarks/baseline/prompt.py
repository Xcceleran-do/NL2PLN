"""Versioned open-world baseline and exact answer grammar."""

from __future__ import annotations

import hashlib
import re
from typing import Literal, cast

from ..inference import Chat, Inference
from ..proofwriter import LABELS, Label, ModelInput

VERSION = "owa-v1"
SYSTEM = """Use only the supplied premises. Do not use external world knowledge.
True means the proposition follows from the premises.
False means its negation follows from the premises.
Unknown means neither the proposition nor its negation follows from the premises.
Return exactly one of True, False or Unknown. Do not explain your answer."""
USER = "Premises\n{context}\n\nProposition\n{question}"
PROMPT_SHA256 = hashlib.sha256(f"{SYSTEM}\0{USER}".encode()).hexdigest()

Status = Literal["ok", "backend_error", "thinking", "truncated", "unfinished", "empty", "invalid"]


def build_prompt(inputs: ModelInput) -> Chat:
    if not isinstance(inputs, ModelInput):
        raise TypeError("expected ModelInput, never an evaluation record")
    return Chat(SYSTEM, USER.format(context=inputs.context, question=inputs.question))


def parse_answer(result: Inference) -> tuple[Status, Label | None]:
    completion = result.completion
    if completion is None:
        return "backend_error", None
    text = completion.raw.strip()
    if re.search(r"</?think\b", text, re.IGNORECASE):
        return "thinking", None
    if completion.finish_reason == "length":
        return "truncated", None
    if completion.finish_reason == "other":
        return "unfinished", None
    if not text:
        return "empty", None
    if text not in LABELS:
        return "invalid", None
    return "ok", cast(Label, text)
