"""Chat generation contracts shared by benchmark providers."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class Generation(Settings):
    max_new_tokens: int = Field(default=16, gt=0)
    seed: int = Field(default=42, ge=0, lt=2**32)
    temperature: float = Field(default=0.7, gt=0)
    top_p: float = Field(default=0.8, gt=0, le=1)
    top_k: int = Field(default=20, ge=0)
    min_p: float = Field(default=0.0, ge=0, le=1)
    do_sample: Literal[True] = True


@dataclass(frozen=True)
class Chat:
    system: str
    user: str

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]


class Completion(Settings):
    raw: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    finish_reason: Literal["eos", "length", "stop", "other"]


class ExecutionError(Settings):
    type: str
    message: str


class Inference(Settings):
    seconds: float = Field(ge=0)
    completion: Completion | None = None
    error: ExecutionError | None = None

    @model_validator(mode="after")
    def check_outcome(self) -> Inference:
        if (self.completion is None) == (self.error is None):
            raise ValueError("expected exactly one completion or error")
        return self


class Backend(Protocol):
    """Providers receive only chat content and generation settings."""

    name: str
    synthetic: bool
    config: Settings

    def initialize(self) -> dict: ...

    def generate(self, chat: Chat, settings: Generation) -> Completion: ...


def invoke(backend: Backend, chat: Chat, settings: Generation) -> Inference:
    """Time one call, including tokenization and decoding. Interrupts propagate."""
    start = perf_counter()
    try:
        completion = backend.generate(chat, settings)
    except Exception as exc:
        return Inference(
            seconds=perf_counter() - start,
            error=ExecutionError(type=type(exc).__name__, message=str(exc)),
        )
    return Inference(seconds=perf_counter() - start, completion=completion)


class FakeConfig(Settings):
    model: Literal["synthetic/fixed-unknown"] = "synthetic/fixed-unknown"
    revision: Literal["v1"] = "v1"
    thinking: Literal[False] = False
    device: Literal["cpu"] = "cpu"
    precision: Literal["none"] = "none"


class FakeBackend:
    """Offline plumbing check. No model, tokenizer or research predictions."""

    name = "fake"
    synthetic = True
    config = FakeConfig()

    def initialize(self) -> dict:
        return {"purpose": "synthetic validation only"}

    def generate(self, chat: Chat, settings: Generation) -> Completion:
        return Completion(raw="Unknown", finish_reason="stop")
