from __future__ import annotations

from typing import Protocol

from ..models import TranslateRequest, TranslationDraft, Usage


class BackendError(RuntimeError):
    pass


class TranslationBackend(Protocol):
    name: str

    def ready(self) -> bool: ...

    def translate(self, request: TranslateRequest, *, feedback: str = "") -> tuple[TranslationDraft, Usage]: ...
