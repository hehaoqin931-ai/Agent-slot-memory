"""Policies: remote chat model and scripted doubles for tests."""

from __future__ import annotations

from typing import Callable, Protocol

from ..contracts import GenerationResult
from ..inference.client import OpenAICompatClient
from ..inference.profiles import BackendProfile


class Policy(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> GenerationResult: ...


class ModelPolicy:
    def __init__(self, client: OpenAICompatClient, profile: BackendProfile) -> None:
        self.client = client
        self.profile = profile

    def generate(self, messages: list[dict[str, str]]) -> GenerationResult:
        kwargs = self.profile.request_kwargs()
        return self.client.chat(
            messages,
            reasoning_split=self.profile.reasoning_split,
            reasoning_field=self.profile.reasoning_field,
            **kwargs,
        )


class ScriptedPolicy:
    """Returns prepared responses in order; used by local tests and smoke runs."""

    def __init__(self, responses: list[str] | Callable[[int], str]) -> None:
        self._responses = responses
        self._index = 0

    def generate(self, messages: list[dict[str, str]]) -> GenerationResult:
        if callable(self._responses):
            text = self._responses(self._index)
        else:
            if self._index >= len(self._responses):
                raise RuntimeError("scripted policy exhausted")
            text = self._responses[self._index]
        self._index += 1
        return GenerationResult(final_text=text, finish_reason="stop")
