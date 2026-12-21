"""Backend profiles for OpenAI-compatible vLLM / SGLang servers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BackendProfile:
    name: str
    base_url: str
    model: str
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 4096
    seed: int | None = None
    thinking: str = "off"  # on | off | auto
    reasoning_split: str = "none"  # none | field | think_tag
    reasoning_field: str = "reasoning_content"
    chat_template_kwargs: dict | None = None
    request_timeout_s: float = 600.0
    retries: int = 2
    extra_body: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.thinking not in {"on", "off", "auto"}:
            raise ValueError(f"thinking must be on/off/auto, got {self.thinking!r}")
        if self.reasoning_split not in {"none", "field", "think_tag"}:
            raise ValueError(f"reasoning_split must be none/field/think_tag, got {self.reasoning_split!r}")

    def request_kwargs(self) -> dict:
        kwargs = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        template = self.chat_template_kwargs
        if template is None and self.thinking != "auto":
            template = {"enable_thinking": self.thinking == "on"}
        kwargs["chat_template_kwargs"] = template
        kwargs["extra_body"] = dict(self.extra_body)
        return kwargs

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "thinking": self.thinking,
            "reasoning_split": self.reasoning_split,
            "reasoning_field": self.reasoning_field,
            "chat_template_kwargs": self.chat_template_kwargs,
            "request_timeout_s": self.request_timeout_s,
            "retries": self.retries,
            "extra_body": self.extra_body,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "BackendProfile":
        allowed = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**allowed)

    @classmethod
    def load(cls, path: str | Path) -> "BackendProfile":
        return cls.from_dict(json.loads(Path(path).read_text()))


def summarizer_profile(base: BackendProfile, max_tokens: int = 1536) -> BackendProfile:
    return BackendProfile(
        name=f"{base.name}-summarizer",
        base_url=base.base_url,
        model=base.model,
        temperature=0.2,
        top_p=0.95,
        max_tokens=max_tokens,
        seed=base.seed,
        thinking="off",
        reasoning_split="none",
        reasoning_field=base.reasoning_field,
        chat_template_kwargs={"enable_thinking": False},
        request_timeout_s=base.request_timeout_s,
        retries=base.retries,
    )
