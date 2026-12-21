"""Shared data contracts for the frozen text-agent harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EpisodeSpec:
    episode_id: str
    env: str
    task: str
    variation: int
    split: str
    step_limit: int = 100
    simplifications: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EpisodeSpec":
        allowed = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        missing = {"episode_id", "env", "task", "variation", "split"} - set(allowed)
        if missing:
            raise ValueError(f"episode spec missing fields: {sorted(missing)}")
        return cls(**allowed)


@dataclass
class PublicObservation:
    task_text: str
    observation_text: str
    step: int
    admissible_commands: list[str] | None = None


@dataclass
class StepOutcome:
    observation_text: str
    reward: float
    terminated: bool
    truncated: bool
    score: float | None
    success: bool | None
    reason: str
    admissible_commands: list[str] | None = None


@dataclass
class GenerationResult:
    final_text: str
    reasoning_text: str = ""
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Transition:
    step: int
    command: str
    observation: str
