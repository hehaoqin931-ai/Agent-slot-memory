"""Environment adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..contracts import EpisodeSpec, PublicObservation, StepOutcome


class TextEnv(ABC):
    name: str = "base"

    @abstractmethod
    def reset(self, spec: EpisodeSpec) -> PublicObservation:
        """Load one episode and return the initial public observation."""

    @abstractmethod
    def step(self, command: str) -> StepOutcome:
        """Execute exactly one parsed command in the environment."""

    @abstractmethod
    def close(self) -> None:
        """Release the environment, JVM/subprocess and resources."""

    def info(self) -> dict:
        return {}
