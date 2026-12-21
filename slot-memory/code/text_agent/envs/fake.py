"""Deterministic fake environment for contract tests."""

from __future__ import annotations

from ..contracts import EpisodeSpec, PublicObservation, StepOutcome
from .base import TextEnv


class FakeEnv(TextEnv):
    name = "fake"

    def __init__(self, success_command: str = "win", admissible: bool = True) -> None:
        self.success_command = success_command
        self._admissible = admissible
        self._steps = 0
        self._spec: EpisodeSpec | None = None
        self._score = 0.0

    def reset(self, spec: EpisodeSpec) -> PublicObservation:
        self._spec = spec
        self._steps = 0
        self._score = 0.0
        commands = ["look", "go north", "win"] if self._admissible else None
        return PublicObservation(
            task_text="fake task",
            observation_text="You are in a small room.",
            step=0,
            admissible_commands=commands,
        )

    def step(self, command: str) -> StepOutcome:
        if self._spec is None:
            raise RuntimeError("step() called before reset()")
        self._steps += 1
        commands = ["look", "go north", "win"] if self._admissible else None
        if command == self.success_command:
            self._score = 100.0
            return StepOutcome("You win.", 100.0, True, False, 100.0, True, "success", commands)
        if command == "die":
            self._score = -100.0
            return StepOutcome("You died.", -100.0, True, False, -100.0, False, "penalized_action", commands)
        truncated = self._steps >= self._spec.step_limit
        return StepOutcome(
            f"You see nothing new ({command}).",
            0.0,
            False,
            truncated,
            self._score,
            False,
            "budget_truncated" if truncated else "continue",
            commands,
        )

    def close(self) -> None:
        self._spec = None
