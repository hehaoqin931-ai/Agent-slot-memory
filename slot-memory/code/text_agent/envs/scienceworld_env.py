"""ScienceWorld adapter.

The JVM lifecycle belongs to one adapter instance; reset() reloads the task and
variation, so a worker may reuse the instance sequentially. Success is defined as
the native score reaching 100, not by the generic done flag (ScienceWorld also
sets done when the step limit is hit or when an action drives the score below 0).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ..contracts import EpisodeSpec, PublicObservation, StepOutcome
from .base import TextEnv

SUCCESS_SCORE = 100
# The wrapper's own limit only guards against runaway loops; the manifest budget
# is enforced by this adapter so different specs can share one JVM.
_ENV_STEP_CEILING = 10_000


def _locate_source(asset_dir: str | None) -> Path | None:
    if not asset_dir:
        return None
    candidates = [
        Path(asset_dir) / "scienceworld" / "environment",
        Path(asset_dir),
    ]
    for root in candidates:
        if (root / "scienceworld" / "scienceworld.py").is_file():
            return root
    return None


def import_scienceworld(asset_dir: str | None = None):
    root = _locate_source(asset_dir)
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        import scienceworld  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on deployment image
        raise RuntimeError(
            "ScienceWorld python package is not importable. Set --asset-dir to a "
            "bundle containing scienceworld/environment/scienceworld/ or pip install py4j "
            "and the package itself."
        ) from exc
    return scienceworld


class ScienceWorldAdapter(TextEnv):
    name = "scienceworld"

    def __init__(
        self,
        asset_dir: str | None = None,
        jar: str | None = None,
        simplifications: str = "",
    ) -> None:
        self.module = import_scienceworld(asset_dir)
        resolved_jar = (
            jar
            or os.environ.get("SCIENCEWORLD_JAR")
            or getattr(self.module, "JAR_PATH", None)
            or getattr(getattr(self.module, "constants", None), "JAR_PATH", None)
            or self._jar_from_assets(asset_dir)
        )
        if not resolved_jar or not Path(resolved_jar).is_file():
            raise FileNotFoundError(f"scienceworld jar not found: {resolved_jar}")
        self.jar = resolved_jar
        self.simplifications = simplifications
        self._env = self.module.ScienceWorldEnv(serverPath=resolved_jar, envStepLimit=_ENV_STEP_CEILING)
        self._spec: EpisodeSpec | None = None
        self._steps = 0

    @staticmethod
    def _jar_from_assets(asset_dir: str | None) -> str | None:
        if not asset_dir:
            return None
        for candidate in Path(asset_dir).rglob("scienceworld.jar"):
            return str(candidate)
        return None

    # -- manifest helpers -------------------------------------------------
    def task_names(self) -> list[str]:
        return list(self._env.get_task_names())

    def split_variations(self, split: str, task: str | None = None) -> list[int]:
        if task is not None:
            self._env.load(task, 0, self.simplifications, False)
        accessor = {
            "train": self._env.get_variations_train,
            "dev": self._env.get_variations_dev,
            "test": self._env.get_variations_test,
        }.get(split)
        if accessor is None:
            raise ValueError(f"unknown split: {split!r}")
        return list(accessor())

    def max_variations(self, task: str) -> int:
        return int(self._env.get_max_variations(task))

    # -- TextEnv ----------------------------------------------------------
    def reset(self, spec: EpisodeSpec) -> PublicObservation:
        simplifications = spec.simplifications or self.simplifications
        self._env.load(spec.task, int(spec.variation), simplifications, False)
        observation, info = self._env.reset()
        self._spec = spec
        self._steps = 0
        task_text = info.get("taskDesc") or self._env.get_task_description()
        return PublicObservation(
            task_text=task_text,
            observation_text=observation,
            step=0,
            admissible_commands=info.get("valid"),
        )

    def step(self, command: str) -> StepOutcome:
        if self._spec is None:
            raise RuntimeError("step() called before reset()")
        observation, reward, done, info = self._env.step(command)
        self._steps += 1
        score = info.get("score")
        success = score is not None and int(score) >= SUCCESS_SCORE
        truncated = (not done) and self._steps >= self._spec.step_limit
        if success:
            reason = "success"
        elif score is not None and int(score) < 0:
            reason = "penalized_action"
        elif done:
            reason = "env_terminated"
        elif truncated:
            reason = "budget_truncated"
        else:
            reason = "continue"
        return StepOutcome(
            observation_text=observation,
            reward=float(reward),
            terminated=bool(done),
            truncated=bool(truncated),
            score=float(score) if score is not None else None,
            success=bool(success),
            reason=reason,
            admissible_commands=info.get("valid"),
        )

    def close(self) -> None:
        try:
            self._env.close()
        finally:
            self._spec = None
