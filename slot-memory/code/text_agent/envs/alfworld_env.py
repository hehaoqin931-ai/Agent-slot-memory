"""ALFWorld TextWorld adapter with per-reset game selection."""

from __future__ import annotations

from pathlib import Path

from ..contracts import EpisodeSpec, PublicObservation, StepOutcome
from .base import TextEnv


def alfworld_available() -> bool:
    try:
        import alfworld  # noqa: F401, PLC0415
        import textworld  # noqa: F401, PLC0415
    except Exception:
        return False
    return True


class AlfWorldAdapter(TextEnv):
    name = "alfworld"

    def __init__(self, config_path: str, train_eval: str = "train", step_limit: int = 50) -> None:
        if not alfworld_available():
            raise RuntimeError("alfworld/textworld is not installed in this image")
        import yaml  # noqa: PLC0415
        from alfworld.agents.environment import get_environment  # noqa: PLC0415

        config = yaml.safe_load(Path(config_path).read_text())
        env_type = config['env']['type']
        if env_type != 'AlfredTWEnv':
            raise ValueError('the text benchmark requires AlfredTWEnv')
        self._backend = get_environment(env_type)(config, train_eval=train_eval)
        self._original_games = list(self._backend.game_files)
        self._allowed_games = {str(Path(path).resolve()) for path in self._original_games}
        self._env = None
        self._default_limit = step_limit
        self._spec: EpisodeSpec | None = None
        self._steps = 0
        self._done = False
        self._last_won = False

    def reset(self, spec: EpisodeSpec) -> PublicObservation:
        self.close()
        game_files = spec.metadata.get("game_files")
        games = [str(Path(p).resolve(strict=True)) for p in game_files] if game_files else self._original_games
        if game_files and not set(games).issubset(self._allowed_games):
            raise ValueError('a pinned ALFWorld game is outside the configured split')
        self._backend.game_files = games
        self._env = self._backend.init_env(batch_size=1)
        observations, infos = self._env.reset()
        self._spec = spec
        self._steps = 0
        self._done = False
        self._last_won = False
        text = _first(observations)
        info = _one_info(infos)
        loaded = info.get('extra.gamefile')
        if game_files and (not loaded or str(Path(loaded).resolve()) not in games):
            raise RuntimeError(f'ALFWorld reset returned an unexpected game: {loaded!r}')
        task = next((line.strip() for line in text.splitlines() if 'your task is' in line.casefold()), spec.task)
        return PublicObservation(
            task_text=info.get("task_desc") or task,
            observation_text=text,
            step=0,
            admissible_commands=info.get("admissible_commands"),
        )

    def step(self, command: str) -> StepOutcome:
        if self._spec is None:
            raise RuntimeError("step() called before reset()")
        observations, scores, dones, infos = self._env.step([command])
        self._steps += 1
        info = _one_info(infos)
        done = bool(_first(dones))
        won = bool(info.get("won", False))
        self._done = done
        self._last_won = won
        truncated = (not done) and self._steps >= self._spec.step_limit
        reason = "success" if won else ("env_terminated" if done else ("budget_truncated" if truncated else "continue"))
        return StepOutcome(
            observation_text=_first(observations),
            reward=float(_first(scores) or 0),
            terminated=done,
            truncated=bool(truncated),
            score=float(info.get("score", 0.0)),
            success=won,
            reason=reason,
            admissible_commands=info.get("admissible_commands"),
        )

    def close(self) -> None:
        if hasattr(self._env, "close"):
            self._env.close()
        self._env = None
        self._spec = None


def _first(value):
    if isinstance(value, (list, tuple)) or getattr(value, 'ndim', 0) > 0:
        return value[0]
    return value


def _one_info(infos):
    if isinstance(infos, dict):
        return {key: _first(value) for key, value in infos.items()}
    return _first(infos)
