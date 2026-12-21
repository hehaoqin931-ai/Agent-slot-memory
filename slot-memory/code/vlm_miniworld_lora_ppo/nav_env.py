"""Environment adapter: public observations for the agent, truth for the evaluator.

The runner hands ``ResetResult.frame``/``StepResult.frame`` to the actor and
summariser, and keeps ``truth`` for the offline evaluator. Nothing in the
prompt construction can reach the adapter's truth dict.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import EnvConfig

ACTION_IDS = {"LEFT": 0, "RIGHT": 1, "FORWARD": 2}
ACTION_NAMES = ("LEFT", "RIGHT", "FORWARD")


@dataclass
class ResetResult:
    frame: np.ndarray
    truth: dict


@dataclass
class StepResult:
    frame: np.ndarray
    terminated: bool
    truncated: bool
    reward: float
    truth: dict


def _truth(cfg: EnvConfig, info: dict) -> dict:
    truth = {
        "agent_xy": [float(v) for v in info["agent_xy"]],
        "heading_deg": round(math.degrees(float(info["heading"])), 3),
        "cell": None if info["cell"] is None else list(info["cell"]),
        "target_visible": bool(info["target_visible"]),
        "discovered": bool(info["discovered"]),
        "success": bool(info["success"]),
        "delta_area": float(info["delta_area"]),
        "coverage": float(info["coverage"]),
        "reward_explore": float(info.get("reward_explore", 0.0)),
        "reward_goal": float(info.get("reward_goal", 0.0)),
        "start": list(info["start"]),
        "goal": list(info["goal"]),
    }
    if cfg.action_mode == "junction":
        truth.update({key: info.get(key) for key in (
            "stop_reason", "distance_m", "physical_steps", "crossed_cells", "node")})
    return truth


class EnvironmentAdapter:
    def __init__(self, cfg: EnvConfig, env=None):
        if env is None:
            from .env import make_env

            env = make_env(cfg)
        self.cfg = cfg
        self.env = env

    def reset(self, seed: int, start, goal, heading: float) -> ResetResult:
        obs, info = self.env.reset(seed=seed, options={
            "start": tuple(start), "goal": tuple(goal), "heading": float(heading)})
        return ResetResult(frame=obs, truth=_truth(self.cfg, info))

    def step(self, action_name: str) -> StepResult:
        if action_name not in ACTION_IDS:
            raise ValueError(f"unknown action {action_name!r}")
        obs, reward, terminated, truncated, info = self.env.step(ACTION_IDS[action_name])
        return StepResult(frame=obs, terminated=bool(terminated),
                          truncated=bool(truncated), reward=float(reward),
                          truth=_truth(self.cfg, info))

    def close(self) -> None:
        self.env.close()
