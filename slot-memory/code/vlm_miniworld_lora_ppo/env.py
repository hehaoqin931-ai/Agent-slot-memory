"""MiniWorld environment for the fixed 8x8 maze.

Actions are 0=left, 1=right, 2=forward. The training reward is
``beta * new_area / A_ref + goal_reward * first_success - step_penalty *
steps / episode_cap``; the native MiniWorld reward is reported separately and
never folded into training.
"""
from __future__ import annotations

import math

import numpy as np

from .config import EnvConfig
from .maze import MazeGeometry, Rect, target_visible, visible_fraction
from .rewards import AreaGrid, AreaTracker

ACTIONS = {"left": 0, "right": 1, "forward": 2}


def make_params(cfg: EnvConfig):
    from miniworld.params import DEFAULT_PARAMS

    params = DEFAULT_PARAMS.no_random()
    params.set("forward_step", cfg.forward_step)
    params.set("forward_drift", cfg.forward_drift)
    params.set("turn_step", cfg.turn_step_deg)
    return params


def _build_env_class():
    from miniworld.entity import Box
    from miniworld.envs.maze import Maze

    class FixedMazeEnv(Maze):
        # Set by ``configure`` before gym instantiation (gym only passes kwargs).
        cfg: EnvConfig = EnvConfig()
        geometry: MazeGeometry | None = None
        area_grid: AreaGrid | None = None

        def __init__(self, cfg: EnvConfig | None = None, **kwargs):
            if cfg is not None:
                type(self).configure(cfg)
            cfg = type(self).cfg
            self.geometry = type(self).geometry or MazeGeometry(cfg)
            self.area_grid = type(self).area_grid or AreaGrid(self.geometry, cfg.area_grid)
            self.area_tracker = AreaTracker(self.area_grid)
            self._placement: dict = {}
            self.discovered = False
            self.success = False
            self.reward_explore = 0.0
            self.reward_goal = 0.0
            self.reward_step = 0.0
            self._last_delta_area = 0.0
            super().__init__(
                num_rows=cfg.rows,
                num_cols=cfg.cols,
                room_size=cfg.room_size,
                max_episode_steps=cfg.episode_cap,
                params=make_params(cfg),
                domain_rand=False,
                **kwargs,
            )

        @classmethod
        def configure(cls, cfg: EnvConfig) -> None:
            cls.cfg = cfg
            cls.geometry = MazeGeometry(cfg)
            cls.area_grid = AreaGrid(cls.geometry, cfg.area_grid)

        def _gen_world(self):
            cfg, geom = self.cfg, self.geometry
            rooms = {}
            for j in range(cfg.rows):
                for i in range(cfg.cols):
                    min_x, min_z = i * cfg.pitch, j * cfg.pitch
                    rooms[(i, j)] = self.add_rect_room(
                        min_x=min_x,
                        max_x=min_x + cfg.room_size,
                        min_z=min_z,
                        max_z=min_z + cfg.room_size,
                        wall_tex="brick_wall",
                    )
            for a, b in geom.edges:
                (i1, j1), (i2, j2) = a, b
                room, neighbor = rooms[a], rooms[b]
                if j1 == j2:
                    self.connect_rooms(room, neighbor, min_z=room.min_z, max_z=room.max_z)
                else:
                    self.connect_rooms(room, neighbor, min_x=room.min_x, max_x=room.max_x)
            start = tuple(self._placement.get("start", (0, 0)))
            goal = tuple(self._placement.get("goal", (cfg.cols - 1, cfg.rows - 1)))
            heading = float(self._placement.get("heading", 0.0))
            start_xy = geom.cell_center(start)
            goal_xy = geom.cell_center(goal)
            self.box = self.place_entity(
                Box(color="red"), pos=np.array([goal_xy[0], 0.0, goal_xy[1]]), dir=0.0
            )
            self.place_agent(pos=np.array([start_xy[0], 0.0, start_xy[1]]), dir=heading)

        # -- reset -------------------------------------------------------
        def reset(self, *, seed=None, options=None):
            explicit = options is not None and len(options) > 0
            options = dict(options or {})
            start = tuple(options.get("start", (0, 0)))
            goal = tuple(options.get("goal", (self.cfg.cols - 1, self.cfg.rows - 1)))
            if start == goal:
                raise ValueError("start and goal must be different rooms")
            heading = float(options.get("heading", 0.0))
            step = math.radians(self.cfg.turn_step_deg)
            if abs(heading / step - round(heading / step)) > 1e-6:
                raise ValueError("heading must be an integer multiple of the turn step")
            self._placement = {"start": start, "goal": goal, "heading": heading}
            obs, info = super().reset(seed=seed, options=options)
            self.area_tracker.reset(self.agent.pos)
            self.discovered = bool(self.is_target_visible())
            self.success = False
            self.reward_explore = 0.0
            self.reward_goal = 0.0
            self.reward_step = 0.0
            self._last_delta_area = 0.0
            if explicit and self.discovered:
                raise ValueError("placement rejected: target visible from the start")
            return obs, self._info(info)

        # -- step --------------------------------------------------------
        def step(self, action):
            from miniworld.miniworld import MiniWorldEnv

            action = int(action)
            if action not in (0, 1, 2):
                raise ValueError(f"illegal action {action}")
            obs, native_reward, terminated, truncated, info = MiniWorldEnv.step(self, action)
            delta_area = self.area_tracker.update(self.agent.pos)
            self._last_delta_area = delta_area
            reward_explore = self.cfg.beta * delta_area / self.area_grid.a_ref
            self.reward_explore += reward_explore
            reward_step = -self.cfg.step_penalty / max(1, int(self.max_episode_steps))
            self.reward_step += reward_step
            visible = self.is_target_visible()
            self.discovered = self.discovered or visible
            reward_goal = 0.0
            if not truncated and not self.success and self.near(self.box):
                self.success = True
                terminated = True
                reward_goal = self.cfg.goal_reward
                self.reward_goal = reward_goal
            reward = reward_explore + reward_goal + reward_step
            return obs, reward, bool(terminated), bool(truncated), self._info(info)

        # -- queries -----------------------------------------------------
        @property
        def agent_xy(self) -> np.ndarray:
            return np.array([float(self.agent.pos[0]), float(self.agent.pos[2])], np.float64)

        @property
        def box_xy(self) -> np.ndarray:
            return np.array([float(self.box.pos[0]), float(self.box.pos[2])], np.float64)

        def visible_fraction(self) -> float:
            return visible_fraction(
                self.agent_xy,
                float(self.agent.dir),
                self.box_xy,
                self.wall_segs,
                self.cfg.fov_deg,
                box_radius=float(self.box.radius),
            )

        def is_target_visible(self) -> bool:
            return target_visible(
                self.agent_xy,
                float(self.agent.dir),
                self.box_xy,
                self.wall_segs,
                self.cfg,
                box_radius=float(self.box.radius),
            )

        def success_radius(self) -> float:
            return float(self.box.radius + self.agent.radius + 1.1 * self.max_forward_step)

        def info(self) -> dict:
            return self._info({})

        def _info(self, info: dict) -> dict:
            cell = self.geometry.nearest_cell(self.agent.pos)
            out = dict(info)
            out.update(
                {
                    "agent_xy": self.agent_xy.copy(),
                    "heading": float(self.agent.dir),
                    "cell": cell,
                    "target_visible": bool(self.is_target_visible()),
                    "discovered": bool(self.discovered),
                    "success": bool(self.success),
                    "delta_area": float(self._last_delta_area),
                    "reward_explore": float(self.reward_explore),
                    "reward_goal": float(self.reward_goal),
                    "reward_step": float(self.reward_step),
                    "coverage": float(self.area_tracker.coverage),
                    "start": tuple(self._placement["start"]),
                    "goal": tuple(self._placement["goal"]),
                }
            )
            return out

    return FixedMazeEnv


def env_class(cfg: EnvConfig):
    cls = _build_env_class()
    cls.configure(cfg)
    return cls


def make_env(cfg: EnvConfig):
    """Headless MiniWorld env with the fixed layout."""
    import sys

    if sys.platform == "linux":
        import pyglet

        pyglet.options["headless"] = True

    if cfg.action_mode == "junction":
        from .junction_env import junction_env_class
        cls = junction_env_class(cfg)
    else:
        cls = env_class(cfg)
    env = cls(cfg=cfg, obs_width=cfg.obs_size, obs_height=cfg.obs_size)
    return env
