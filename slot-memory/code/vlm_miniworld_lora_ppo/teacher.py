"""Target-blind BFS exploration teacher.

Before the red box is genuinely visible the teacher only uses the fixed room
graph, the agent's own pose and the visited set. The hidden goal position is
read exclusively after ``target_seen`` latches.

Movement follows a route of room centres and doorway midpoints: every doorway
is approached from the room centre, because the corridor jambs block an agent
that hugs a side wall (agent radius 0.4 m, doorway half-width 1.5 m).
"""
from __future__ import annotations

import math

import numpy as np

from .config import EnvConfig
from .maze import Cell, MazeGeometry, heading_error

LEFT, RIGHT, FORWARD = 0, 1, 2


class ExploreTeacher:
    def __init__(self, env, geometry: MazeGeometry, cfg: EnvConfig, rng: np.random.Generator):
        self.env = env
        self.geometry = geometry
        self.cfg = cfg
        self.rng = rng
        self.reset()

    def reset(self) -> None:
        self.visited: set[Cell] = set()
        self.cell: Cell | None = None
        self.route: list[np.ndarray] = []
        self.target: Cell | None = None
        self.target_seen = False
        self.blocked = 0
        self.last_pos = None
        self.last_action: int | None = None
        self.exhausted = False
        self.phase = "explore"
        self.scanning = False
        self.steps = 0
        self.discovery_step: int | None = None
        self.pending_scan: Cell | None = None
        self.scan_left = 0
        self.scan_dir = LEFT
        self._update_cell()

    # -- bookkeeping ---------------------------------------------------
    def _update_cell(self) -> None:
        cell = self.geometry.nearest_cell(self.env.agent.pos)
        if cell is None or cell == self.cell:
            return
        self.cell = cell
        if cell not in self.visited:
            self.visited.add(cell)
            self.pending_scan = cell
        if self.target is None or self.target in self.visited or self.phase != "explore":
            self.target = None
            self.route = []
        else:
            self.route = self._build_route(self.geometry.bfs_path(cell, self.target))

    def _after_step(self) -> None:
        if self.last_pos is None:
            return
        moved = float(np.linalg.norm(np.array(self.env.agent.pos) - self.last_pos)) > 1e-4
        if moved:
            self.blocked = 0
        elif self.last_action == FORWARD:
            self.blocked += 1
            if self.blocked >= self.cfg.stuck_limit:
                self.blocked = 0
                self.route = []

    def _dist(self, target_xy) -> float:
        return float(np.linalg.norm(self.env.agent_xy - target_xy))

    # -- routing -------------------------------------------------------
    def _build_route(self, path: list[Cell]) -> list[np.ndarray]:
        if not path:
            return []
        centres = [self.geometry.cell_center(c) for c in path]
        route = [centres[0]]
        for a, b in zip(centres, centres[1:]):
            route.append(0.5 * (a + b))
        route.append(centres[-1])
        return route

    def _align_tolerance(self) -> float:
        """Half a turn step: with coarse turns a finer target is unreachable."""
        step = math.radians(self.cfg.turn_step_deg) / 2.0
        return max(math.radians(self.cfg.navigation_align_deg), step)

    def _goto(self, target_xy) -> int:
        error = heading_error(float(self.env.agent.dir), self.env.agent_xy, target_xy)
        if abs(error) > self._align_tolerance():
            return LEFT if error > 0 else RIGHT
        return FORWARD

    def _follow_route(self) -> int | None:
        while self.route and self._dist(self.route[0]) <= self.cfg.route_tolerance:
            self.route.pop(0)
        if not self.route:
            return None
        return self._goto(self.route[0])

    def _plan_exploration(self) -> bool:
        candidates = [c for c in self.geometry.cells if c not in self.visited]
        if not candidates or self.cell is None:
            return False
        best_len, ties = 1 << 30, []
        for cell in candidates:
            length = self.geometry.bfs_distance(self.cell, cell)
            if length < best_len:
                best_len, ties = length, [cell]
            elif length == best_len:
                ties.append(cell)
        choice = ties[int(self.rng.integers(len(ties)))]
        self.target = choice
        self.route = self._build_route(self.geometry.bfs_path(self.cell, choice))
        return True

    # -- control -------------------------------------------------------
    def act(self) -> int | None:
        self._after_step()
        self.steps += 1
        self._update_cell()
        if not self.target_seen and self.env.is_target_visible():
            self.target_seen = True
            self.phase = "navigate"
            self.discovery_step = self.steps
            self.route = []
            self.target = None
            self.pending_scan = None
            self.scan_left = 0
        action = self._act_navigate() if self.target_seen else self._act_explore()
        self.scanning = action == LEFT and self.scan_left > 0
        self.last_action = action
        self.last_pos = np.array(self.env.agent.pos, np.float64)
        return action

    def _act_navigate(self) -> int | None:
        box = self.env.box_xy  # allowed: target_seen is latched
        if not self.route and self.target is None:
            goal = self.geometry.nearest_cell(self.env.box.pos)
            if goal is None or self.cell is None:
                return None
            self.target = goal
            self.route = self._build_route(self.geometry.bfs_path(self.cell, goal))
        waypoint = self._follow_route()
        if waypoint is None:
            return self._goto(box)
        return waypoint

    def _act_explore(self) -> int | None:
        if self.scan_left > 0:
            self.scan_left -= 1
            return self.scan_dir
        if self.pending_scan is not None:
            centre = self.geometry.cell_center(self.pending_scan)
            if self._dist(centre) > self.cfg.route_tolerance:
                return self._goto(centre)
            self.pending_scan = None
            self.scan_left = int(math.ceil(360.0 / self.cfg.turn_step_deg))
            # Alternate the sweep direction so demonstrations are not
            # dominated by an "always turn left" prior.
            self.scan_dir = LEFT if self.rng.random() < 0.5 else RIGHT
            return self.scan_dir
        waypoint = self._follow_route()
        if waypoint is not None:
            return waypoint
        if not self._plan_exploration():
            self.exhausted = True
            return None
        waypoint = self._follow_route()
        if waypoint is None:
            self.exhausted = True
            return None
        return waypoint
