"""Fixed 8x8 maze geometry, independent of the renderer.

The layout is a spanning tree generated from a fixed seed and cached as a
sorted edge list with a SHA256 so the exact maze can be re-derived anywhere.
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import EnvConfig

Cell = tuple[int, int]


def build_layout(seed: int, rows: int = 8, cols: int = 8) -> tuple[tuple[Cell, Cell], ...]:
    """Recursive-backtracking spanning tree over the room grid."""
    rng = np.random.default_rng(seed)
    visited: set[Cell] = set()
    edges: list[tuple[Cell, Cell]] = []

    def visit(cell: Cell) -> None:
        visited.add(cell)
        i, j = cell
        orders = [(0, 1), (0, -1), (-1, 0), (1, 0)]
        neighbors: list[tuple[int, int]] = []
        while orders:
            neighbors.append(orders.pop(int(rng.integers(len(orders)))))
        for di, dj in neighbors:
            nxt = (i + di, j + dj)
            if not (0 <= nxt[0] < cols and 0 <= nxt[1] < rows) or nxt in visited:
                continue
            edges.append((cell, nxt))
            visit(nxt)

    visit((0, 0))
    return tuple(sorted((tuple(sorted((a, b))) for a, b in edges)))


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def heading_vector(heading: float) -> np.ndarray:
    """MiniWorld agent.dir: forward = (cos(dir), -sin(dir)) in the x/z plane."""
    return np.array([math.cos(heading), -math.sin(heading)], np.float64)


def heading_error(heading: float, start_xy, target_xy) -> float:
    dx = float(target_xy[0]) - float(start_xy[0])
    dz = float(target_xy[1]) - float(start_xy[1])
    desired = math.atan2(-dz, dx)
    return wrap_angle(desired - heading)


@dataclass(frozen=True)
class Rect:
    min_x: float
    max_x: float
    min_z: float
    max_z: float

    @property
    def area(self) -> float:
        return max(0.0, self.max_x - self.min_x) * max(0.0, self.max_z - self.min_z)

    def contains(self, x: float, z: float) -> bool:
        return self.min_x <= x <= self.max_x and self.min_z <= z <= self.max_z

    def overlap_area(self, other: "Rect") -> float:
        dx = min(self.max_x, other.max_x) - max(self.min_x, other.min_x)
        dz = min(self.max_z, other.max_z) - max(self.min_z, other.min_z)
        if dx <= 0.0 or dz <= 0.0:
            return 0.0
        return dx * dz


class MazeGeometry:
    def __init__(self, cfg: EnvConfig, *, edges=None):
        self.cfg = cfg
        self.edges = (build_layout(cfg.layout_seed, cfg.rows, cfg.cols)
                      if edges is None else tuple(edges))
        self.layout_sha256 = hashlib.sha256(
            repr(self.edges).encode()
        ).hexdigest()
        self.adjacency: dict[Cell, list[Cell]] = {}
        for a, b in self.edges:
            self.adjacency.setdefault(a, []).append(b)
            self.adjacency.setdefault(b, []).append(a)
        for cell in self.adjacency:
            self.adjacency[cell].sort()
        self.cells = [(i, j) for j in range(cfg.rows) for i in range(cfg.cols)]
        for cell in self.cells:
            self.adjacency.setdefault(cell, [])

        r, p = cfg.room_size, cfg.pitch
        self.room_rects = {
            (i, j): Rect(i * p, i * p + r, j * p, j * p + r) for i, j in self.cells
        }
        self.corridor_rects: list[Rect] = []
        for a, b in self.edges:
            (i1, j1), (i2, j2) = a, b
            if j1 == j2:
                lo, hi = min(i1, i2), max(i1, i2)
                self.corridor_rects.append(
                    Rect(lo * p + r, hi * p, j1 * p, j1 * p + r)
                )
            else:
                lo, hi = min(j1, j2), max(j1, j2)
                self.corridor_rects.append(
                    Rect(i1 * p, i1 * p + r, lo * p + r, hi * p)
                )
        self.walkable_rects = list(self.room_rects.values()) + self.corridor_rects
        self.walkable_area = sum(rect.area for rect in self.walkable_rects)

    # -- cell helpers -----------------------------------------------------
    def cell_center(self, cell: Cell) -> np.ndarray:
        i, j = cell
        p, r = self.cfg.pitch, self.cfg.room_size
        return np.array([i * p + r / 2.0, j * p + r / 2.0], np.float64)

    def nearest_cell(self, pos) -> Cell | None:
        p, r = self.cfg.pitch, self.cfg.room_size
        i = int(round((float(pos[0]) - r / 2.0) / p))
        j = int(round((float(pos[2]) - r / 2.0) / p))
        if 0 <= i < self.cfg.cols and 0 <= j < self.cfg.rows:
            return (i, j)
        return None

    def room_of(self, pos) -> Cell | None:
        for cell, rect in self.room_rects.items():
            if rect.contains(float(pos[0]), float(pos[2])):
                return cell
        return None

    def is_walkable(self, x: float, z: float) -> bool:
        return any(rect.contains(x, z) for rect in self.walkable_rects)

    def bfs_path(self, start: Cell, goal: Cell) -> list[Cell]:
        previous: dict[Cell, Cell | None] = {start: None}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            if cell == goal:
                break
            for nxt in self.adjacency[cell]:
                if nxt not in previous:
                    previous[nxt] = cell
                    queue.append(nxt)
        if goal not in previous:
            raise ValueError(f"{start} and {goal} are disconnected")
        path = [goal]
        while path[-1] != start:
            path.append(previous[path[-1]])  # type: ignore[arg-type]
        return path[::-1]

    def bfs_distance(self, start: Cell, goal: Cell) -> int:
        return len(self.bfs_path(start, goal)) - 1

    def layout_record(self) -> dict:
        return {
            "rows": self.cfg.rows,
            "cols": self.cfg.cols,
            "room_size": self.cfg.room_size,
            "gap": self.cfg.gap,
            "layout_seed": self.cfg.layout_seed,
            "edges": [[list(a), list(b)] for a, b in self.edges],
            "layout_sha256": self.layout_sha256,
            "walkable_area": self.walkable_area,
        }


# -- target visibility ----------------------------------------------------
def segment_hits_wall(p0, p1, wall_segs, eps: float = 1e-9) -> bool:
    """True if the x/z segment p0->p1 crosses any wall segment."""
    if wall_segs is None or len(wall_segs) == 0:
        return False
    segs = np.asarray(wall_segs, np.float64).reshape(-1, 2, 3)[:, :, [0, 2]]
    a = segs[:, 0, :]
    b = segs[:, 1, :]
    p = np.asarray([p0[0], p0[1]], np.float64)
    q = np.asarray([p1[0], p1[1]], np.float64)
    r = q - p
    s = b - a
    denom = r[0] * s[:, 1] - r[1] * s[:, 0]
    qp = a - p
    t_num = qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]
    u_num = qp[:, 0] * r[1] - qp[:, 1] * r[0]
    small = np.abs(denom) < 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        t = t_num / denom
        u = u_num / denom
    hit = (
        ~small
        & (t > eps)
        & (t < 1.0 - eps)
        & (u > eps)
        & (u < 1.0 - eps)
    )
    return bool(np.any(hit))


def visible_fraction(agent_xy, heading: float, target_xy, wall_segs,
                     fov_deg: float, box_radius: float = 0.4,
                     n_samples: int = 9) -> float:
    """Fraction of target sample points that are inside the FOV and unoccluded."""
    ax, az = float(agent_xy[0]), float(agent_xy[1])
    tx, tz = float(target_xy[0]), float(target_xy[1])
    half = math.radians(fov_deg) / 2.0
    offsets = [(0.0, 0.0)]
    if n_samples > 1:
        for k in range(n_samples - 1):
            ang = 2.0 * math.pi * k / (n_samples - 1)
            offsets.append((box_radius * 0.85 * math.cos(ang),
                            box_radius * 0.85 * math.sin(ang)))
    seen = 0
    for dx, dz in offsets:
        px, pz = tx + dx, tz + dz
        if abs(heading_error(heading, (ax, az), (px, pz))) > half:
            continue
        if segment_hits_wall((ax, az), (px, pz), wall_segs):
            continue
        seen += 1
    return seen / len(offsets)


def target_visible(agent_xy, heading: float, target_xy, wall_segs, cfg: EnvConfig,
                   box_radius: float = 0.4) -> bool:
    return (
        visible_fraction(agent_xy, heading, target_xy, wall_segs,
                         cfg.fov_deg, box_radius)
        >= cfg.min_visible_fraction
    )
