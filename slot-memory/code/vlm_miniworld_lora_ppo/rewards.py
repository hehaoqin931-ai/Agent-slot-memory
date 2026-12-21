"""Exploration-area reward on a global ground grid.

The reward is the first-visit area of the agent's own footprint cell, measured
against the fixed walkable area of the maze (rooms plus connectors). It is a
discrete approximation, not a swept-area integral.
"""
from __future__ import annotations

import numpy as np

from .maze import Cell, MazeGeometry


class AreaGrid:
    def __init__(self, geometry: MazeGeometry, grid: float):
        assert grid > 0.0
        self.geometry = geometry
        self.grid = float(grid)
        min_x = min(r.min_x for r in geometry.walkable_rects)
        max_x = max(r.max_x for r in geometry.walkable_rects)
        min_z = min(r.min_z for r in geometry.walkable_rects)
        max_z = max(r.max_z for r in geometry.walkable_rects)
        self.min_x, self.min_z = min_x, min_z
        self.nx = int(np.ceil((max_x - min_x) / grid)) + 1
        self.nz = int(np.ceil((max_z - min_z) / grid)) + 1
        areas = np.zeros((self.nx, self.nz), np.float64)
        for rect in geometry.walkable_rects:
            i0 = max(0, int(np.floor((rect.min_x - min_x) / grid)))
            i1 = min(self.nx - 1, int(np.floor((rect.max_x - min_x) / grid)))
            j0 = max(0, int(np.floor((rect.min_z - min_z) / grid)))
            j1 = min(self.nz - 1, int(np.floor((rect.max_z - min_z) / grid)))
            for i in range(i0, i1 + 1):
                x0 = min_x + i * grid
                x1 = x0 + grid
                ox = min(x1, rect.max_x) - max(x0, rect.min_x)
                if ox <= 0.0:
                    continue
                for j in range(j0, j1 + 1):
                    z0 = min_z + j * grid
                    z1 = z0 + grid
                    oz = min(z1, rect.max_z) - max(z0, rect.min_z)
                    if oz > 0.0:
                        areas[i, j] += ox * oz
        self.cell_area = areas
        self.a_ref = float(areas.sum())
        assert self.a_ref > 0.0

    def cell_id(self, pos) -> Cell | None:
        i = int(np.floor((float(pos[0]) - self.min_x) / self.grid))
        j = int(np.floor((float(pos[2]) - self.min_z) / self.grid))
        if 0 <= i < self.nx and 0 <= j < self.nz:
            return (i, j)
        return None

    def area_of(self, cell: Cell | None) -> float:
        if cell is None:
            return 0.0
        return float(self.cell_area[cell])


class AreaTracker:
    """First-visit area accumulator for one episode."""

    def __init__(self, grid: AreaGrid):
        self.grid = grid
        self.visited: set[Cell] = set()
        self.accumulated = 0.0

    def reset(self, initial_pos) -> None:
        self.visited = set()
        self.accumulated = 0.0
        cell = self.grid.cell_id(initial_pos)
        if cell is not None:
            self.visited.add(cell)

    def update(self, pos) -> float:
        cell = self.grid.cell_id(pos)
        if cell is None or cell in self.visited:
            return 0.0
        self.visited.add(cell)
        area = self.grid.area_of(cell)
        self.accumulated += area
        return area

    @property
    def coverage(self) -> float:
        return self.accumulated / self.grid.a_ref
