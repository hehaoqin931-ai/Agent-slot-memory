"""Fixed-distance actions with node landmarks on the original MiniWorld maze.

Landmarks are render-only surfaces, never collision entities. One external
step is one decision, regardless of the number of physical movement substeps.
No node identifier or map is added to the RGB observation.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .config import EnvConfig
from .maze import heading_vector

PALETTE = (
    ("blue", (0.12, 0.48, 0.95)), ("gold", (0.98, 0.76, 0.12)),
    ("teal", (0.05, 0.78, 0.68)), ("purple", (0.65, 0.35, 0.95)),
    ("orange", (1.0, 0.48, 0.12)), ("pink", (0.95, 0.42, 0.72)),
    ("lime", (0.55, 0.85, 0.12)), ("sky", (0.28, 0.82, 1.0)),
)
SHAPES = ("circle", "diamond", "cross", "star", "four_dots", "ring", "square", "triangle")


def junction_config(**kwargs):
    cfg = replace(EnvConfig(), **{"action_mode": "junction", "turn_step_deg": 90.0,
                                  "scan_turns": 4, "room_step": True, **kwargs})
    return replace(cfg, forward_step=cfg.pitch)


def node_kind(geometry, cell):
    neighbors = geometry.adjacency[cell]
    if len(neighbors) <= 1:
        return "dead_end"
    if len(neighbors) >= 3:
        return "junction"
    a, b = neighbors
    return "corridor" if (a[0] - cell[0], a[1] - cell[1]) == (
        cell[0] - b[0], cell[1] - b[1]) else "corner"


def landmark_records(geometry):
    records = {}
    for cell in geometry.cells:
        kind = node_kind(geometry, cell)
        if kind == "corridor":
            continue
        index = len(records)
        color, rgb = PALETTE[index % len(PALETTE)]
        shape = SHAPES[index // len(PALETTE)]
        records[cell] = {"id": f"N{index + 1:02d}", "kind": kind,
                         "color": color, "rgb": rgb, "shape": shape}
    return records


def next_cell(cell, heading):
    dx, dz = np.rint(heading_vector(heading)).astype(int)
    return cell[0] + int(dx), cell[1] + int(dz)


def straight_route(geometry, cell, heading, goal):
    """Never turn, skip only straight degree-two cells, stop before a wall."""
    route = []
    for _ in range(len(geometry.cells)):
        nxt = next_cell(cell, heading)
        if nxt not in geometry.adjacency[cell]:
            return route
        route.append(nxt)
        if nxt == goal or node_kind(geometry, nxt) != "corridor":
            return route
        cell = nxt
    raise RuntimeError("unexpected nonterminating straight corridor")


def _glyph(shape):
    """Filled polygons in local [-1,1] coordinates; no labels or numbers."""
    def disk(cx, cy, radius, count=24):
        return [(cx + radius * math.cos(t * 2 * math.pi / count),
                 cy + radius * math.sin(t * 2 * math.pi / count)) for t in range(count)]
    if shape == "circle":
        return [disk(0, 0, 0.8)]
    if shape == "diamond":
        return [[(0, -0.95), (0.95, 0), (0, 0.95), (-0.95, 0)]]
    if shape == "cross":
        return [[(-.25, -.9), (.25, -.9), (.25, .9), (-.25, .9)],
                [(-.9, -.25), (.9, -.25), (.9, .25), (-.9, .25)]]
    if shape == "star":
        pts = [(math.cos(k * math.pi / 5) * (0.95 if k % 2 == 0 else .4),
                math.sin(k * math.pi / 5) * (0.95 if k % 2 == 0 else .4)) for k in range(10)]
        return [[(0, 0), pts[k], pts[(k + 1) % 10]] for k in range(10)]
    if shape == "four_dots":
        return [disk(x, y, .29) for x in (-.5, .5) for y in (-.5, .5)]
    if shape == "ring":
        return [[(.9 * math.cos(t), .9 * math.sin(t)),
                 (.9 * math.cos(t + math.pi / 16), .9 * math.sin(t + math.pi / 16)),
                 (.55 * math.cos(t + math.pi / 16), .55 * math.sin(t + math.pi / 16)),
                 (.55 * math.cos(t), .55 * math.sin(t))] for t in np.arange(32) * math.pi / 16]
    if shape == "square":
        return [[(-.8, -.8), (.8, -.8), (.8, .8), (-.8, .8)]]
    return [[(0, .95), (-.9, -.7), (.9, -.7)]]


def _landmark_image(marker, floor=False, size=256):
    """Color and glyphs share one raster, so their depths cannot diverge."""
    from PIL import Image, ImageDraw

    rgb = tuple(round(c * 255) for c in marker["rgb"])
    image = Image.new("RGB", (size, size), rgb)
    draw = ImageDraw.Draw(image)
    centers = ((-.78, 0), (.78, 0), (0, -.78), (0, .78)) if floor else ((0, 0),)
    scale = .16 if floor else .76
    for cx, cy in centers:
        for poly in _glyph(marker["shape"]):
            points = [((cx + scale*u + 1) * (size-1)/2,
                       (1 - cy - scale*v) * (size-1)/2) for u,v in poly]
            draw.polygon(points, fill=(255, 255, 255))
    return image


def draw_landmarks(geometry, landmarks, texture_cache):
    from pyglet import gl, image

    gl.glPushAttrib(gl.GL_ALL_ATTRIB_BITS)
    gl.glEnable(gl.GL_TEXTURE_2D)
    gl.glDisable(gl.GL_LIGHTING)
    gl.glDisable(gl.GL_CULL_FACE)
    gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
    gl.glPolygonOffset(-1.0, -1.0)
    gl.glTexEnvi(gl.GL_TEXTURE_ENV, gl.GL_TEXTURE_ENV_MODE, gl.GL_REPLACE)

    def panel(points, marker, floor=False):
        key = (marker["id"], floor)
        if key not in texture_cache:
            bitmap = _landmark_image(marker, floor)
            texture_cache[key] = image.ImageData(bitmap.width, bitmap.height, "RGB",
                                                 bitmap.tobytes(), pitch=-bitmap.width*3).get_texture()
        texture = texture_cache[key]
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture.id)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glBegin(gl.GL_QUADS)
        for (u,v), point in zip(((0,0),(1,0),(1,1),(0,1)), points):
            gl.glTexCoord2f(u,v)
            gl.glVertex3f(*point)
        gl.glEnd()

    for cell, marker in landmarks.items():
        x, z = geometry.cell_center(cell)
        half = geometry.cfg.room_size * .46
        panel([(x-half,.008,z-half),(x+half,.008,z-half),
               (x+half,.008,z+half),(x-half,.008,z+half)], marker, floor=True)
        # Only real solid walls carry plaques. No geometry floats in an exit.
        for dx, dz in ((1,0),(-1,0),(0,1),(0,-1)):
            if (cell[0]+dx,cell[1]+dz) in geometry.adjacency[cell]:
                continue
            px=x+dx*(geometry.cfg.room_size/2-.02)
            pz=z+dz*(geometry.cfg.room_size/2-.02)
            size=.4
            def wall(u,v):
                return (px+dz*u,.85+v,pz+dx*u)
            panel([wall(-size,-size),wall(size,-size),wall(size,size),wall(-size,size)], marker)
    gl.glPopAttrib()


def junction_env_class(cfg):
    from .env import env_class

    cfg.validate()
    base = env_class(cfg)

    class JunctionMazeEnv(base):
        def _gen_world(self):
            self.landmarks = landmark_records(self.geometry)
            if not hasattr(self, "_marker_textures"):
                self._marker_textures = {}
            self.last_macro = {"stop_reason": "reset", "distance_m": 0.0,
                               "physical_steps": 0, "crossed_cells": []}
            super()._gen_world()

        def _render_world(self, frame_buffer, render_agent):
            from pyglet import gl
            gl.glCallList(1)
            draw_landmarks(self.geometry, self.landmarks, self._marker_textures)
            for ent in self.entities:
                if not ent.is_static and ent is not self.agent:
                    ent.render()
            if render_agent:
                self.agent.render()
            return frame_buffer.resolve()

        def reset(self, *, seed=None, options=None):
            obs, info = super().reset(seed=seed, options=options)
            # Look down enough to see the local floor cue at every node,
            # without inserting an observation overlay or a fourth action.
            self.agent.cam_pitch = -30.0
            return self.render_obs(), info

        def _room_step(self):
            """One all-or-nothing room transition in the current heading.

            FORWARD crosses a doorway and lands exactly on the neighbouring
            room centre, or it stays put when no doorway is ahead. That keeps
            the marked maze a clean 4-neighbour grid even on a 1024-step cap.
            """
            cell = self.geometry.nearest_cell(self.agent.pos)
            target = next_cell(cell, float(self.agent.dir))
            if target not in self.geometry.adjacency[cell]:
                return 0.0, 0.0, 0, [], "blocked"
            start = self.agent.pos.copy()
            target_xy = self.geometry.cell_center(target)
            remaining = float(np.linalg.norm(target_xy - self.agent_xy))
            distance = delta_area = 0.0
            micro = 0
            while remaining > 1e-7:
                step = min(.125, remaining)
                before = self.agent.pos.copy()
                if not self.move_agent(step, 0.0):
                    self.agent.pos[0] = float(start[0])
                    self.agent.pos[2] = float(start[2])
                    return 0.0, 0.0, 0, [], "blocked"
                micro += 1
                distance += float(np.linalg.norm(self.agent.pos - before))
                delta_area += self.area_tracker.update(self.agent.pos)
                self.discovered = self.discovered or self.is_target_visible()
                remaining -= step
                # The target box occupies the goal-room centre and is solid for
                # move_agent, so a full walk-to-centre would always collide and
                # snap back. Success is proximity to the box, checked per
                # substep exactly like the continuous action mode.
                if (target == self._placement["goal"]
                        and np.linalg.norm(self.agent_xy - self.box_xy) < self.success_radius()):
                    self.success = True
                    return distance, delta_area, micro, [target], "goal"
            # Collision resolution can leave sub-centimetre drift; snap so the
            # next room step starts from an exact centre.
            self.agent.pos[0] = float(target_xy[0])
            self.agent.pos[2] = float(target_xy[1])
            delta_area += self.area_tracker.update(self.agent.pos)
            self.discovered = self.discovered or self.is_target_visible()
            if (target == self._placement["goal"]
                    and np.linalg.norm(self.agent_xy - self.box_xy) < self.success_radius()):
                self.success = True
                return distance, delta_area, micro, [target], "goal"
            return distance, delta_area, micro, [target], "moved"

        def step(self, action):
            action = int(action)
            if action not in (0, 1, 2):
                raise ValueError(f"illegal action {action}")
            if self.success or self.step_count >= self.max_episode_steps:
                raise RuntimeError("episode finished; reset before stepping")
            self.step_count += 1
            distance, delta_area, micro = 0.0, 0.0, 0
            crossed = []
            reason = "turned"
            if action in (0, 1):
                self.turn_agent(self.cfg.turn_step_deg if action == 0 else -self.cfg.turn_step_deg)
                angle_step = math.radians(self.cfg.turn_step_deg)
                self.agent.dir = round(self.agent.dir / angle_step) * angle_step
            elif self.cfg.room_step:
                distance, delta_area, micro, crossed, reason = self._room_step()
            else:
                remaining = float(self.cfg.forward_step)
                previous_cell = self.geometry.room_of(self.agent.pos)
                reason = "moved"
                while remaining > 1e-7:
                    step = min(.125, remaining)
                    before = self.agent.pos.copy()
                    if not self.move_agent(step, 0.0):
                        reason = "partial_blocked" if distance > 0 else "blocked"
                        break
                    micro += 1
                    distance += float(np.linalg.norm(self.agent.pos - before))
                    delta_area += self.area_tracker.update(self.agent.pos)
                    self.discovered = self.discovered or self.is_target_visible()
                    cell = self.geometry.room_of(self.agent.pos)
                    if cell is not None and cell != previous_cell:
                        crossed.append(cell)
                        previous_cell = cell
                    if (cell == self._placement["goal"]
                            and np.linalg.norm(self.agent_xy-self.box_xy) < self.success_radius()):
                        self.success = True
                        reason = "goal"
                        break
                    remaining -= step
            self.discovered = self.discovered or self.is_target_visible()
            self._last_delta_area = delta_area
            explore = self.cfg.beta * delta_area / self.area_grid.a_ref
            cost = -self.cfg.step_penalty / self.max_episode_steps
            goal_reward = self.cfg.goal_reward if self.success else 0.0
            self.reward_explore += explore
            self.reward_step += cost
            self.reward_goal += goal_reward
            self.last_macro = {"stop_reason": reason, "distance_m": distance,
                               "physical_steps": micro, "crossed_cells": crossed}
            truncated = self.step_count >= self.max_episode_steps and not self.success
            return self.render_obs(), explore + cost + goal_reward, bool(self.success), bool(truncated), self._info({})

        def success_radius(self):
            # Preserve the previous goal proximity when changing action length.
            return float(self.box.radius + self.agent.radius + 1.1 * .5)

        def _info(self, info):
            out = super()._info(info)
            out.update(getattr(self, "last_macro", {}))
            cell = self.geometry.nearest_cell(self.agent.pos)
            out["node"] = getattr(self, "landmarks", {}).get(cell)
            out["action_mode"] = "junction"
            return out

    return JunctionMazeEnv
