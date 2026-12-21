"""Persistent top-down record of ground and landmarks seen by one camera.

Only visible, walkable ground samples are written. Wall lines occlude rays,
unseen maze geometry is never painted, and the hidden goal is never serialized.
Map resolution is 0.1 m per pixel.
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image, ImageDraw

from .junction_env import _glyph
from .maze import wrap_angle

PIXEL_M = 0.1
UNKNOWN = (23, 32, 41)
EXPLORED = (89, 134, 124)
PLAYER = (255, 255, 255)


class ExplorationMap:
    def __init__(self, geometry, landmarks):
        self.geometry = geometry
        self.landmarks = landmarks
        self.xmax = max(r.max_x for r in geometry.walkable_rects)
        self.zmax = max(r.max_z for r in geometry.walkable_rects)
        self.nx = int(math.ceil(self.xmax / PIXEL_M))
        self.nz = int(math.ceil(self.zmax / PIXEL_M))
        self.seen = np.zeros((self.nz, self.nx), dtype=bool)
        self.seen_landmarks: set[tuple[int, int]] = set()
        self._x = (np.arange(self.nx) + .5) * PIXEL_M
        self._z = (np.arange(self.nz) + .5) * PIXEL_M
        self._xx, self._zz = np.meshgrid(self._x, self._z)
        self._walkable = self._build_walkable()

    def _build_walkable(self):
        result = np.zeros((self.nz, self.nx), dtype=bool)
        for rect in self.geometry.walkable_rects:
            result |= ((self._xx >= rect.min_x) & (self._xx <= rect.max_x)
                       & (self._zz >= rect.min_z) & (self._zz <= rect.max_z))
        return result

    @staticmethod
    def _cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    def _visibility_rays(self, camera_xy, heading, horizontal_half_fov, wall_segs):
        """Return angular ray limits to the first wall or map edge."""
        step = math.radians(.25)
        rel = np.linspace(-horizontal_half_fov, horizontal_half_fov,
                          max(2, math.ceil(2 * horizontal_half_fov / step) + 1))
        # Include rays aimed at every wall endpoint, so a narrow edge cannot
        # disappear between regular angular samples.
        walls = np.asarray(wall_segs, dtype=float).reshape(-1, 2, 3)[:, :, (0, 2)]
        v = walls - np.asarray(camera_xy)[None, None, :]
        bearings = np.arctan2(v[:, :, 1], v[:, :, 0]) - heading
        bearings = (bearings + math.pi) % (2 * math.pi) - math.pi
        endpoint_angles = bearings[(bearings >= -horizontal_half_fov - 1e-8)
                                   & (bearings <= horizontal_half_fov + 1e-8)]
        rel = np.unique(np.clip(np.concatenate((rel, endpoint_angles,
                                               endpoint_angles - 1e-7,
                                               endpoint_angles + 1e-7)),
                                -horizontal_half_fov, horizontal_half_fov))
        angles = rel + heading
        directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)

        bounds = np.empty(len(directions), dtype=float)
        for axis, max_value in ((0, self.xmax), (1, self.zmax)):
            origin = camera_xy[axis]
            d = directions[:, axis]
            with np.errstate(divide="ignore", invalid="ignore"):
                far = np.where(d > 1e-12, (max_value-origin)/d,
                               np.where(d < -1e-12, -origin/d, np.inf))
            bounds = far if axis == 0 else np.minimum(bounds, far)
        bounds = np.minimum(bounds, 80.0)

        if len(walls):
            starts = walls[:, 0]
            segments = walls[:, 1] - walls[:, 0]
            offsets = starts - camera_xy
            denom = self._cross(directions[:, None, :], segments[None, :, :])
            valid_denom = np.abs(denom) > 1e-10
            safe = np.where(valid_denom, denom, 1.0)
            ray_t = self._cross(offsets[None, :, :], segments[None, :, :]) / safe
            wall_u = self._cross(offsets[None, :, :], directions[:, None, :]) / safe
            hit = (valid_denom & (ray_t > .02) & (wall_u >= -1e-8)
                   & (wall_u <= 1+1e-8) & (ray_t < bounds[:, None]))
            wall_distance = np.min(np.where(hit, ray_t, np.inf), axis=1)
            bounds = np.minimum(bounds, wall_distance)
        return rel, bounds

    def _point_in_camera(self, point, height, camera_xy, camera_height,
                         heading, camera_elevation, hfov, vfov, walls):
        dx, dz = np.asarray(point, dtype=float) - camera_xy
        distance = math.hypot(dx, dz)
        if distance < .04 or distance > 80.0:
            return False
        bearing = math.atan2(dz, dx)
        if abs(wrap_angle(bearing - heading)) > hfov + 1e-8:
            return False
        elevation = math.atan2(height - camera_height, distance)
        if abs(elevation - camera_elevation) > vfov + 1e-8:
            return False
        from .maze import segment_hits_wall
        return not segment_hits_wall(camera_xy, point, walls)

    def update(self, agent, wall_segs):
        """Accumulate visible ground and floor/wall landmark observations."""
        camera = np.asarray(agent.cam_pos, dtype=float)
        camera_xy = camera[[0, 2]]
        camdir = np.asarray(agent.cam_dir, dtype=float)
        heading = math.atan2(camdir[2], camdir[0])
        camera_elevation = math.atan2(camdir[1], math.hypot(camdir[0], camdir[2]))
        vfov = math.radians(float(agent.cam_fov_y)) / 2
        aspect = self.nx / self.nz
        hfov = math.atan(math.tan(vfov) * aspect)
        rel, max_distance = self._visibility_rays(camera_xy, heading, hfov, wall_segs)

        dx, dz = self._xx - camera_xy[0], self._zz - camera_xy[1]
        radius = np.hypot(dx, dz)
        bearing = np.arctan2(dz, dx)
        relative = (bearing - heading + math.pi) % (2*math.pi) - math.pi
        in_fov = (relative >= rel[0]-1e-8) & (relative <= rel[-1]+1e-8)
        ray_distance = np.interp(relative.ravel(), rel, max_distance).reshape(relative.shape)
        ground_elevation = np.arctan2(-float(camera[1]), np.maximum(radius, 1e-9))
        in_vfov = np.abs(ground_elevation - camera_elevation) <= vfov + 1e-8
        visible = (self._walkable & in_fov & in_vfov & (radius >= .04)
                   & (radius <= ray_distance + PIXEL_M*.4))
        self.seen |= visible

        walls = np.asarray(wall_segs).reshape(-1, 2, 3)
        room_size = self.geometry.cfg.room_size
        for cell, marker in self.landmarks.items():
            x, z = self.geometry.cell_center(cell)
            points = [(x, z), (x-1.076, z), (x+1.076, z),
                      (x, z-1.076), (x, z+1.076)]
            if any(self._point_in_camera(p, .008, camera_xy, camera[1], heading,
                                         camera_elevation, hfov, vfov, walls)
                   for p in points):
                self.seen_landmarks.add(cell)
                continue
            half = room_size / 2 - .02
            for ox, oz in ((1,0),(-1,0),(0,1),(0,-1)):
                if (cell[0]+ox, cell[1]+oz) in self.geometry.adjacency[cell]:
                    continue
                p = (x + ox*half, z + oz*half)
                if self._point_in_camera(p, .85, camera_xy, camera[1], heading,
                                         camera_elevation, hfov, vfov, walls):
                    self.seen_landmarks.add(cell)
                    break

    def render_png(self, agent_xy, heading):
        """Render every sighting in a dynamically fitted, agent-centered frame."""
        agent_x, agent_z = map(float, agent_xy)
        sin_h, cos_h = math.sin(heading), math.cos(heading)
        iz, ix = np.nonzero(self.seen)
        world_x = (ix + .5) * PIXEL_M
        world_z = (iz + .5) * PIXEL_M
        dx, dz = world_x-agent_x, world_z-agent_z
        seen_right = dx*sin_h + dz*cos_h
        seen_forward = dx*cos_h - dz*sin_h
        if self.seen_landmarks:
            landmark_cells = list(self.seen_landmarks)
            coords = np.asarray([self.geometry.cell_center(c) for c in landmark_cells])
            mdx, mdz = coords[:,0]-agent_x, coords[:,1]-agent_z
            seen_right = np.concatenate((seen_right, mdx*sin_h+mdz*cos_h))
            seen_forward = np.concatenate((seen_forward, mdx*cos_h-mdz*sin_h))
        # Include a small margin around every sighting and the centered arrow.
        seen_extent = (float(np.max(np.abs(np.concatenate((seen_right, seen_forward)))))
                       if seen_right.size else 0.0)
        half_m = max(6.0, seen_extent + 1.0)
        half_m = math.ceil(half_m / PIXEL_M) * PIXEL_M
        half = round(half_m / PIXEL_M)
        out_size = 2*half + 1
        yy, xx = np.mgrid[0:out_size, 0:out_size]
        right = (xx-half) * PIXEL_M
        forward = (half-yy) * PIXEL_M
        # Convert the ego-oriented screen samples back into the maze grid.
        sample_x = agent_x + right*sin_h + forward*cos_h
        sample_z = agent_z + right*cos_h - forward*sin_h
        src_x = np.floor(sample_x / PIXEL_M).astype(int)
        src_z = np.floor(sample_z / PIXEL_M).astype(int)
        in_bounds = ((src_x >= 0) & (src_x < self.nx)
                     & (src_z >= 0) & (src_z < self.nz))
        pixels = np.empty((out_size, out_size, 3), dtype=np.uint8)
        pixels[:] = UNKNOWN
        valid = np.where(in_bounds)
        visible = self.seen[src_z[valid], src_x[valid]]
        pixels[valid[0][visible], valid[1][visible]] = EXPLORED
        image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image)
        radius = .38 / PIXEL_M
        for cell in self.seen_landmarks:
            marker = self.landmarks[cell]
            x, z = self.geometry.cell_center(cell)
            dx, dz = x-agent_x, z-agent_z
            cx = half + (dx*sin_h + dz*cos_h) / PIXEL_M
            cy = half - (dx*cos_h - dz*sin_h) / PIXEL_M
            rgb = tuple(round(c*255) for c in marker["rgb"])
            draw.rectangle((cx-radius, cy-radius, cx+radius, cy+radius), fill=rgb)
            for polygon in _glyph(marker["shape"]):
                coords = [(cx+radius*u, cy+radius*v) for u,v in polygon]
                draw.polygon(coords, fill=(255,255,255))
        # MiniWorld forward is (cos(dir), -sin(dir)). The ego map rotates
        # this vector to screen-up, so the triangle always points upward.
        cx = cy = half
        draw.polygon([(cx,cy-5),(cx+3,cy+3),(cx-3,cy+3)], fill=PLAYER)
        stream = io.BytesIO()
        image.save(stream, format="PNG", optimize=True)
        return stream.getvalue(), 2*half_m

    def save_state(self):
        packed = np.packbits(self.seen.ravel(), bitorder="little").tobytes()
        return {"resolution_m": PIXEL_M, "nx": self.nx, "nz": self.nz,
                "seen_bits": base64.b64encode(packed).decode("ascii"),
                "seen_landmarks": [list(c) for c in sorted(self.seen_landmarks)]}

    def load_state(self, state):
        if (float(state["resolution_m"]) != PIXEL_M
                or int(state["nx"]) != self.nx or int(state["nz"]) != self.nz):
            raise ValueError("saved exploration map geometry does not match this maze")
        packed = np.frombuffer(base64.b64decode(state["seen_bits"]), dtype=np.uint8)
        bits = np.unpackbits(packed, bitorder="little")[:self.seen.size]
        self.seen[:] = bits.reshape(self.seen.shape).astype(bool)
        known = set(self.landmarks)
        self.seen_landmarks = {tuple(map(int, c)) for c in state["seen_landmarks"]} & known
