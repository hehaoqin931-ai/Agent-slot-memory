"""Local manual UI backed by the actual JunctionMazeEnv (no LLM required).

All GL and HTTP operations run on the same thread for macOS Cocoa compatibility.
The optional map and node metadata are manual diagnostics, not agent inputs.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from .junction_env import junction_config, junction_env_class
from .exploration_map import ExplorationMap
from .maze import heading_error

HTML = Path(__file__).with_name("junction_ui.html")


class Game:
    def __init__(self):
        self.cfg = junction_config()
        self.env = junction_env_class(self.cfg)(cfg=self.cfg, obs_width=512, obs_height=512)
        self.rng = np.random.default_rng(20261201)
        self.problem = {"start": (0, 0), "goal": (7, 7)}
        self.reset()

    def reset(self, new=False):
        if new:
            cells = self.env.geometry.cells
            for _ in range(1000):
                start = cells[int(self.rng.integers(len(cells)))]
                goal = cells[int(self.rng.integers(len(cells)))]
                if start != goal and self.env.geometry.bfs_distance(start, goal) >= 6:
                    self.problem = {"start": start, "goal": goal}
                    try:
                        return self.reset()
                    except ValueError:
                        continue
            raise RuntimeError("could not sample a hidden target")
        start = self.problem["start"]
        neighbor = self.env.geometry.adjacency[start][0]
        geom = self.env.geometry
        heading = heading_error(0, geom.cell_center(start), geom.cell_center(neighbor))
        self.frame, self.info = self.env.reset(seed=0, options={**self.problem, "heading": heading})
        self.exploration = ExplorationMap(self.env.geometry, self.env.landmarks)
        self._update_exploration()
        self.done = False
        self.trail = [self.env.agent_xy.copy()]
        self.distance = 0.0
        self.physical = 0
        return self.state()

    def step(self, action):
        if self.done:
            return self.state()
        self.frame, reward, terminal, truncated, self.info = self.env.step(action)
        self._update_exploration()
        self.done = terminal or truncated
        self.distance += self.info["distance_m"]
        self.physical += self.info["physical_steps"]
        self.trail.append(self.env.agent_xy.copy())
        return self.state()

    def _update_exploration(self):
        self.exploration.update(self.env.agent, self.env.wall_segs)

    def restore(self, snapshot):
        """Resume manual navigation after a renderer update."""
        self.problem = {key: tuple(snapshot["problem"][key]) for key in ("start", "goal")}
        self.reset()
        self.env.agent.pos = np.asarray(snapshot["agent_pos"], dtype=float)
        self.env.agent.dir = float(snapshot["agent_dir"])
        self.env.step_count = int(snapshot["steps"])
        self.distance = float(snapshot["distance"])
        self.physical = int(snapshot["physical_steps"])
        self.trail = [np.asarray(point, dtype=float) for point in snapshot["trail"]]
        self.done = bool(snapshot.get("done", False))
        self.env.success = bool(snapshot.get("success", False))
        self.env.last_macro = {"stop_reason": snapshot["stop_reason"],
                               "distance_m": snapshot["last_distance"],
                               "physical_steps": 0, "crossed_cells": []}
        self.info = self.env.info()
        self.frame = self.env.render_obs()
        if "exploration" in snapshot:
            self.exploration.load_state(snapshot["exploration"])
        self._update_exploration()

    def state(self):
        stream = io.BytesIO()
        Image.fromarray(self.frame).save(stream, format="PNG")
        map_data, map_extent_m = self.exploration.render_png(self.env.agent_xy, self.env.agent.dir)
        return {"image": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(),
                "steps": self.env.step_count, "done": self.done, "success": self.env.success,
                "distance": round(self.distance, 2), "last_distance": round(self.info["distance_m"], 2),
                "physical_steps": self.physical, "stop_reason": self.info["stop_reason"],
                "exploration_map": "data:image/png;base64," + base64.b64encode(map_data).decode(),
                "explored_m2": round(float(self.exploration.seen.sum()) * .01, 1),
                "map_resolution_m": .1, "map_extent_m": map_extent_m}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--resume", type=Path, help="saved manual game state")
    args=parser.parse_args()
    game=Game()
    if args.resume:
        game.restore(json.loads(args.resume.read_text()))

    class Handler(BaseHTTPRequestHandler):
        def respond(self, body, content_type, status=200):
            data=body.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                return self.respond(HTML.read_text(), "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self.respond(json.dumps(game.state()), "application/json")
            self.respond("Not found", "text/plain", 404)

        def do_POST(self):
            try:
                payload=json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/api/step":
                    action=payload.get("action")
                    if type(action) is not int or action not in (0,1,2):
                        raise ValueError("action must be 0, 1, or 2")
                    result=game.step(action)
                elif self.path == "/api/reset":
                    result=game.reset(new=bool(payload.get("new", False)))
                else:
                    return self.respond("Not found", "text/plain", 404)
                self.respond(json.dumps(result), "application/json")
            except (ValueError, RuntimeError) as exc:
                self.respond(json.dumps({"error":str(exc)}), "application/json", 400)

        def log_message(self, fmt, *args):
            pass

    server=HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"MiniWorld junction UI ready: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        game.env.close()


if __name__ == "__main__":
    main()
