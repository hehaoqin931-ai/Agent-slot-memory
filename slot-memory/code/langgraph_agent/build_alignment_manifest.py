"""Capture labeled MiniWorld frames for the T2.6 offline alignment probe.

Pose labels are written for offline calibration only; runtime slot memory never
reads them. Frames are split by capture trajectory so repeated poses cannot
leak across calibration and evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = {"junction": "T-junction", "dead_end": "dead end",
         "corner": "corner", "corridor": "corridor"}


def _trajectories(geometry, count, length, rng):
    trajectories = []
    for _ in range(count):
        cell = rng.choice(geometry.cells)
        trajectory = []
        for _ in range(length):
            neighbors = geometry.adjacency[cell]
            if not neighbors:
                break
            nxt = rng.choice(neighbors)
            start, end = geometry.cell_center(cell), geometry.cell_center(nxt)
            heading = math.atan2(-(end[1] - start[1]), end[0] - start[0])
            trajectory.append((cell, heading))
            cell = nxt
        trajectories.append(trajectory)
    return trajectories


def _labels(env, cell, heading, marks, node_kind, next_cell):
    geometry = env.geometry
    labels = [KINDS[node_kind(geometry, cell)]]
    if next_cell(cell, heading) not in geometry.adjacency[cell]:
        labels.append("blocked wall ahead")
    if env.is_target_visible():
        labels.append("red cube")
    marker = marks.get(cell)
    if marker is not None:
        labels.append(f"{marker['color']} {marker['shape']}")
    return labels


def _repeat_pairs(frames, split):
    poses = Counter((tuple(row["room_cell"]), row["heading_quadrant"])
                    for row in frames if row["split"] == split)
    return sum(count > 1 for count in poses.values())


def capture(output, trajectories, length, seed, layout_seed, goal):
    from vlm_miniworld_lora_ppo.env import make_env
    from vlm_miniworld_lora_ppo.junction_env import (
        junction_config, landmark_records, next_cell, node_kind)

    cfg = junction_config(layout_seed=layout_seed)
    env = make_env(cfg)
    try:
        env.reset(options={"start": (0, 0), "goal": goal, "heading": 0.0})
        marks = landmark_records(env.geometry)
        rng = random.Random(seed)
        paths = _trajectories(env.geometry, trajectories, length, rng)
        order = list(range(len(paths)))
        rng.shuffle(order)
        calibration = set(order[: len(order) // 2])
        image_dir = output / "frames"
        image_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, path in enumerate(paths):
            split = "calibration" if index in calibration else "evaluation"
            for cell, heading in path:
                if tuple(cell) == goal:
                    continue
                x, z = env.geometry.cell_center(cell)
                env.agent.pos = np.array([x, 0.0, z], dtype=float)
                env.agent.dir = float(heading)
                frame = env.render_obs()
                name = f"frames/{len(rows):04d}.png"
                Image.fromarray(frame).save(output / name)
                rows.append({
                    "image": name,
                    "room_cell": [int(cell[0]), int(cell[1])],
                    "heading_quadrant": int(round(heading / (math.pi / 2))) % 4,
                    "visible_landmarks": _labels(
                        env, cell, heading, marks, node_kind, next_cell),
                    "split": split,
                })
    finally:
        env.close()
    return rows


def build(output, trajectories=20, length=10, seed=20261211,
          layout_seed=20261119, goal=(4, 4)):
    output = Path(output)
    rows = capture(output, trajectories, length, seed, layout_seed, goal)
    if not rows:
        raise RuntimeError("capture produced no frames")
    for split in ("calibration", "evaluation"):
        if not _repeat_pairs(rows, split):
            raise RuntimeError(f"{split} has no repeated pose pair; increase trajectories")
    queries = sorted({query for row in rows for query in row["visible_landmarks"]})
    queries = [query for query in queries
               if all(any(query in row["visible_landmarks"] for row in rows
                          if row["split"] == split)
                      for split in ("calibration", "evaluation"))]
    if len(queries) < 3:
        raise RuntimeError("fewer than three queries occur in both splits")
    manifest = {
        "schema_version": 1,
        "layout_seed": layout_seed,
        "goal": list(goal),
        "task": "Find and reach the red cube.",
        "queries": queries,
        "frames": rows,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectories", type=int, default=20)
    parser.add_argument("--length", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--layout-seed", type=int, default=20261119)
    parser.add_argument("--goal", type=int, nargs=2, default=(4, 4))
    args = parser.parse_args()
    manifest = build(args.output, args.trajectories, args.length, args.seed,
                     args.layout_seed, tuple(args.goal))
    print(json.dumps({"frames": len(manifest["frames"]),
                      "queries": manifest["queries"]}))


if __name__ == "__main__":
    main()
