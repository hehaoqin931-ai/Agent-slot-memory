"""Teacher data generation, PNG shards and K-frame slices.

Each worker writes its own ``part-XXXX`` directory with 2000-frame tar shards;
episode records reference frames by ``[part, shard, member]`` so shards can be
copied to persistent storage sequentially without rewriting.
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import tarfile
from pathlib import Path

import numpy as np

from .config import DataConfig, EnvConfig
from .maze import Cell, MazeGeometry
from .teacher import ExploreTeacher

FRAME_KEY = "frame_ref"


def sample_task(geometry: MazeGeometry, cfg: EnvConfig, rng: np.random.Generator) -> dict:
    cells = geometry.cells
    while True:
        start = cells[int(rng.integers(len(cells)))]
        goal = cells[int(rng.integers(len(cells)))]
        if start == goal:
            continue
        heading = math.radians(cfg.turn_step_deg) * int(rng.integers(cfg.scan_turns))
        return {"start": start, "goal": goal, "heading": heading}


def task_split(geometry: MazeGeometry, cfg: DataConfig) -> dict[str, list[tuple[Cell, Cell]]]:
    """Deterministic (start, goal) grouping; every pair of one group shares a split."""
    import hashlib

    pairs = [(a, b) for a in geometry.cells for b in geometry.cells if a != b]
    pairs.sort(key=lambda p: hashlib.sha256(
        f"{cfg.seed}:{p[0]}:{p[1]}".encode()).hexdigest())
    n = len(pairs)
    n_train = int(round(n * cfg.split[0]))
    n_val = int(round(n * cfg.split[1]))
    return {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }


def split_of(pair: tuple[Cell, Cell], splits: dict) -> str:
    for name, pairs in splits.items():
        if pair in set(pairs):
            return name
    raise KeyError(pair)


class PngShardWriter:
    def __init__(self, root: Path, part: int, shard_size: int, compress_level: int = 1):
        self.root = Path(root)
        self.part = part
        self.shard_size = shard_size
        self.compress_level = compress_level
        self.count = 0
        self.shard = 0
        self._tar = None
        self.frames_written = 0
        (self.root / f"part-{part:04d}").mkdir(parents=True, exist_ok=True)

    def _open(self) -> None:
        self._tar = tarfile.open(self.root / f"part-{self.part:04d}" /
                                 f"shard-{self.shard:04d}.tar", mode="w")

    def add(self, frame: np.ndarray) -> list:
        from PIL import Image

        if self._tar is None:
            self._open()
        member = f"{self.count:08d}.png"
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(frame, np.uint8)).save(
            buf, format="PNG", compress_level=self.compress_level)
        data = buf.getvalue()
        info = tarfile.TarInfo(member)
        info.size = len(data)
        self._tar.addfile(info, io.BytesIO(data))
        ref = [self.part, self.shard, member]
        self.count += 1
        self.frames_written += 1
        if self.count >= self.shard_size:
            self._tar.close()
            self._tar = None
            self.count = 0
            self.shard += 1
        return ref

    def close(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None


class FrameStore:
    """Random access to PNG frames by ``[part, shard, member]``.

    ``tarfile`` builds a member index by scanning the whole shard, so the cache
    must exceed the shard count or shuffling training batches rescans shards.
    """

    def __init__(self, root: Path, cache: int = 64):
        self.root = Path(root)
        self.cache = cache
        self._tars: dict[tuple, object] = {}
        self._order: list[tuple] = []

    def _tar(self, part: int, shard: int):
        key = (part, shard)
        if key in self._tars:
            self._order.remove(key)
            self._order.append(key)
            return self._tars[key]
        tar = tarfile.open(self.root / f"part-{part:04d}" / f"shard-{shard:04d}.tar", "r")
        self._tars[key] = tar
        self._order.append(key)
        while len(self._order) > self.cache:
            old = self._order.pop(0)
            self._tars.pop(old).close()
        return tar

    def get(self, ref) -> np.ndarray:
        from PIL import Image

        part, shard, member = int(ref[0]), int(ref[1]), str(ref[2])
        handle = self._tar(part, shard)
        return np.asarray(Image.open(handle.extractfile(member)), np.uint8).copy()

    def close(self) -> None:
        for tar in self._tars.values():
            tar.close()
        self._tars.clear()
        self._order.clear()


def run_teacher_episode(env, geometry, cfg: EnvConfig, task: dict, seed: int,
                        max_steps: int | None = None) -> dict:
    obs, info = env.reset(seed=seed, options=task)
    teacher = ExploreTeacher(env, geometry, cfg, np.random.default_rng(seed ^ 0x5EED))
    frames, actions, rewards, r_explore, r_goal, native = [obs], [], [], [], [], []
    positions, headings, visible, cells, coverage, delta_area = [], [], [], [], [], []
    step_phase = []  # 0 explore-move, 1 explore-scan, 2 navigate (audit only)
    terminated = truncated = teacher_failed = False
    goal_awarded = False
    limit = max_steps or cfg.episode_cap

    def snapshot(payload):
        positions.append(np.asarray(payload["agent_xy"], np.float64))
        headings.append(float(payload["heading"]))
        visible.append(bool(payload["target_visible"]))
        cells.append(payload["cell"])
        coverage.append(float(payload["coverage"]))

    snapshot(info)
    while True:
        action = teacher.act()
        if action is None:
            teacher_failed = True
            break
        step_phase.append(2 if teacher.target_seen else (1 if teacher.scanning else 0))
        obs, reward, terminated, truncated, info = env.step(action)
        step_explore = cfg.beta * float(info["delta_area"]) / env.area_grid.a_ref
        step_goal = float(cfg.goal_reward) if info["success"] and not goal_awarded else 0.0
        goal_awarded = goal_awarded or bool(info["success"])
        frames.append(obs)
        actions.append(action)
        rewards.append(float(reward))
        r_explore.append(step_explore)
        r_goal.append(step_goal)
        native.append(0.0)
        delta_area.append(float(info["delta_area"]))
        snapshot(info)
        if terminated or truncated or len(actions) >= limit:
            break
    return {
        "frames": frames,
        "actions": np.asarray(actions, np.int8),
        "rewards": np.asarray(rewards, np.float64),
        "reward_explore": np.asarray(r_explore, np.float64),
        "reward_goal": np.asarray(r_goal, np.float64),
        "native_reward": np.asarray(native, np.float64),
        "positions": np.asarray(positions, np.float64),
        "headings": np.asarray(headings, np.float64),
        "visible": np.asarray(visible, bool),
        "cells": cells,
        "coverage": np.asarray(coverage, np.float64),
        "delta_area": np.asarray(delta_area, np.float64),
        "step_phase": np.asarray(step_phase, np.int8),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "teacher_failed": bool(teacher_failed),
        "success": bool(env.success),
        "discovered": bool(env.discovered),
        "discovery_step": teacher.discovery_step,
        "start": list(task["start"]),
        "goal": list(task["goal"]),
        "heading0": float(task["heading"]),
        "seed": int(seed),
        "teacher_steps": len(actions),
        "coverage_final": float(coverage[-1]),
        "rooms_visited": len(teacher.visited),
    }


def write_episode(writer: PngShardWriter, episode: dict) -> dict:
    refs = [writer.add(frame) for frame in episode.pop("frames")]
    record = dict(episode)
    record[FRAME_KEY] = refs
    record["num_frames"] = len(refs)
    for key, value in list(record.items()):
        if isinstance(value, np.ndarray):
            record[key] = value.tolist()
        elif isinstance(value, (np.integer, np.floating)):
            record[key] = value.item()
    return record


def _worker(args) -> dict:
    part, cfg_dict, episodes, root, seed, max_steps = args
    from .config import EnvConfig as _Env
    from .env import make_env

    cfg = _Env(**cfg_dict)
    if sys.platform == "linux":
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    (Path(root) / f"part-{part:04d}").mkdir(parents=True, exist_ok=True)
    env = make_env(cfg)
    geometry = env.geometry
    rng = np.random.default_rng(seed)
    writer = PngShardWriter(Path(root), part, 2000)
    records = []
    try:
        for index in range(episodes):
            task = sample_task(geometry, cfg, rng)
            episode_seed = int(rng.integers(1 << 31))
            while True:
                try:
                    episode = run_teacher_episode(
                        env, geometry, cfg, task, episode_seed, max_steps)
                    break
                except ValueError as exc:
                    if "placement rejected" not in str(exc):
                        raise
                    task = sample_task(geometry, cfg, rng)
            record = write_episode(writer, episode)
            record["episode"] = index
            records.append(record)
            print(f"[data] episode {index + 1}/{episodes} steps={record['teacher_steps']} "
                  f"success={int(record['success'])} coverage={record['coverage_final']:.4f} "
                  f"frames={record['num_frames']}", flush=True)
    finally:
        writer.close()
        env.close()
    path = Path(root) / f"part-{part:04d}" / "episodes.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return {"part": part, "episodes": len(records), "frames": writer.frames_written}


def collect_parallel(root: str | Path, cfg: EnvConfig, data_cfg: DataConfig,
                     episodes: int, workers: int = 1, max_steps: int | None = None,
                     seed: int | None = None) -> list[dict]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    seed = data_cfg.seed if seed is None else seed
    if workers <= 1 or sys.platform != "linux":
        per_part = episodes
        return [_worker((0, cfg.__dict__, per_part, str(root), seed, max_steps))]
    import multiprocessing as mp
    from dataclasses import asdict

    chunks = [(p, asdict(cfg), n, str(root), seed + p, max_steps)
              for p, n in enumerate(_chunk(episodes, workers))]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        return pool.map(_worker, chunks)


def _chunk(total: int, parts: int) -> list[int]:
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def load_episodes(root: str | Path) -> list[dict]:
    root = Path(root)
    records = []
    for path in sorted(root.glob("part-*/episodes.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def iter_slices(episode: dict, k: int):
    """Yield (history_frame_refs, history_actions, label) for every action t."""
    refs = episode[FRAME_KEY]
    actions = episode["actions"]
    for t, label in enumerate(actions):
        lo = max(0, t - k + 1)
        yield refs[lo:t + 1], actions[lo:t], int(label), t


def episode_stats(records: list[dict]) -> dict:
    if not records:
        return {"episodes": 0}
    steps = np.array([r["teacher_steps"] for r in records], np.float64)
    success = np.array([r["success"] for r in records], np.float64)
    discovered = np.array([r["discovered"] for r in records], np.float64)
    coverage = np.array([r["coverage_final"] for r in records], np.float64)
    return {
        "episodes": len(records),
        "success_rate": float(success.mean()),
        "discovery_rate": float(discovered.mean()),
        "mean_steps": float(steps.mean()),
        "median_steps": float(np.median(steps)),
        "max_steps": float(steps.max()),
        "mean_coverage": float(coverage.mean()),
        "truncated": int(sum(r["truncated"] for r in records)),
        "teacher_failed": int(sum(r["teacher_failed"] for r in records)),
        "mean_rooms": float(np.mean([r["rooms_visited"] for r in records])),
    }
