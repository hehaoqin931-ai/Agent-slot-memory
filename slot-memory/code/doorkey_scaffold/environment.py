"""Full-map DoorKey demonstrations with a shortest-path symbolic expert."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import time

BENCHMARK_PACKAGES = "/Users/hehaoqin/.venvs/world-model-benchmarks/lib/python3.11/site-packages"
if BENCHMARK_PACKAGES not in sys.path:
    sys.path.append(BENCHMARK_PACKAGES)

import gymnasium as gym
import minigrid
import numpy as np
from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.world_object import Door, Goal, Key, Wall

ENVIRONMENT = "MiniGrid-DoorKey-8x8-v0"
ACTION_NAMES = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]
SEED_INTERVALS = {"train": (0, 10000), "val": (10000, 20000), "test": (20000, 30000)}


def make_env(seed):
    """Return a seeded, reset environment; the caller owns closing it."""
    env = gym.make(ENVIRONMENT, render_mode="rgb_array")
    try:
        env.reset(seed=int(seed))
    except Exception:
        env.close()
        raise
    return env


def frame(env):
    """Return contiguous uint8 CHW full-map pixels, not the default partial view."""
    image = env.unwrapped.get_frame(highlight=False, tile_size=8, agent_pov=False)
    if image.shape != (64, 64, 3) or image.dtype != np.uint8:
        raise ValueError(f"Unexpected frame: {image.shape}, {image.dtype}")
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def solve(env):
    """Plan without mutating env, using BFS over pose, carrying and door state."""
    base = env.unwrapped
    doors, keys, goals, walkable = [], [], [], set()
    for x in range(base.width):
        for y in range(base.height):
            obj = base.grid.get(x, y)
            pos = (x, y)
            if obj is None:
                walkable.add(pos)
            elif isinstance(obj, Door):
                doors.append((pos, obj))
            elif isinstance(obj, Key):
                keys.append((pos, obj))
            elif isinstance(obj, Goal):
                goals.append(pos)
                walkable.add(pos)
            elif not isinstance(obj, Wall):
                raise ValueError(f"Unsupported grid object: {obj.type}")
    carried = base.carrying
    if len(doors) != 1 or len(goals) != 1:
        raise ValueError("Expected exactly one Door and Goal")
    if carried is not None and not isinstance(carried, Key):
        raise ValueError("Only Key carrying is supported")
    if len(keys) + int(carried is not None) != 1:
        raise ValueError("Expected exactly one Key, in the grid or carried")
    door_pos, door = doors[0]
    key_pos, key = keys[0] if keys else (None, carried)
    goal = goals[0]
    x, y = map(int, base.agent_pos)
    if (x, y) == goal:
        raise ValueError("Cannot plan an already completed episode")
    start = (x, y, int(base.agent_dir), carried is not None,
             not door.is_locked, bool(door.is_open))
    parents = {start: None}
    queue = deque([start])
    directions = [tuple(map(int, vec)) for vec in DIR_TO_VEC]
    while queue:
        state = queue.popleft()
        x, y, direction, has_key, unlocked, opened = state
        if (x, y) == goal:
            actions = []
            while parents[state] is not None:
                state, action = parents[state]
                actions.append(action)
            actions.reverse()
            if len(actions) > base.max_steps - base.step_count:
                raise RuntimeError("Shortest solution exceeds the remaining step budget")
            return actions
        dx, dy = directions[direction]
        front = (x + dx, y + dy)
        neighbors = [
            (0, (x, y, (direction - 1) % 4, has_key, unlocked, opened)),
            (1, (x, y, (direction + 1) % 4, has_key, unlocked, opened)),
        ]
        if (front in walkable or (front == key_pos and has_key)
                or (front == door_pos and opened)):
            neighbors.append((2, (*front, direction, has_key, unlocked, opened)))
        if front == key_pos and not has_key:
            neighbors.append((3, (x, y, direction, True, unlocked, opened)))
        if front == door_pos:
            if unlocked:
                neighbors.append((5, (x, y, direction, has_key, True, not opened)))
            elif has_key and key.color == door.color:
                neighbors.append((5, (x, y, direction, has_key, True, True)))
        for action, successor in neighbors:
            if successor not in parents:
                parents[successor] = (state, action)
                queue.append(successor)
    raise RuntimeError("No DoorKey solution exists")


def _initial_hash(env):
    base = env.unwrapped
    state = {
        "grid": base.grid.encode().tolist(),
        "agent_pos": list(map(int, base.agent_pos)),
        "agent_dir": int(base.agent_dir),
        "carrying": None if base.carrying is None else base.carrying.encode(),
        "mission": base.mission,
    }
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def _replay(env, actions):
    observations = [frame(env)]
    if len(actions) == 0:
        raise RuntimeError("An expert episode must contain actions")
    for index, action in enumerate(actions):
        _, reward, terminated, truncated, _ = env.step(action)
        observations.append(frame(env))
        if (terminated or truncated) and index != len(actions) - 1:
            raise RuntimeError("Expert replay ended before its final action")
    if not terminated or reward <= 0:
        raise RuntimeError("Expert replay did not terminate successfully")
    return np.stack(observations), float(reward)


def generate(output, ntrain=128, nval=24, ntest=48):
    """Create a new dataset, validating every trajectory and globally deduplicating."""
    started = time.perf_counter()
    counts = {"train": ntrain, "val": nval, "test": ntest}
    for split, count in counts.items():
        low, high = SEED_INTERVALS[split]
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= high - low:
            raise ValueError(f"Invalid {split} count: {count}")
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.mkdir(parents=True, exist_ok=False)
    seen_seeds, seen_hashes = set(), set()
    actual_seeds, layout_hashes, stats, histograms = {}, {}, {}, {}
    duplicates = []
    for split, count in counts.items():
        directory = output / split
        directory.mkdir(exist_ok=False)
        seeds, hashes, lengths = [], [], []
        histogram = np.zeros(len(ACTION_NAMES), dtype=np.int64)
        seed, stop = SEED_INTERVALS[split]
        while len(seeds) < count:
            if seed >= stop:
                raise RuntimeError(f"Exhausted unique layouts in {split} seed interval")
            candidate = seed
            seed += 1
            if candidate in seen_seeds:
                raise RuntimeError(f"Duplicate seed: {candidate}")
            seen_seeds.add(candidate)
            env = make_env(candidate)
            try:
                layout_hash = _initial_hash(env)
                if layout_hash in seen_hashes:
                    duplicates.append({"split": split, "seed": candidate, "hash": layout_hash})
                    continue
                actions = np.asarray(solve(env), dtype=np.int64)
                observations, reward = _replay(env, actions)
                if observations.shape != (len(actions) + 1, 3, 64, 64):
                    raise RuntimeError("Observation/action alignment failed")
                path = directory / f"episode_{len(seeds):04d}.npz"
                with path.open("xb") as handle:
                    np.savez_compressed(handle, observations=observations, actions=actions,
                                        seed=np.int64(candidate), reward=np.float64(reward))
                seen_hashes.add(layout_hash)
                seeds.append(candidate)
                hashes.append(layout_hash)
                lengths.append(len(actions))
                histogram += np.bincount(actions, minlength=len(ACTION_NAMES))
            finally:
                env.close()
        actual_seeds[split], layout_hashes[split] = seeds, hashes
        stats[split] = {
            "min": min(lengths) if lengths else None,
            "max": max(lengths) if lengths else None,
            "mean": float(np.mean(lengths)) if lengths else None,
            "median": float(np.median(lengths)) if lengths else None,
            "total_transitions": sum(lengths),
        }
        histograms[split] = dict(zip(ACTION_NAMES, map(int, histogram)))
    manifest = {
        "environment": ENVIRONMENT,
        "action_names": ACTION_NAMES,
        "num_actions": len(ACTION_NAMES),
        "observations": {
            "shape": [3, 64, 64], "dtype": "uint8", "layout": "CHW",
            "render": "get_frame(highlight=False, tile_size=8, agent_pov=False)",
            "limitations": "Full-map privileged RGB, not MiniGrid's default partial observation. "
                           "Carried inventory is not explicitly rendered; history may be needed.",
        },
        "privileged_goal_limitations": "The expert reads the symbolic grid, agent pose, key and "
                                      "door state. Goal is visible in the full map; no separate "
                                      "goal tensor is stored. These are successful shortest expert "
                                      "paths, not exploration, counterfactual or planning evaluation.",
        "episode_format": {
            "observations": "uint8 [T+1,3,64,64], including initial and final frames",
            "actions": "int64 [T], exactly one action per frame transition",
            "seed": "int64 scalar", "reward": "float64 scalar, final positive reward",
        },
        "generation_config": {
            "ntrain": ntrain, "nval": nval, "ntest": ntest,
            "seed_intervals_half_open": SEED_INTERVALS,
            "duplicate_policy": "Resample by advancing within each disjoint interval",
            "expert": "Unit-cost symbolic BFS with parent reconstruction; no drop/done",
        },
        "split_counts": {split: len(seeds) for split, seeds in actual_seeds.items()},
        "actual_seeds": actual_seeds,
        "initial_layout_hashes": layout_hashes,
        "audit": {
            "hash": "SHA256 of complete encoded grid, agent position/direction, carrying, mission",
            "unique_seeds": sum(map(len, actual_seeds.values())),
            "unique_initial_world_states": len(seen_hashes),
            "rejected_duplicate_layouts": duplicates,
            "all_experts_replayed": True,
            "all_terminated_with_positive_reward": True,
        },
        "length_stats": stats,
        "action_histogram": histograms,
        "runtime_seconds": time.perf_counter() - started,
    }
    with (output / "manifest.json").open("x") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--val", type=int, default=24)
    parser.add_argument("--test", type=int, default=48)
    args = parser.parse_args()
    manifest = generate(args.output, args.train, args.val, args.test)
    print(json.dumps({"output": str(args.output.resolve()),
                      "split_counts": manifest["split_counts"],
                      "runtime_seconds": manifest["runtime_seconds"],
                      "duplicate_layouts_resampled": len(manifest["audit"]["rejected_duplicate_layouts"])}))


if __name__ == "__main__":
    main()
