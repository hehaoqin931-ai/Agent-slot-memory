"""Held-out evaluation on fixed-layout (start, goal) pairs.

Every policy sees the same pair with the same initial heading, so base / SFT /
PPO numbers are paired. Metrics are reported per episode and aggregated; failed
episodes are kept, never dropped.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import EnvConfig, load_config


def forward_grouped(policy, histories, chunk: int = 8):
    """Indirection so this module stays importable without torch (memory study)."""
    from .policy import forward_grouped as run

    return run(policy, histories, chunk)


@dataclass
class TaskState:
    index: int
    task: tuple
    frames: deque
    actions: deque
    step: int = 0
    visited: set = field(default_factory=set)
    prev_xy: np.ndarray | None = None
    collisions: int = 0
    revisits: int = 0
    visible_steps: int = 0
    success: bool = False
    discovered: bool = False
    reward_explore: float = 0.0
    reward_goal: float = 0.0

    def view(self):
        return list(self.frames), list(self.actions)


def _heading(cfg: EnvConfig, index: int) -> float:
    return math.radians(cfg.turn_step_deg) * (index % cfg.scan_turns)


def _begin(env, geometry, cfg: EnvConfig, index: int, task: tuple, k: int) -> TaskState | None:
    heading = _heading(cfg, index)
    obs, info = env.reset(seed=index, options={"start": task[0], "goal": task[1],
                                               "heading": heading})
    frames = deque([obs], maxlen=k)
    cell = geometry.nearest_cell(env.agent.pos)
    state = TaskState(index=index, task=(tuple(task[0]), tuple(task[1])),
                      frames=frames, actions=deque(maxlen=max(0, k - 1)))
    state.visited = {cell} if cell is not None else set()
    state.prev_xy = env.agent_xy.copy()
    state.visible_steps = int(bool(info["target_visible"]))
    state.discovered = bool(info["discovered"])
    return state


def _finish(state: TaskState, info: dict, coverage: float, geometry) -> dict:
    return {
        "index": state.index,
        "start": list(state.task[0]),
        "goal": list(state.task[1]),
        "steps": state.step,
        "success": bool(state.success),
        "discovered": bool(state.discovered),
        "coverage": float(coverage),
        "rooms_visited": len(state.visited),
        "revisits": int(state.revisits),
        "collisions": int(state.collisions),
        "visible_steps": int(state.visible_steps),
        "reward_explore": float(state.reward_explore),
        "reward_goal": float(state.reward_goal),
        "truncated": bool(info.get("truncated", False)),
    }


def evaluate_policy(policy, envs: list, tasks: list[tuple], cfg: EnvConfig, k: int,
                    mode: str = "argmax", seed: int = 0, max_steps: int | None = None,
                    logger=print) -> dict:
    geometry = envs[0].geometry
    rng = np.random.default_rng(seed)
    queue = deque(enumerate(tasks))
    states: list[TaskState | None] = [None] * len(envs)
    results: list[dict] = []
    limit = int(max_steps or cfg.episode_cap)
    started = time.time()

    def next_state(slot: int) -> TaskState | None:
        while queue:
            index, task = queue.popleft()
            try:
                return _begin(envs[slot], geometry, cfg, index, task, k)
            except ValueError as exc:
                if "placement rejected" not in str(exc):
                    raise
        return None

    for slot in range(len(envs)):
        states[slot] = next_state(slot)
    policy.model.eval()
    import torch

    while any(state is not None for state in states):
        active = [i for i, state in enumerate(states) if state is not None]
        views = [states[i].view() for i in active]
        with torch.no_grad():
            out = forward_grouped(policy, views)
        probs = out.probs()
        chosen = (probs.argmax(-1) if mode == "argmax"
                  else torch.multinomial(probs, 1).squeeze(-1))
        for row, slot in enumerate(active):
            state = states[slot]
            env = envs[slot]
            action = int(chosen[row])
            moved_from = state.prev_xy
            obs, reward, terminated, truncated, info = env.step(action)
            state.reward_explore = float(info["reward_explore"])
            state.reward_goal = float(info["reward_goal"])
            state.visible_steps += int(bool(info["target_visible"]))
            state.discovered = state.discovered or bool(info["discovered"])
            state.success = state.success or bool(info["success"])
            moved = float(np.linalg.norm(env.agent_xy - moved_from))
            if action == 2 and moved < 0.5 * cfg.forward_step:
                state.collisions += 1
            cell = geometry.nearest_cell(env.agent.pos)
            if cell is not None:
                if cell in state.visited:
                    state.revisits += 1
                state.visited.add(cell)
            state.actions.append(action)
            state.frames.append(obs)
            state.prev_xy = env.agent_xy.copy()
            state.step += 1
            done = terminated or truncated or state.step >= limit
            if not done:
                continue
            payload = dict(info)
            payload["truncated"] = bool(truncated)
            results.append(_finish(state, payload, float(info["coverage"]), geometry))
            logger(f"[eval] episode {len(results)}/{len(tasks)} steps={state.step} "
                   f"success={int(state.success)} discovered={int(state.discovered)} "
                   f"coverage={float(info['coverage']):.4f} "
                   f"seconds={time.time() - started:.0f}")
            states[slot] = next_state(slot)
    summary = summarise(results)
    summary["seconds"] = round(time.time() - started, 1)
    logger(f"[eval] {mode} k={k} {json.dumps(summary)}")
    return {"episodes": results, "summary": summary,
            "tasks": [list(map(list, t)) for t in tasks], "mode": mode, "k": k}


def summarise(results: list[dict]) -> dict:
    if not results:
        return {"episodes": 0}
    steps = np.array([r["steps"] for r in results], np.float64)
    success = np.array([r["success"] for r in results], np.float64)
    discovered = np.array([r["discovered"] for r in results], np.float64)
    coverage = np.array([r["coverage"] for r in results], np.float64)
    revisits = np.array([r["revisits"] for r in results], np.float64)
    collisions = np.array([r["collisions"] for r in results], np.float64)
    success_steps = steps[success > 0]
    return {
        "episodes": len(results),
        "success_rate": float(success.mean()),
        "discovery_rate": float(discovered.mean()),
        "mean_coverage": float(coverage.mean()),
        "mean_steps": float(steps.mean()),
        "median_steps": float(np.median(steps)),
        "mean_steps_success": float(success_steps.mean()) if len(success_steps) else None,
        "mean_revisits": float(revisits.mean()),
        "mean_collisions": float(collisions.mean()),
        "mean_reward_explore": float(np.mean([r["reward_explore"] for r in results])),
        "truncated": int(sum(r["truncated"] for r in results)),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="evaluate a LoRA actor on held-out pairs")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data", default=None, help="episodes root used for split definitions")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--mode", default="argmax", choices=["argmax", "sample"])
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from .data import task_split
    from .env import make_env
    from .policy import build_policy
    from .sft import load_adapter

    cfg = load_config(args.config)
    if args.model:
        cfg = load_config(args.config, {"model.model_path": args.model})
    envs = [make_env(cfg.env) for _ in range(max(1, args.n_envs))]
    splits = task_split(envs[0].geometry, cfg.data)
    tasks = splits[args.split][: args.episodes]
    policy, info = build_policy(cfg.model)
    if args.adapter:
        load_adapter(policy, args.adapter)
    result = evaluate_policy(policy, envs, tasks, cfg.env, args.k, args.mode,
                             args.seed, args.max_steps)
    result["policy"] = info
    result["adapter"] = args.adapter
    result["split"] = args.split
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2))
    for env in envs:
        env.close()
    return result


if __name__ == "__main__":
    main()
