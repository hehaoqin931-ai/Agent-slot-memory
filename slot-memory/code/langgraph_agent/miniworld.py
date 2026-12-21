"""Junction-mode MiniWorld suite: the test-split prefix used by the frozen-actor arms."""
from __future__ import annotations

import math


def junction_env_options(turn_deg: float = 45.0, forward_m: float = 1.0,
                         rows: int = 8, cols: int = 8) -> dict:
    return {"action_mode": "junction", "turn_step_deg": turn_deg,
            "forward_step": forward_m, "scan_turns": 8,
            "rows": rows, "cols": cols}


def build_suite(total: int = 100, max_steps: int = 1024, split: str = "test",
                task: str = "Find and reach the red cube.",
                rows: int = 8, cols: int = 8,
                skip_invalid: bool = False) -> list[dict]:
    from vlm_miniworld_lora_ppo.config import DataConfig
    from vlm_miniworld_lora_ppo.data import task_split
    from vlm_miniworld_lora_ppo.junction_env import junction_config
    from vlm_miniworld_lora_ppo.maze import MazeGeometry

    env_cfg = junction_config(rows=rows, cols=cols)
    pairs = task_split(MazeGeometry(env_cfg), DataConfig())[split]
    step = math.radians(env_cfg.turn_step_deg)
    options = junction_env_options(env_cfg.turn_step_deg, env_cfg.forward_step,
                                   env_cfg.rows, env_cfg.cols)

    if skip_invalid:
        # The open 5x5 layout can line the goal up with the start; the env
        # rejects those placements, so drop them instead of failing the episode.
        from vlm_miniworld_lora_ppo.env import make_env
        env = make_env(env_cfg)
        valid = []
        try:
            for start, goal in pairs:
                if len(valid) >= total:
                    break
                heading = step * (len(valid) % env_cfg.scan_turns)
                try:
                    env.reset(seed=0, options={"start": tuple(start), "goal": tuple(goal),
                                               "heading": heading})
                except ValueError as exc:
                    if "placement rejected" not in str(exc):
                        raise
                    continue
                valid.append((start, goal))
        finally:
            env.close()
        pairs = valid
    else:
        pairs = pairs[:total]

    episodes = []
    for index, (start, goal) in enumerate(pairs):
        heading = step * (index % env_cfg.scan_turns)
        episodes.append({"episode_id": f"mw-{index:03d}", "environment": "miniworld",
                         "task": task, "seed": index, "max_steps": max_steps,
                         "options": {"start": list(start), "goal": list(goal),
                                     "heading": heading, "env_config": options}})
    return episodes


def suite_from_manifest(manifest: dict, max_steps: int = 1024,
                        task: str = "Find and reach the red cube.") -> list[dict]:
    """Convert a confirmation manifest (384 fixed episodes) into Episode dicts."""
    contract = manifest.get("environment_contract") or {}
    env = dict(contract.get("env") or {})
    if not env:
        raise ValueError("manifest is missing environment_contract.env")
    episodes = []
    for item in manifest["episodes"]:
        episodes.append({
            "episode_id": f"mw-{int(item['task_id']):03d}",
            "environment": "miniworld", "task": task,
            "seed": int(item["seed"]), "max_steps": max_steps,
            "options": {"start": list(item["start"]), "goal": list(item["goal"]),
                        "heading": float(item["heading"]), "env_config": env,
                        "layout_sha256": manifest.get("layout_sha256"),
                        "distance_bin": item.get("distance_bin")},
        })
    return episodes
