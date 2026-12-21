"""Collect real summary inputs without any actor model.

Both collectors drive the environment with a seeded scripted policy. Summary
quality does not depend on task success, so the policy only has to produce a
varied, legitimate observation stream. ScienceWorld writes the same
manifest/observations/transitions archive the LangGraph runtime emits; MiniGrid
writes one ``env_*.jsonl`` plus RGB frames, with the visibility-masked local text
context the assisted view needs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from ..artifacts import write_json

MINIGRID_GOAL = "Obtain the yellow key, unlock and open the yellow door, then reach the green goal."
MINIGRID_ACTIONS = {0: "left", 1: "right", 2: "forward", 3: "pickup", 5: "toggle"}
SW_TASKS = ("find-animal", "find-plant", "find-non-living-thing")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest.update(str(item.relative_to(path)).encode())
            digest.update(item.read_bytes())
    return digest.hexdigest()


def _choose(commands, rng):
    """Prefer commands that move or change object state over free-form links."""
    commands = [c for c in commands if not c.startswith("focus on ")]
    if not commands:
        return "look around"
    preferred = [c for c in commands if c.startswith(
        ("look around", "inventory", "go to ", "open ", "close ", "pick up ",
         "move ", "use ", "examine ", "activate ", "deactivate "))]
    return rng.choice(preferred or commands)


def collect_scienceworld(root: Path, asset_dir: str | None, jar: str | None,
                         tasks, variations: int, steps: int, seed: int,
                         simplification: str = "") -> list[dict]:
    from text_agent.contracts import EpisodeSpec
    from text_agent.envs.scienceworld_env import ScienceWorldAdapter

    adapter = ScienceWorldAdapter(asset_dir=asset_dir, jar=jar)
    records = []
    try:
        for task in tasks:
            available = adapter.split_variations("dev", task)
            picks = available[:variations] if available else [0]
            for variation in picks:
                episode_id = f"{task}-v{variation}"
                spec = EpisodeSpec(episode_id=episode_id, env="scienceworld", task=task,
                                   variation=int(variation), split="dev",
                                   step_limit=steps, simplifications=simplification)
                rng = random.Random(f"{seed}:{task}:{variation}")
                public = adapter.reset(spec)
                task_text = public.task_text
                admissible = public.admissible_commands
                folder = root / "scienceworld" / episode_id
                write_json(folder / "manifest.json", {
                    "episode": {"episode_id": episode_id, "environment": "scienceworld",
                                "task": task, "variation": int(variation), "seed": seed,
                                "max_steps": steps, "options": {}},
                    "lease": {"episode_id": episode_id, "endpoint_name": "collector",
                              "policy_version": "frozen-0"},
                })
                write_json(folder / "observations" / "000000.json", {
                    "public": {"text": public.observation_text, "task": task_text,
                               "admissible": admissible}})
                end_reason, steps_taken = "budget_truncated", 0
                for index in range(steps):
                    command = _choose(admissible or [], rng)
                    outcome = adapter.step(command)
                    steps_taken = index + 1
                    write_json(folder / "transitions" / f"{index:06d}.json", {
                        "index": index, "action": command,
                        "terminated": outcome.terminated, "truncated": outcome.truncated,
                        "reward_components": {"native": outcome.reward},
                        "score": outcome.score, "reason": outcome.reason,
                    })
                    admissible = outcome.admissible_commands
                    write_json(folder / "observations" / f"{index + 1:06d}.json", {
                        "public": {"text": outcome.observation_text, "task": task_text,
                                   "admissible": admissible}})
                    if outcome.terminated or outcome.truncated:
                        end_reason = outcome.reason
                        break
                write_json(folder / "result.json", {
                    "episode_id": episode_id, "step": steps_taken,
                    "end_reason": end_reason, "collector": "scripted-admissible",
                })
                records.append({"domain": "scienceworld", "episode_id": episode_id,
                                "path": str(folder.relative_to(root)),
                                "steps": steps_taken, "sha256": _sha256(folder)})
    finally:
        adapter.close()
    return records


def _door_state(unwrapped):
    from minigrid.core.world_object import Door
    for obj in unwrapped.grid.grid:
        if isinstance(obj, Door):
            return "open" if obj.is_open else ("locked" if obj.is_locked else "closed")
    return None


def _outcome(before, after, action, moved, carried_before, carried_after, door_before, door_after):
    if action == 0:
        return "turned left"
    if action == 1:
        return "turned right"
    if action == 2:
        return f"moved to ({after[0]}, {after[1]})" if moved else "blocked by the cell ahead"
    if action == 3:
        if carried_after is not None and carried_before is None:
            return f"picked up the {carried_after.color} {carried_after.type}"
        return "nothing to pick up" if carried_before is None else "hands already occupied"
    if action == 5:
        if door_before != door_after:
            return f"door became {door_after}"
        return "door did not change"
    return "unknown outcome"


def collect_minigrid(root: Path, episodes: int, steps: int, seed: int, tile: int = 32) -> list[dict]:
    import gymnasium as gym
    import minigrid  # noqa: F401  (env registration)
    from PIL import Image
    from cognitive_map_e0sem.agent_runtime.env_pool import build_atlas, render
    from vlm_minigrid.p0 import local_context

    env = gym.make("MiniGrid-DoorKey-8x8-v0")
    atlas = build_atlas(tile)
    images = root / "minigrid" / "images"
    images.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        for episode in range(episodes):
            rng = random.Random(f"{seed}:{episode}")
            env.reset(seed=seed + episode)
            unwrapped = env.unwrapped
            path = root / "minigrid" / f"env_{episode:03d}.jsonl"
            if path.exists():
                path.unlink()
            carried_before = unwrapped.carrying
            steps_taken = 0
            with path.open("w", encoding="utf-8") as handle:
                for step in range(steps):
                    raw = unwrapped.gen_obs()["image"]
                    frame = render(raw, atlas, self_marker=True)
                    context = local_context(raw, unwrapped.carrying)
                    reference = f"images/env_{episode:03d}_s{step:03d}.png"
                    Image.fromarray(frame).save(path.parent / reference)
                    allowed = context["allowed_actions"]
                    if "pickup" in allowed and rng.random() < 0.7:
                        action = 3
                    elif "forward" in allowed and ("toggle" not in allowed or rng.random() < 0.6):
                        action = 2
                    elif "toggle" in allowed and rng.random() < 0.6:
                        action = 5
                    elif rng.random() < 0.5:
                        action = 1
                    else:
                        action = 0
                    before = tuple(int(v) for v in unwrapped.agent_pos)
                    door_before = _door_state(unwrapped)
                    _, reward, terminated, truncated, _ = env.step(action)
                    done = bool(terminated or truncated)
                    after = tuple(int(v) for v in unwrapped.agent_pos)
                    carried = unwrapped.carrying
                    feedback = _outcome(before, after, action, before != after,
                                        carried_before, carried,
                                        door_before, _door_state(unwrapped))
                    handle.write(json.dumps({
                        "env": episode, "episode": 0, "seed": seed + episode,
                        "step": step, "action": MINIGRID_ACTIONS[action],
                        "action_idx": action, "reward": float(reward), "done": done,
                        "feedback": feedback, "local_context": context,
                        "obs_ref": reference,
                    }, ensure_ascii=False) + "\n")
                    carried_before = carried
                    steps_taken = step + 1
                    if done:
                        break
            records.append({"domain": "minigrid", "episode_id": path.stem,
                            "path": path.name, "goal": MINIGRID_GOAL,
                            "steps": steps_taken, "sha256": _sha256(path.parent / path.name)})
    finally:
        env.close()
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Collect real summary inputs with a scripted policy.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scienceworld-asset-dir",
                        default=os.environ.get("SCIENCEWORLD_ASSET_ROOT") or os.environ.get("SCIENCEWORLD_ASSET_DIR"))
    parser.add_argument("--scienceworld-jar", default=os.environ.get("SCIENCEWORLD_JAR", ""))
    parser.add_argument("--tasks", default=",".join(SW_TASKS))
    parser.add_argument("--variations", type=int, default=1)
    parser.add_argument("--scienceworld-steps", type=int, default=48)
    parser.add_argument("--minigrid-episodes", type=int, default=2)
    parser.add_argument("--minigrid-steps", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-scienceworld", action="store_true")
    parser.add_argument("--skip-minigrid", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    if not args.skip_scienceworld:
        records += collect_scienceworld(
            args.output, args.scienceworld_asset_dir or None, args.scienceworld_jar or None,
            [t for t in args.tasks.split(",") if t], args.variations,
            args.scienceworld_steps, args.seed)
    if not args.skip_minigrid:
        records += collect_minigrid(args.output, args.minigrid_episodes,
                                    args.minigrid_steps, args.seed)
    write_json(args.output / "dataset.json", {"seed": args.seed, "traces": records})
    print(json.dumps({"traces": len(records),
                      "scienceworld": sum(r["domain"] == "scienceworld" for r in records),
                      "minigrid": sum(r["domain"] == "minigrid" for r in records)},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
