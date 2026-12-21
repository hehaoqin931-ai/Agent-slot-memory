"""Frozen-VLM long-episode memory study on the fixed 8x8 maze.

Two arms share one checkpoint, one task list and one action contract:

``--memory none``
    The actor sees only the most recent ``window_rounds`` rounds plus the
    current frame. Nothing is summarised; this is the truncation baseline.

``--memory structured``
    Rounds that fall out of the window are folded into a structured JSON memory
    by a second call on the same frozen weights (different prompt, same
    checkpoint). The new memory replaces the old one, so its size is capped.

Nothing here trains anything: no adapter, no optimiser, no weight update. The
archive under ``out/`` keeps only public feedback for the model, and puts
simulator truth in a separate ``audit`` field.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .agent_memory import (EpisodeWindow, LongEpisodeAgent, MemoryConfig, Round,
                           empty_memory, obs_sha1)
from .config import EnvConfig, RunConfig, load_config
from .data import task_split
from .env import make_env
from .evaluate import summarise

ARMS = ("none", "structured")


def log(stage: str, payload) -> None:
    print(f"[{stage}] {json.dumps(payload, default=str)}", flush=True)


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def _resolve_output(explicit: str | None, run_name: str) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    root = os.environ.get("PRIMUS_SAVE_CHECKPOINT_DIR") or os.environ.get(
        "PRIMUS_OSS_WORKSPACE_DIR") or "runs"
    return Path(root) / run_name


def _resolve_model(explicit: str | None) -> Path:
    """Same lookup as ``run_primus.resolve_model_path`` without importing torch."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    mount = os.environ.get("PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR")
    if mount:
        root = Path(mount)
        iteration = os.environ.get("PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME")
        if iteration and (root / iteration).exists():
            return (root / iteration).resolve()
        candidates = sorted(p for p in root.iterdir() if (p / "config.json").exists())
        if len(candidates) == 1:
            return candidates[0].resolve()
        if len(candidates) > 1:
            raise RuntimeError(f"multiple models under {root}: {candidates}; "
                               "set PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME")
    source = os.environ.get("PRIMUS_SOURCE_CHECKPOINT_DIR")
    if source and (Path(source) / "config.json").exists():
        return Path(source).resolve()
    raise RuntimeError("no model path: pass --model")


def _heading(cfg: EnvConfig, index: int) -> float:
    return math.radians(cfg.turn_step_deg) * (index % cfg.scan_turns)


def public_feedback(prev_xy, info: dict, action: int, cfg: EnvConfig) -> dict:
    """What the robot can legitimately observe about its own action.

    Deliberately excludes pose, cell, goal, coverage and delta-area: those are
    simulator truth and must not reach the actor or the summariser.
    """
    moved = float(np.linalg.norm(np.asarray(info["agent_xy"], np.float64) - prev_xy))
    return {
        "blocked": bool(action == 2 and moved < 0.5 * cfg.forward_step),
        "target_visible": bool(info["target_visible"]),
        "success": bool(info["success"]),
    }


def _summary_of(payload) -> str:
    if isinstance(payload, dict):
        value = payload.get("observation_summary")
        if isinstance(value, str):
            return value
    return ""


def _memory_digest(memory: dict | None) -> str | None:
    if memory is None:
        return None
    return hashlib.sha1(
        json.dumps(memory, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass
class Slot:
    env: object
    index: int | None = None
    task: tuple | None = None
    active: bool = False
    window: EpisodeWindow | None = None
    memory: dict | None = None
    obs: np.ndarray | None = None
    step: int = 0
    prev_xy: np.ndarray | None = None
    visited: set = field(default_factory=set)
    collisions: int = 0
    revisits: int = 0
    visible_steps: int = 0
    reward_explore: float = 0.0
    reward_goal: float = 0.0
    success: bool = False
    discovered: bool = False
    compressions: int = 0
    compression_failures: int = 0
    parse_failures: int = 0
    repaired: int = 0
    steps_over_budget: int = 0
    max_prompt_tokens: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    summary_prompt_tokens: int = 0
    summary_output_tokens: int = 0
    started: float = 0.0


def _assign(slot: Slot, queue: deque, cfg: EnvConfig, mode: str,
            mcfg: MemoryConfig) -> bool:
    while queue:
        index, task = queue.popleft()
        try:
            obs, info = slot.env.reset(
                seed=index,
                options={"start": tuple(task[0]), "goal": tuple(task[1]),
                         "heading": _heading(cfg, index)})
        except ValueError as exc:
            if "placement rejected" not in str(exc):
                raise
            continue
        slot.index = index
        slot.task = (tuple(task[0]), tuple(task[1]))
        slot.active = True
        slot.window = EpisodeWindow(mcfg)
        slot.memory = empty_memory() if mode == "structured" else None
        slot.obs = obs
        slot.step = 0
        slot.prev_xy = np.asarray(info["agent_xy"], np.float64)
        cell = info["cell"]
        slot.visited = {cell} if cell is not None else set()
        slot.collisions = 0
        slot.revisits = 0
        slot.visible_steps = int(bool(info["target_visible"]))
        slot.reward_explore = 0.0
        slot.reward_goal = 0.0
        slot.success = False
        slot.discovered = bool(info["discovered"])
        slot.compressions = 0
        slot.compression_failures = 0
        slot.parse_failures = 0
        slot.repaired = 0
        slot.steps_over_budget = 0
        slot.max_prompt_tokens = 0
        slot.prompt_tokens = 0
        slot.output_tokens = 0
        slot.summary_prompt_tokens = 0
        slot.summary_output_tokens = 0
        slot.started = time.time()
        return True
    return False


def _episode_record(slot: Slot, info: dict, mode: str, env_cfg: EnvConfig) -> dict:
    return {
        "index": slot.index,
        "start": list(slot.task[0]),
        "goal": list(slot.task[1]),
        "steps": slot.step,
        "success": bool(slot.success),
        "discovered": bool(slot.discovered),
        "coverage": float(info["coverage"]),
        "rooms_visited": len(slot.visited),
        "revisits": int(slot.revisits),
        "collisions": int(slot.collisions),
        "visible_steps": int(slot.visible_steps),
        "reward_explore": float(slot.reward_explore),
        "reward_goal": float(slot.reward_goal),
        "truncated": bool(info.get("truncated", False)),
        "heading_deg": round(math.degrees(_heading(env_cfg, slot.index)), 3),
        "memory": mode,
        "compressions": int(slot.compressions),
        "compression_failures": int(slot.compression_failures),
        "parse_failures": int(slot.parse_failures),
        "repaired": int(slot.repaired),
        "steps_over_budget": int(slot.steps_over_budget),
        "max_actor_prompt_tokens": int(slot.max_prompt_tokens),
        "actor_prompt_tokens": int(slot.prompt_tokens),
        "actor_output_tokens": int(slot.output_tokens),
        "summary_prompt_tokens": int(slot.summary_prompt_tokens),
        "summary_output_tokens": int(slot.summary_output_tokens),
        "final_memory": slot.memory,
        "seconds": round(time.time() - slot.started, 1),
    }


def _aggregate(results: list[dict], mode: str) -> dict:
    summary = summarise(results)
    if not results:
        summary["memory"] = mode
        return summary
    steps = sum(r["steps"] for r in results)
    compressions = sum(r["compressions"] for r in results)
    failures = sum(r["compression_failures"] for r in results)
    parse_failures = sum(r["parse_failures"] for r in results)
    summary.update({
        "memory": mode,
        "parse_failure_rate": parse_failures / steps if steps else None,
        "repaired_steps": int(sum(r["repaired"] for r in results)),
        "mean_compressions": compressions / len(results),
        "compression_failure_rate": failures / compressions if compressions else None,
        "steps_over_budget": int(sum(r["steps_over_budget"] for r in results)),
        "max_actor_prompt_tokens": int(max(r["max_actor_prompt_tokens"] for r in results)),
        "actor_prompt_tokens_per_step": (sum(r["actor_prompt_tokens"] for r in results)
                                         / steps if steps else None),
        "summary_tokens_per_episode": (sum(r["summary_prompt_tokens"]
                                           + r["summary_output_tokens"]
                                           for r in results) / len(results)),
    })
    return summary


def run_memory_study(cfg: RunConfig, args, out: Path, backend,
                     model_info: dict | None = None) -> dict:
    mode = args.memory
    if mode not in ARMS:
        raise ValueError(f"unknown memory arm {mode!r}; expected one of {ARMS}")
    mcfg = MemoryConfig(
        window_rounds=args.window_rounds,
        compress_every=args.compress_every,
        actor_max_new_tokens=args.actor_max_new_tokens,
        summarizer_max_new_tokens=args.summarizer_max_new_tokens,
        context_token_budget=args.context_tokens,
        memory_token_cap=args.memory_tokens,
        list_cap=args.list_cap,
        string_cap=args.string_cap,
    )
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.json")
    (out / "run.json").write_text(json.dumps(
        {"argv": None if args is None else list(getattr(args, "argv", [])),
         "cwd": os.getcwd(), "time": time.time(), "memory": mode}, indent=2))

    envs = [make_env(cfg.env) for _ in range(max(1, args.n_envs))]
    geometry = envs[0].geometry
    pairs = task_split(geometry, cfg.data)[args.split]
    if args.episodes:
        pairs = pairs[: args.episodes]
    queue: deque = deque(enumerate(pairs))
    limit = int(args.max_steps or cfg.env.episode_cap)
    agent = LongEpisodeAgent(backend, mcfg)
    slots = [Slot(env=env) for env in envs]
    for slot in slots:
        _assign(slot, queue, cfg.env, mode, mcfg)
    log("long", {"memory": mode, "episodes": len(pairs), "n_envs": len(envs),
                 "max_steps": limit, "window_rounds": mcfg.window_rounds,
                 "compress_every": mcfg.compress_every,
                 "context_tokens": mcfg.context_token_budget,
                 "memory_tokens": mcfg.memory_token_cap})

    if args.save_frames:
        (out / "frames").mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    started = time.time()
    with open(out / "steps.jsonl", "w") as steps_fh, \
            open(out / "compressions.jsonl", "w") as comp_fh:
        while any(slot.active for slot in slots):
            active = [slot for slot in slots if slot.active]
            requests = [{
                "memory": slot.memory if mode == "structured" else None,
                "window": slot.window.rounds,
                "frame": slot.obs,
                "step": slot.step,
                "cap": limit,
            } for slot in active]
            responses = agent.act_batch(requests)

            for slot, resp in zip(active, responses):
                obs, reward, terminated, truncated, info = slot.env.step(resp.action)
                feedback = public_feedback(slot.prev_xy, info, resp.action, cfg.env)
                frame = slot.obs
                rnd = Round(step=slot.step, frame=frame, obs_sha1=obs_sha1(frame),
                            raw_output=resp.raw, action=resp.action,
                            action_name=resp.action_name, feedback=feedback,
                            observation_summary=_summary_of(resp.payload))

                slot.prompt_tokens += resp.prompt_tokens
                slot.output_tokens += resp.output_tokens
                slot.max_prompt_tokens = max(slot.max_prompt_tokens, resp.prompt_tokens)
                if resp.prompt_tokens > mcfg.context_token_budget:
                    slot.steps_over_budget += 1
                slot.parse_failures += 0 if resp.parse_ok else 1
                slot.repaired += int(resp.repaired)

                steps_fh.write(json.dumps({
                    "episode": slot.index, "step": slot.step,
                    "frame_sha1": rnd.obs_sha1,
                    "memory_mode": mode,
                    "memory_sha1": _memory_digest(slot.memory),
                    "window_steps": [item.step for item in slot.window.rounds],
                    "actor": {"raw_output": resp.raw, "payload": resp.payload,
                              "action": resp.action_name,
                              "parse_ok": resp.parse_ok, "repaired": resp.repaired,
                              "prompt_tokens": resp.prompt_tokens,
                              "output_tokens": resp.output_tokens,
                              "seconds": round(resp.seconds, 4)},
                    "feedback": feedback,
                    "audit": {"agent_xy": [float(v) for v in info["agent_xy"]],
                              "heading_deg": round(math.degrees(float(info["heading"])), 3),
                              "cell": info["cell"], "coverage": float(info["coverage"]),
                              "delta_area": float(info["delta_area"])},
                }, default=str) + "\n")
                if args.save_frames:
                    from PIL import Image
                    name = f"ep-{slot.index:03d}-step-{slot.step:05d}.png"
                    Image.fromarray(np.ascontiguousarray(frame, np.uint8)).save(
                        out / "frames" / name)

                due = slot.window.push(rnd)
                if mode == "structured" and due:
                    pending = slot.window.evict()
                    new_memory, meta = agent.summarize(slot.memory, pending)
                    slot.compressions += 1
                    slot.summary_prompt_tokens += int(meta.get("prompt_tokens") or 0)
                    slot.summary_output_tokens += int(meta.get("output_tokens") or 0)
                    if meta["ok"]:
                        slot.memory = new_memory
                    else:
                        slot.compression_failures += 1
                    comp_fh.write(json.dumps({
                        "episode": slot.index, "step": slot.step,
                        "pending_steps": [item.step for item in pending],
                        "ok": bool(meta["ok"]), "reason": meta.get("reason"),
                        "memory_tokens": meta.get("tokens"),
                        "problems": meta.get("problems"), "repaired": meta.get("repaired"),
                        "prompt_tokens": meta.get("prompt_tokens"),
                        "output_tokens": meta.get("output_tokens"),
                        "memory": new_memory if meta["ok"] else None,
                    }, default=str) + "\n")
                elif mode != "structured":
                    slot.window.evict()  # the truncation arm never keeps a backlog

                moved = float(np.linalg.norm(
                    np.asarray(info["agent_xy"], np.float64) - slot.prev_xy))
                if resp.action == 2 and moved < 0.5 * cfg.env.forward_step:
                    slot.collisions += 1
                cell = info["cell"]
                if cell is not None:
                    if cell in slot.visited:
                        slot.revisits += 1
                    slot.visited.add(cell)
                slot.step += 1
                slot.obs = obs
                slot.prev_xy = np.asarray(info["agent_xy"], np.float64)
                slot.visible_steps += int(bool(info["target_visible"]))
                slot.discovered = slot.discovered or bool(info["discovered"])
                slot.success = slot.success or bool(info["success"])
                slot.reward_explore = float(info["reward_explore"])
                slot.reward_goal = float(info["reward_goal"])

                done = terminated or truncated or slot.step >= limit
                if not done:
                    continue
                record = _episode_record(slot, info, mode, cfg.env)
                results.append(record)
                _write(out / "episodes" / f"episode-{slot.index:03d}.json", record)
                log("long", {"episode": len(results), "of": len(pairs),
                             "index": slot.index, "steps": record["steps"],
                             "success": record["success"],
                             "discovered": record["discovered"],
                             "coverage": round(record["coverage"], 4),
                             "compressions": record["compressions"],
                             "parse_failures": record["parse_failures"],
                             "seconds": record["seconds"]})
                if not _assign(slot, queue, cfg.env, mode, mcfg):
                    slot.active = False
                    slot.window = None
                    slot.memory = None
                    slot.obs = None

    summary = _aggregate(results, mode)
    summary["wall_seconds"] = round(time.time() - started, 1)
    for env in envs:
        env.close()
    result = {"memory": mode, "model": model_info, "summary": summary,
              "memory_config": asdict(mcfg), "episodes": results,
              "config_hash": cfg.config_hash(), "output": str(out)}
    _write(out / "result.json", result)
    log("long", summary)
    return result


class ScriptedBackend:
    """Deterministic stand-in for ``--dry-run``: no model, no torch."""

    def __init__(self):
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def generate_batch(self, batch, max_new_tokens):
        out = []
        for messages, _images in batch:
            self.calls += 1
            system = str(messages[0]["content"])
            if system.startswith("You maintain a compact memory"):
                text = json.dumps(_scripted_memory())
            else:
                name = "forward" if self.calls % 4 else ("left" if self.calls % 8 else "right")
                text = json.dumps({"observation_summary": "scripted frame",
                                   "belief_update": "unknown",
                                   "decision_note": "scripted",
                                   "action": name})
            out.append(ScriptedResult(text=text, prompt_tokens=64,
                                      output_tokens=self.count_tokens(text),
                                      seconds=0.0))
        return out


@dataclass
class ScriptedResult:
    text: str
    prompt_tokens: int
    output_tokens: int
    seconds: float


def _scripted_memory() -> dict:
    memory = empty_memory()
    memory["current_belief"] = {"description": "scripted memory",
                                "confidence": 0.1, "source_steps": []}
    return memory


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description="frozen-VLM long-episode memory study (no training)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=None,
                        help="checkpoint dir; first planned model is Qwen3.5-9B")
    parser.add_argument("--out", default=None)
    parser.add_argument("--run-name", default="miniworld_long_episode_9b")
    parser.add_argument("--memory", default="structured", choices=ARMS,
                        help="structured = summariser memory; none = truncation baseline")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--episodes", type=int, default=8,
                        help="pilot default, not an approved evaluation budget")
    parser.add_argument("--n-envs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=512,
                        help="per-episode step cap; 0 = env episode_cap")
    parser.add_argument("--window-rounds", type=int, default=4)
    parser.add_argument("--compress-every", type=int, default=8)
    parser.add_argument("--context-tokens", type=int, default=4096)
    parser.add_argument("--memory-tokens", type=int, default=512)
    parser.add_argument("--actor-max-new-tokens", type=int, default=160)
    parser.add_argument("--summarizer-max-new-tokens", type=int, default=512)
    parser.add_argument("--list-cap", type=int, default=8)
    parser.add_argument("--string-cap", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="scripted backend; exercises the loop without a model")
    args = parser.parse_args(argv)
    args.argv = list(argv if argv is not None else [])

    out = _resolve_output(args.out, args.run_name)
    model_info: dict = {"backend": "scripted"}
    if args.dry_run:
        cfg = load_config(args.config)
        backend = ScriptedBackend()
    else:
        from .vlm_backend import HFVLM

        model_path = str(_resolve_model(args.model))
        cfg = load_config(args.config, {"model.model_path": model_path})
        backend = HFVLM(cfg.model)
        model_info = {"backend": "hf", "model_path": model_path,
                      "model_class": backend.model_class, "dtype": cfg.model.dtype,
                      "device": cfg.model.device}
    result = run_memory_study(cfg, args, out, backend, model_info)
    return result


if __name__ == "__main__":
    main()
