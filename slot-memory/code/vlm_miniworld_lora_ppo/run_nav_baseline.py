"""Long-episode navigation baseline: short window vs text memory (spec §1-§7).

All conditions share one frozen actor, one task list, one action protocol and
one step budget. ``short_window`` passes only recent frames and the executed
actions between them; ``text_k4``/``text_k1`` add the committed text snapshot
written by the same checkpoint. Nothing is trained.

The actor and summariser only ever see public inputs (target text, RGB frames,
executed actions, the committed snapshot). Simulator truth goes to a separate
``truth.jsonl`` sidecar that the prompt builder and scheduler never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import EnvConfig, RunConfig, load_config
from .data import task_split
from .evaluate import summarise
from .nav_agent import NavAgent
from .nav_env import EnvironmentAdapter
from .nav_execution import ExecutionState
from .nav_history import History
from .nav_memory import MemoryStore, NavMemoryConfig
from .nav_prompts import (ACTION_PREFILL, DEFAULT_TARGET, ACTOR_MODES,
                          action_semantics, prompt_version_for)
from .nav_scheduler import MemoryScheduler
from .nav_summary import SummaryConfig, SummaryStore

CONDITIONS = {
    "short_window": {"memory": False, "k": 4, "events": False, "frames": 4,
                     "actor": "json"},
    "text_k4": {"memory": True, "k": 4, "events": False, "frames": 4,
                "actor": "json"},
    "text_k1": {"memory": True, "k": 1, "events": False, "frames": 4,
                "actor": "json"},
    "text_event_k4": {"memory": True, "k": 4, "events": True, "frames": 4,
                      "actor": "json"},
    "single_frame": {"memory": False, "k": 4, "events": False, "frames": 1,
                     "actor": "json"},
    # one-line JSON action only, no reasoning region
    "action_json": {"memory": False, "k": 4, "events": False, "frames": 4,
                    "actor": "json_line"},
    # next-token logits over the legal action words, no generated text
    "action_logit": {"memory": False, "k": 4, "events": False, "frames": 4,
                     "actor": "logit"},
    "text_k4_action_json": {"memory": True, "k": 4, "events": False, "frames": 4,
                            "actor": "json_line"},
    "text_k4_action_logit": {"memory": True, "k": 4, "events": False, "frames": 4,
                             "actor": "logit"},
    # one-line JSON action plus a fixed-format summary rewritten every k steps
    "json_summary": {"memory": True, "k": 4, "events": False, "frames": 4,
                     "actor": "json_line", "summary": True},
}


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


def _heading(cfg: EnvConfig, index: int) -> float:
    return math.radians(cfg.turn_step_deg) * (index % cfg.scan_turns)


def pair_queue(pairs, episodes: int, offset: int = 0) -> deque:
    """Sharded episode queue over the test-split prefix.

    Indexes run over the whole selection, not the shard, so a shard's pairs keep
    the same seed and heading they would get in a single-process run of the
    concatenated shards; empty ``episodes`` keeps the full-split behaviour.
    """
    start = max(0, int(offset))
    chosen = pairs if not episodes else pairs[start:start + int(episodes)]
    return deque(enumerate(chosen, start=start if episodes else 0))


def _snapshot_digest(snapshot: dict | None) -> str | None:
    if snapshot is None:
        return None
    return hashlib.sha1(json.dumps(snapshot, sort_keys=True,
                                   ensure_ascii=False).encode()).hexdigest()


def _text_digest(text: str | None) -> str | None:
    if not text:
        return None
    return hashlib.sha1(text.encode()).hexdigest()


@dataclass
class Slot:
    adapter: EnvironmentAdapter
    index: int | None = None
    task: tuple | None = None
    active: bool = False
    history: History | None = None
    store: MemoryStore | None = None
    summary: SummaryStore | None = None
    scheduler: MemoryScheduler | None = None
    step: int = 0
    prev_xy: np.ndarray | None = None
    coverage: float = 0.0
    visited: set = field(default_factory=set)
    collisions: int = 0
    revisits: int = 0
    visible_steps: int = 0
    translation: float = 0.0
    turn_steps: int = 0
    turn_only_run: int = 0
    longest_turn_only: int = 0
    forward_blocked: int = 0
    reward_explore: float = 0.0
    reward_goal: float = 0.0
    success: bool = False
    discovered: bool = False
    snapshot_calls: int = 0
    snapshot_tokens_in: int = 0
    snapshot_tokens_out: int = 0
    snapshot_seconds: float = 0.0
    empty_updates: int = 0
    skipped_batches: int = 0
    write_lag: list = field(default_factory=list)
    actor_tokens_in: int = 0
    actor_tokens_out: int = 0
    max_actor_prompt_tokens: int = 0
    steps_over_budget: int = 0
    termination: str = ""
    started: float = 0.0
    execution: ExecutionState | None = None
    start_cell: tuple | None = None
    prev_cell: tuple | None = None
    left_start: bool = False
    left_start_step: int | None = None
    boundary_crossings: int = 0
    forward_progress: int = 0
    progress_m: float = 0.0
    repeated_blocked: int = 0
    blocked_cells: set = field(default_factory=set)
    no_progress_steps: int = 0
    stall_run: int = 0
    longest_no_progress: int = 0
    phase_counts: dict = field(default_factory=dict)
    subgoal_starts: int = 0
    actor_thinking_tokens: int = 0
    actor_answer_tokens: int = 0
    actor_hit_token_limit: int = 0
    actor_missing_final: int = 0
    actor_prob_sums: dict = field(default_factory=dict)
    actor_prob_steps: int = 0
    actor_top_prob_sum: float = 0.0
    actor_entropy_sum: float = 0.0


def _assign(slot: Slot, queue: deque, env_cfg: EnvConfig, condition: str,
            args, mcfg: NavMemoryConfig) -> bool:
    spec = CONDITIONS[condition]
    while queue:
        index, task = queue.popleft()
        try:
            result = slot.adapter.reset(
                seed=index, start=tuple(task[0]), goal=tuple(task[1]),
                heading=_heading(env_cfg, index))
        except ValueError as exc:
            if "placement rejected" not in str(exc):
                raise
            continue
        slot.index = index
        slot.task = (tuple(task[0]), tuple(task[1]))
        slot.active = True
        slot.history = History()
        slot.history.start(result.frame)
        slot.store = (MemoryStore(mcfg)
                      if spec["memory"] and not spec.get("summary") else None)
        slot.summary = (SummaryStore(SummaryConfig(
            max_chars=args.summary_max_chars,
            section_chars=args.summary_section_chars,
            max_new_tokens=args.summarizer_max_new_tokens))
            if spec.get("summary") else None)
        k = args.summary_k if spec.get("summary") and args.summary_k else spec["k"]
        slot.scheduler = (MemoryScheduler(k=k, events_enabled=spec["events"])
                          if spec["memory"] else None)
        slot.step = 0
        slot.prev_xy = np.asarray(result.truth["agent_xy"], np.float64)
        slot.coverage = float(result.truth["coverage"])
        slot.visited = {tuple(result.truth["cell"])} if result.truth["cell"] else set()
        slot.collisions = 0
        slot.revisits = 0
        slot.visible_steps = int(result.truth["target_visible"])
        slot.translation = 0.0
        slot.turn_steps = 0
        slot.turn_only_run = 0
        slot.longest_turn_only = 0
        slot.forward_blocked = 0
        slot.reward_explore = 0.0
        slot.reward_goal = 0.0
        slot.success = False
        slot.discovered = bool(result.truth["discovered"])
        slot.snapshot_calls = 0
        slot.snapshot_tokens_in = 0
        slot.snapshot_tokens_out = 0
        slot.snapshot_seconds = 0.0
        slot.empty_updates = 0
        slot.skipped_batches = 0
        slot.write_lag = []
        slot.actor_tokens_in = 0
        slot.actor_tokens_out = 0
        slot.max_actor_prompt_tokens = 0
        slot.steps_over_budget = 0
        slot.termination = ""
        slot.started = time.time()
        slot.execution = ExecutionState() if args.execution_state_enabled else None
        start_cell = result.truth["cell"]
        start_cell = tuple(start_cell) if start_cell is not None else None
        slot.start_cell = start_cell
        slot.prev_cell = start_cell
        slot.left_start = False
        slot.left_start_step = None
        slot.boundary_crossings = 0
        slot.forward_progress = 0
        slot.progress_m = 0.0
        slot.repeated_blocked = 0
        slot.blocked_cells = set()
        slot.no_progress_steps = 0
        slot.stall_run = 0
        slot.longest_no_progress = 0
        slot.phase_counts = {}
        slot.subgoal_starts = 0
        slot.actor_thinking_tokens = 0
        slot.actor_answer_tokens = 0
        slot.actor_hit_token_limit = 0
        slot.actor_missing_final = 0
        slot.actor_prob_sums = {}
        slot.actor_prob_steps = 0
        slot.actor_top_prob_sum = 0.0
        slot.actor_entropy_sum = 0.0
        return True
    return False


def _env_feedback(action_name: str, moved: float, env_cfg: EnvConfig) -> dict:
    """Public outcome of one action: contact/displacement only, no pose or map."""
    if action_name == "FORWARD":
        return {"result": "moved" if moved >= 0.5 * env_cfg.forward_step else "blocked"}
    return {"result": "turned", "degrees": int(env_cfg.turn_step_deg)}


def _episode_record(slot: Slot, condition: str, env_cfg: EnvConfig) -> dict:
    calls = slot.snapshot_calls
    return {
        "index": slot.index,
        "start": list(slot.task[0]),
        "goal": list(slot.task[1]),
        "condition": condition,
        "heading_deg": round(math.degrees(_heading(env_cfg, slot.index)), 3),
        "steps": slot.step,
        "success": bool(slot.success),
        "discovered": bool(slot.discovered),
        "coverage": float(slot.coverage),
        "rooms_visited": len(slot.visited),
        "revisits": int(slot.revisits),
        "collisions": int(slot.collisions),
        "visible_steps": int(slot.visible_steps),
        "translation": round(slot.translation, 4),
        "turn_steps": int(slot.turn_steps),
        "turn_fraction": slot.turn_steps / slot.step if slot.step else 0.0,
        "longest_turn_only": int(slot.longest_turn_only),
        "forward_blocked": int(slot.forward_blocked),
        "reward_explore": float(slot.reward_explore),
        "reward_goal": float(slot.reward_goal),
        "truncated": slot.termination == "step_budget",
        "termination": slot.termination,
        "snapshot_calls": int(calls),
        "snapshot_tokens_in": int(slot.snapshot_tokens_in),
        "snapshot_tokens_out": int(slot.snapshot_tokens_out),
        "snapshot_seconds": round(slot.snapshot_seconds, 1),
        "empty_updates": int(slot.empty_updates),
        "empty_update_rate": slot.empty_updates / calls if calls else None,
        "skipped_batches": int(slot.skipped_batches),
        "skip_rate": slot.skipped_batches / calls if calls else None,
        "mean_write_lag": float(np.mean(slot.write_lag)) if slot.write_lag else None,
        "actor_tokens_in": int(slot.actor_tokens_in),
        "actor_tokens_out": int(slot.actor_tokens_out),
        "max_actor_prompt_tokens": int(slot.max_actor_prompt_tokens),
        "steps_over_budget": int(slot.steps_over_budget),
        "memory_versions": (slot.summary.version if slot.summary is not None
                            else int(slot.store.version) if slot.store else 0),
        "cursor": int(slot.scheduler.cursor) if slot.scheduler else 0,
        "through_step": (slot.store.snapshot["through_step"]
                         if slot.store is not None else None),
        "final_memory": (slot.summary.text if slot.summary is not None
                         else slot.store.snapshot if slot.store else None),
        "left_start": bool(slot.left_start),
        "left_start_step": slot.left_start_step,
        "boundary_crossings": int(slot.boundary_crossings),
        "forward_progress": int(slot.forward_progress),
        "progress_m": round(slot.progress_m, 4),
        "repeated_blocked": int(slot.repeated_blocked),
        "no_progress_steps": int(slot.no_progress_steps),
        "longest_no_progress": int(slot.longest_no_progress),
        "phase_counts": dict(slot.phase_counts),
        "subgoal_starts": int(slot.subgoal_starts),
        "actor_thinking_tokens": int(slot.actor_thinking_tokens),
        "actor_answer_tokens": int(slot.actor_answer_tokens),
        "actor_hit_token_limit": int(slot.actor_hit_token_limit),
        "actor_missing_final": int(slot.actor_missing_final),
        "mean_action_probs": ({name: value / slot.actor_prob_steps
                               for name, value in slot.actor_prob_sums.items()}
                              if slot.actor_prob_steps else None),
        "mean_top_action_prob": (slot.actor_top_prob_sum / slot.actor_prob_steps
                                 if slot.actor_prob_steps else None),
        "mean_action_entropy": (slot.actor_entropy_sum / slot.actor_prob_steps
                                if slot.actor_prob_steps else None),
        "final_execution": (slot.execution.snapshot()
                            if slot.execution is not None else None),
        "seconds": round(time.time() - slot.started, 1),
    }


def _aggregate(results: list[dict], condition: str) -> dict:
    summary = summarise(results) if results else {"episodes": 0}
    if not results:
        summary["condition"] = condition
        return summary
    steps = sum(r["steps"] for r in results)
    calls = sum(r["snapshot_calls"] for r in results)
    skipped = sum(r["skipped_batches"] for r in results)
    empty = sum(r["empty_updates"] for r in results)
    lags = [r["mean_write_lag"] for r in results if r["mean_write_lag"] is not None]
    summary.update({
        "condition": condition,
        "invalid_actor_episodes": int(sum(r["termination"] == "invalid_actor_output"
                                           for r in results)),
        "snapshot_calls_per_episode": calls / len(results),
        "snapshot_tokens_in_per_episode": (sum(r["snapshot_tokens_in"] for r in results)
                                           / len(results)),
        "snapshot_tokens_out_per_episode": (sum(r["snapshot_tokens_out"] for r in results)
                                            / len(results)),
        "snapshot_seconds_per_episode": (sum(r["snapshot_seconds"] for r in results)
                                         / len(results)),
        "empty_update_rate": empty / calls if calls else None,
        "skip_rate": skipped / calls if calls else None,
        "activation_rate": 1.0 - empty / calls if calls else None,
        "mean_write_lag": float(np.mean(lags)) if lags else None,
        "actor_tokens_in_per_step": (sum(r["actor_tokens_in"] for r in results) / steps
                                     if steps else None),
        "max_actor_prompt_tokens": int(max(r["max_actor_prompt_tokens"]
                                           for r in results)),
        "steps_over_budget": int(sum(r["steps_over_budget"] for r in results)),
        "mean_translation": float(np.mean([r["translation"] for r in results])),
        "mean_turn_fraction": float(np.mean([r["turn_fraction"] for r in results])),
        "mean_forward_blocked": float(np.mean([r["forward_blocked"] for r in results])),
        "left_start_rate": float(np.mean([r["left_start"] for r in results])),
        "mean_left_start_step": (float(np.mean([r["left_start_step"] for r in results
                                                if r["left_start_step"] is not None]))
                                 if any(r["left_start_step"] is not None
                                        for r in results) else None),
        "mean_boundary_crossings": float(np.mean([r["boundary_crossings"]
                                                  for r in results])),
        "mean_forward_progress": float(np.mean([r["forward_progress"]
                                                 for r in results])),
        "mean_progress_m": float(np.mean([r["progress_m"] for r in results])),
        "mean_repeated_blocked": float(np.mean([r["repeated_blocked"]
                                                for r in results])),
        "mean_no_progress_steps": float(np.mean([r["no_progress_steps"]
                                                  for r in results])),
        "mean_longest_no_progress": float(np.mean([r["longest_no_progress"]
                                                    for r in results])),
        "subgoal_starts_per_episode": float(np.mean([r["subgoal_starts"]
                                                     for r in results])),
        "actor_thinking_tokens_per_episode": float(np.mean(
            [r["actor_thinking_tokens"] for r in results])),
        "actor_answer_tokens_per_episode": float(np.mean(
            [r["actor_answer_tokens"] for r in results])),
        "hit_token_limit_rate": float(np.mean([r["actor_hit_token_limit"]
                                                for r in results])),
        "missing_final_rate": float(np.mean([r["actor_missing_final"]
                                              for r in results])),
        "actor_tokens_out_per_step": (sum(r["actor_tokens_out"] for r in results) / steps
                                      if steps else None),
        "mean_action_probs": _mean_action_probs(results),
        "mean_top_action_prob": _mean_optional(results, "mean_top_action_prob"),
        "mean_action_entropy": _mean_optional(results, "mean_action_entropy"),
        "mean_summary_chars": (_mean_optional(
            [{"chars": len(r["final_memory"])} if isinstance(r.get("final_memory"), str)
             else {"chars": None} for r in results], "chars")),
    })
    return summary


def _mean_optional(results: list[dict], key: str):
    values = [r[key] for r in results if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def _mean_action_probs(results: list[dict]) -> dict | None:
    rows = [r["mean_action_probs"] for r in results
            if r.get("mean_action_probs")]
    if not rows:
        return None
    names = sorted({name for row in rows for name in row})
    return {name: float(np.mean([row.get(name, 0.0) for row in rows]))
            for name in names}


def run_condition(cfg: RunConfig, args, out: Path, backend,
                  model_info: dict | None = None,
                  summary_backend=None,
                  summary_model_info: dict | None = None) -> dict:
    condition = args.condition
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; expected one of "
                         f"{sorted(CONDITIONS)}")
    if args.execution_state_enabled and args.decision_prompt != "decomposed":
        raise ValueError("execution_state needs --decision-prompt decomposed")
    if args.few_shot_enabled and args.decision_prompt != "decomposed":
        raise ValueError("few_shot needs --decision-prompt decomposed")
    actor_mode = getattr(args, "actor_mode", "auto")
    if actor_mode == "auto":
        actor_mode = CONDITIONS[condition]["actor"]
    if actor_mode not in ACTOR_MODES:
        raise ValueError(f"unknown actor mode {actor_mode!r}; expected {ACTOR_MODES}")
    if actor_mode != "json":
        if args.thinking_enabled:
            raise ValueError("action_json/action_logit require thinking off")
        if args.decision_prompt != "original":
            raise ValueError("action_json/action_logit need --decision-prompt original")
        if args.execution_state_enabled or args.few_shot_enabled:
            raise ValueError("action_json/action_logit carry no execution state "
                             "or few-shot demonstrations")
        if CONDITIONS[condition]["events"]:
            raise ValueError("action_json/action_logit carry no event schema")
    prompt_version = prompt_version_for(args.decision_prompt, actor_mode)
    semantics = action_semantics(cfg.env.turn_step_deg, cfg.env.forward_step,
                                 cfg.env.action_mode, room_step=cfg.env.room_step)
    action_candidates = None
    if actor_mode == "logit":
        resolver = getattr(backend, "action_candidates", None)
        if resolver is None:
            raise TypeError("backend must provide action_candidates() for logit mode")
        action_candidates = resolver()
    mcfg = NavMemoryConfig(
        window_frames=CONDITIONS[condition]["frames"],
        snapshot_bytes=args.snapshot_bytes,
        cue_chars=args.cue_chars,
        evidence_max=args.evidence_max,
        actor_max_new_tokens=args.actor_max_new_tokens,
        summarizer_max_new_tokens=args.summarizer_max_new_tokens,
    )
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.json")
    (out / "run.json").write_text(json.dumps({
        "argv": None if args is None else list(getattr(args, "argv", None) or []),
        "cwd": os.getcwd(), "time": time.time(), "condition": condition,
        "prompt_version": prompt_version, "target": args.target,
        "decision_prompt": args.decision_prompt,
        "execution_state_enabled": bool(args.execution_state_enabled),
        "thinking_enabled": bool(args.thinking_enabled),
        "thinking_max_new_tokens": int(args.thinking_max_new_tokens),
        "few_shot_enabled": bool(args.few_shot_enabled),
        "actor_mode": actor_mode,
        "action_semantics": semantics,
        "action_prefill": ACTION_PREFILL if actor_mode == "logit" else None,
        "action_candidates": action_candidates,
        "model": model_info,
        "summarizer_model": summary_model_info,
    }, indent=2, default=str))

    adapters = [EnvironmentAdapter(cfg.env) for _ in range(max(1, args.n_envs))]
    geometry = adapters[0].env.geometry
    pairs = task_split(geometry, cfg.data)[args.split]
    queue: deque = pair_queue(pairs, args.episodes,
                              getattr(args, "episodes_offset", 0))
    limit = int(args.max_steps or 384)
    agent = NavAgent(backend, mcfg, target=args.target,
                     events_enabled=CONDITIONS[condition]["events"],
                     step_budget=limit,
                     decision_prompt=args.decision_prompt,
                     execution_state_enabled=bool(args.execution_state_enabled),
                     thinking_enabled=bool(args.thinking_enabled),
                     thinking_max_new_tokens=int(args.thinking_max_new_tokens),
                     few_shot_enabled=bool(args.few_shot_enabled),
                     actor_mode=actor_mode,
                     action_candidates=action_candidates,
                     semantics=semantics,
                     summary_backend=summary_backend)
    slots = [Slot(adapter=adapter) for adapter in adapters]
    for slot in slots:
        _assign(slot, queue, cfg.env, condition, args, mcfg)
    log("nav", {"condition": condition, "episodes": len(pairs),
                "n_envs": len(adapters), "max_steps": limit,
                "window_frames": mcfg.window_frames,
                "memory": CONDITIONS[condition]["memory"],
                "k": CONDITIONS[condition]["k"],
                "events": CONDITIONS[condition]["events"],
                "decision_prompt": args.decision_prompt,
                "execution_state": bool(args.execution_state_enabled),
                "thinking": bool(args.thinking_enabled),
                "thinking_max_new_tokens": int(args.thinking_max_new_tokens),
                "few_shot": bool(args.few_shot_enabled),
                "actor_mode": actor_mode,
                "summary_memory": bool(CONDITIONS[condition].get("summary")),
                "action_semantics": semantics,
                "action_candidates": action_candidates,
                "summarizer_model": (summary_model_info or {}).get("model"),
                "prompt_version": prompt_version})

    if args.save_frames:
        (out / "frames").mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    started = time.time()
    with open(out / "steps.jsonl", "w") as steps_fh, \
            open(out / "truth.jsonl", "w") as truth_fh, \
            open(out / "summaries.jsonl", "w") as summary_fh:
        while any(slot.active for slot in slots):
            active = [slot for slot in slots if slot.active]

            for slot in active:
                if slot.store is None and slot.summary is None:
                    continue
                window = slot.history.window(mcfg.window_frames)
                selection = slot.scheduler.select(window.first_index)
                if selection is None:
                    continue
                pending = selection.batch.end_frame - slot.scheduler.cursor
                summary_mode = slot.summary is not None
                outcome = (agent.summarize_text(slot.summary, slot.history,
                                                selection.batch)
                           if summary_mode else
                           agent.summarize(slot.store, slot.history,
                                           selection.batch))
                slot.snapshot_calls += 1
                slot.snapshot_tokens_in += outcome.prompt_tokens
                slot.snapshot_tokens_out += outcome.output_tokens
                slot.snapshot_seconds += outcome.seconds
                if outcome.ok and not outcome.changed:
                    slot.empty_updates += 1
                if not outcome.ok:
                    slot.skipped_batches += 1
                if outcome.ok:
                    slot.write_lag.append(pending)
                entry = {
                    "episode": slot.index, "step": slot.step,
                    "trigger": selection.trigger,
                    "start_frame": selection.batch.start_frame,
                    "end_frame": selection.batch.end_frame,
                    "pending_transitions": pending,
                    "old_version": outcome.version_before,
                    "new_version": outcome.version_after,
                    "ok": outcome.ok, "reason": outcome.reason,
                    "changed": outcome.changed, "retried": outcome.retried,
                    "calls": outcome.calls, "problems": outcome.problems,
                    "raw": outcome.raw,
                    "prompt_tokens": outcome.prompt_tokens,
                    "output_tokens": outcome.output_tokens,
                    "seconds": round(outcome.seconds, 4),
                    "events": list(selection.events),
                }
                if summary_mode:
                    entry["summary"] = outcome.text
                    entry["summary_chars"] = (len(outcome.text)
                                              if outcome.text else None)
                else:
                    entry["patch"] = outcome.patch
                summary_fh.write(json.dumps(entry, default=str) + "\n")
                slot.scheduler.advance(selection)  # commit and skip both advance
                if outcome.ok and summary_mode:
                    _write(out / "memory" /
                           f"episode-{slot.index:03d}-v{slot.summary.version:03d}.json",
                           {"summary": slot.summary.text})
                elif outcome.ok:
                    snapshot = outcome.candidate
                    _write(out / "memory" / f"episode-{slot.index:03d}-v{slot.store.version:03d}.json",
                           snapshot)

            windows = [slot.history.window(mcfg.window_frames) for slot in active]
            requests = [{
                "window": window,
                "memory": (slot.summary.text or None if slot.summary is not None
                           else slot.store.snapshot if slot.store is not None
                           else None),
                "execution_state": (slot.execution.snapshot()
                                    if slot.execution is not None else None),
            } for slot, window in zip(active, windows)]
            decisions = agent.act_batch(requests)

            for slot, window, decision in zip(active, windows, decisions):
                if slot.scheduler is not None and CONDITIONS[condition]["events"]:
                    slot.scheduler.offer_events(decision.events, window.indices)
                slot.actor_tokens_in += decision.prompt_tokens
                slot.actor_tokens_out += decision.output_tokens
                slot.actor_thinking_tokens += decision.thinking_tokens
                slot.actor_answer_tokens += decision.answer_tokens
                slot.actor_hit_token_limit += int(decision.hit_token_limit)
                slot.actor_missing_final += int(
                    agent.thinking_enabled and not decision.thinking_closed)
                if decision.action_probs:
                    for name, value in decision.action_probs.items():
                        slot.actor_prob_sums[name] = (slot.actor_prob_sums.get(name, 0.0)
                                                      + float(value))
                    slot.actor_prob_steps += 1
                    slot.actor_top_prob_sum += max(decision.action_probs.values())
                    slot.actor_entropy_sum += -sum(
                        p * math.log(p) for p in decision.action_probs.values() if p > 0)
                slot.max_actor_prompt_tokens = max(slot.max_actor_prompt_tokens,
                                                   decision.prompt_tokens)
                if decision.prompt_tokens > args.context_tokens:
                    slot.steps_over_budget += 1
                steps_fh.write(json.dumps({
                    "episode": slot.index, "step": slot.step,
                    "window": [frame.index for frame in window.frames],
                    "window_sha1": [frame.sha1 for frame in window.frames],
                    "window_actions": list(window.actions),
                    "window_feedbacks": list(window.feedbacks),
                    "written_through": (slot.scheduler.cursor
                                        if slot.scheduler else 0),
                    "unwritten": (window.first_index - slot.scheduler.cursor
                                  if slot.scheduler else 0),
                    "memory_version": (slot.summary.version if slot.summary is not None
                                      else slot.store.version if slot.store else None),
                    "memory_through_step": (slot.store.snapshot["through_step"]
                                            if slot.store else None),
                    "memory_sha1": _snapshot_digest(
                        slot.store.snapshot if slot.store else None),
                    "summary_sha1": (_text_digest(slot.summary.text)
                                     if slot.summary is not None else None),
                    "summary_chars": (len(slot.summary.text)
                                      if slot.summary is not None else None),
                    "execution_state_before": (slot.execution.snapshot()
                                               if slot.execution is not None else None),
                    "actor": {
                        "raw": decision.raw,
                        "answer": decision.answer,
                        "thinking": decision.thinking,
                        "payload": decision.payload,
                        "texts": decision.texts,
                        "phase": decision.phase,
                        "subgoal": decision.subgoal,
                        "events": list(decision.events),
                        "action": decision.action_name,
                        "executed": None if decision.invalid else decision.action_name,
                        "invalid": decision.invalid,
                        "repaired": decision.repaired,
                        "fallback": decision.fallback,
                        "problems": decision.problems,
                        "prompt_tokens": decision.prompt_tokens,
                        "output_tokens": decision.output_tokens,
                        "thinking_tokens": decision.thinking_tokens,
                        "answer_tokens": decision.answer_tokens,
                        "hit_token_limit": decision.hit_token_limit,
                        "thinking_closed": decision.thinking_closed,
                        "action_probs": decision.action_probs,
                        "action_logprobs": decision.action_logprobs,
                        "action_mode": agent.actor_mode,
                        "seconds": round(decision.seconds, 4),
                    },
                }, default=str) + "\n")

                if decision.invalid:
                    slot.termination = "invalid_actor_output"
                    record = _episode_record(slot, condition, cfg.env)
                    results.append(record)
                    _write(out / "episodes" / f"episode-{slot.index:03d}.json", record)
                    log("nav", {"episode": len(results), "of": len(pairs),
                                "index": slot.index, "steps": record["steps"],
                                "termination": record["termination"]})
                    _next(slot, queue, cfg.env, condition, args, mcfg)
                    continue

                result = slot.adapter.step(decision.action_name)
                moved = float(np.linalg.norm(
                    np.asarray(result.truth["agent_xy"], np.float64) - slot.prev_xy))
                feedback = _env_feedback(decision.action_name, moved, cfg.env)
                truth_fh.write(json.dumps({
                    "episode": slot.index, "step": slot.step,
                    "action": decision.action_name,
                    "moved": round(moved, 6),
                    "env_feedback": feedback,
                    "truth": result.truth,
                }, default=str) + "\n")
                slot.translation += moved
                cell = result.truth["cell"]
                cell = tuple(cell) if cell is not None else slot.prev_cell
                changed_cell = (cell is not None and slot.prev_cell is not None
                                and cell != slot.prev_cell)
                if changed_cell:
                    slot.boundary_crossings += 1
                    slot.blocked_cells = set()
                    if (not slot.left_start and slot.start_cell is not None
                            and cell != slot.start_cell):
                        slot.left_start = True
                        slot.left_start_step = slot.step + 1
                if moved < 0.5 * cfg.env.forward_step:
                    slot.no_progress_steps += 1
                    slot.stall_run += 1
                    slot.longest_no_progress = max(slot.longest_no_progress,
                                                   slot.stall_run)
                    if decision.action_name == "FORWARD":
                        slot.collisions += 1
                        slot.forward_blocked += 1
                        if cell is not None:
                            if cell in slot.blocked_cells:
                                slot.repeated_blocked += 1
                            else:
                                slot.blocked_cells.add(cell)
                else:
                    slot.stall_run = 0
                    if decision.action_name == "FORWARD":
                        slot.forward_progress += 1
                        slot.progress_m += moved
                if decision.action_name == "FORWARD":
                    slot.turn_only_run = 0
                else:
                    slot.turn_steps += 1
                    slot.turn_only_run += 1
                    slot.longest_turn_only = max(slot.longest_turn_only,
                                                 slot.turn_only_run)
                if cell is not None:
                    if cell in slot.visited:
                        slot.revisits += 1
                    slot.visited.add(cell)
                slot.prev_cell = cell
                if slot.execution is not None:
                    starts = slot.execution.starts
                    slot.execution.update(decision.phase, decision.subgoal)
                    slot.subgoal_starts += slot.execution.starts - starts
                    key = decision.phase or "unreported"
                    slot.phase_counts[key] = slot.phase_counts.get(key, 0) + 1
                slot.step += 1
                slot.prev_xy = np.asarray(result.truth["agent_xy"], np.float64)
                slot.coverage = float(result.truth["coverage"])
                slot.visible_steps += int(result.truth["target_visible"])
                slot.discovered = slot.discovered or bool(result.truth["discovered"])
                slot.success = slot.success or bool(result.truth["success"])
                slot.reward_explore = float(result.truth["reward_explore"])
                slot.reward_goal = float(result.truth["reward_goal"])
                slot.history.append(decision.action_name, result.frame,
                                    feedback=feedback)
                if args.save_frames:
                    from PIL import Image
                    Image.fromarray(np.ascontiguousarray(result.frame, np.uint8)).save(
                        out / "frames" /
                        f"ep-{slot.index:03d}-step-{slot.step:05d}.png")

                if slot.success:
                    slot.termination = "success"
                elif result.truncated or slot.step >= limit:
                    slot.termination = "step_budget" if slot.step >= limit else "env_truncated"
                if not slot.termination:
                    continue
                record = _episode_record(slot, condition, cfg.env)
                if slot.termination == "step_budget":
                    record["truncated"] = True
                results.append(record)
                _write(out / "episodes" / f"episode-{slot.index:03d}.json", record)
                log("nav", {"episode": len(results), "of": len(pairs),
                            "index": slot.index, "steps": record["steps"],
                            "success": record["success"],
                            "termination": record["termination"],
                            "coverage": round(record["coverage"], 4),
                            "snapshot_calls": record["snapshot_calls"],
                            "skipped_batches": record["skipped_batches"]})
                _next(slot, queue, cfg.env, condition, args, mcfg)

    summary = _aggregate(results, condition)
    summary["wall_seconds"] = round(time.time() - started, 1)
    for adapter in adapters:
        adapter.close()
    result = {"condition": condition, "model": model_info,
              "summary": summary, "nav_config": {
                  "window_frames": mcfg.window_frames,
                  "snapshot_bytes": mcfg.snapshot_bytes,
                  "cue_chars": mcfg.cue_chars,
                  "evidence_max": mcfg.evidence_max,
                  "k": CONDITIONS[condition]["k"],
                  "events": CONDITIONS[condition]["events"],
                  "target": args.target,
                  "decision_prompt": args.decision_prompt,
                  "execution_state_enabled": bool(args.execution_state_enabled),
                  "thinking_enabled": bool(args.thinking_enabled),
                  "thinking_max_new_tokens": int(args.thinking_max_new_tokens),
                  "few_shot_enabled": bool(args.few_shot_enabled),
                  "actor_mode": actor_mode,
                  "summary_memory": bool(CONDITIONS[condition].get("summary")),
                  "summary_max_chars": (args.summary_max_chars
                                        if CONDITIONS[condition].get("summary")
                                        else None),
                  "summary_section_chars": (args.summary_section_chars
                                            if CONDITIONS[condition].get("summary")
                                            else None),
                  "summary_k": (args.summary_k or CONDITIONS[condition]["k"]
                                if CONDITIONS[condition].get("summary")
                                else None),
                  "action_semantics": semantics,
                  "action_prefill": (ACTION_PREFILL if actor_mode == "logit" else None),
                  "action_candidates": action_candidates,
                  "max_images": args.max_images,
                  "max_num_seqs": args.max_num_seqs,
                  "prompt_version": prompt_version},
              "episodes": results, "config_hash": cfg.config_hash(),
              "output": str(out)}
    _write(out / "result.json", result)
    log("nav", summary)
    return result


def _next(slot: Slot, queue: deque, env_cfg: EnvConfig, condition: str, args,
          mcfg: NavMemoryConfig) -> None:
    if not _assign(slot, queue, env_cfg, condition, args, mcfg):
        slot.active = False
        slot.history = None
        slot.store = None
        slot.summary = None
        slot.scheduler = None
        slot.execution = None


class ScriptedNavBackend:
    """Deterministic stand-in for ``--dry-run``: no model, no torch."""

    def __init__(self):
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def generate_batch(self, batch, max_new_tokens, enable_thinking=False):
        out = []
        for messages, _images in batch:
            self.calls += 1
            system = str(messages[0]["content"])
            if system.startswith("You maintain the fixed-format memory"):
                text = ("goal: find the red cube\n"
                        "map: scripted corridor with one opening\n"
                        "tried: scripted forward and turn attempts\n"
                        "next: scripted next waypoint")
            elif system.startswith("You write persistent text memory"):
                text = json.dumps(self._empty_patch(messages))
            elif "single line" in system:
                name = "FORWARD" if self.calls % 4 else "LEFT"
                text = json.dumps({"action": name})
            else:
                name = "FORWARD" if self.calls % 4 else "LEFT"
                schema = " ".join(str(item.get("text", ""))
                                  for item in messages[-1]["content"]
                                  if isinstance(item, dict))
                payload = {"observation": "scripted frame",
                           "belief_update": "unknown",
                           "decision_note": "scripted"}
                if "\"phase\"" in schema:
                    payload["phase"] = "inspect_area"
                if "\"subgoal\"" in schema:
                    payload["subgoal"] = {"status": "new",
                                          "target_cue": "scripted cue",
                                          "ref_frame": 0,
                                          "completion_condition": "scripted",
                                          "expected_change": "scripted"}
                if "\"events\"" in schema:
                    payload["events"] = []
                payload["action"] = name
                text = json.dumps(payload)
                if enable_thinking:
                    text = "scripted reasoning\n<｜end▁of▁thinking｜>\n" + text
            out.append(ScriptedReply(text=text, prompt_tokens=64,
                                     output_tokens=self.count_tokens(text),
                                     seconds=0.0))
        return out

    def action_candidates(self, actions=("LEFT", "RIGHT", "FORWARD"),
                          prefill=ACTION_PREFILL):
        return {name: {"text": " " + name, "token_id": 9000 + index}
                for index, name in enumerate(actions)}

    def score_batch(self, batch, candidates, prefill=ACTION_PREFILL):
        out = []
        names = list(candidates)
        for _ in batch:
            self.calls += 1
            choice = names[self.calls % len(names)]
            probs = {name: (0.6 if name == choice else 0.2) for name in names}
            out.append(ScriptedScores(
                choice=choice, probs=probs,
                logprobs={name: math.log(value) for name, value in probs.items()},
                prompt_tokens=64, output_tokens=1, seconds=0.0,
                candidate_tokens={name: candidates[name]["token_id"]
                                  for name in names},
                sampled_text=choice))
        return out

    @staticmethod
    def _empty_patch(messages) -> dict:
        text = " ".join(str(item.get("text", "")) for item in messages[-1]["content"]
                        if isinstance(item, dict))
        match = re.search(r"frames (\d+)\.\.(\d+)", text)
        through = int(match.group(2)) if match else 0
        return {"through_step": through, "upsert": {},
                "clear_last_place_hypothesis": False, "delete": []}


@dataclass
class ScriptedReply:
    text: str
    prompt_tokens: int
    output_tokens: int
    seconds: float


@dataclass
class ScriptedScores:
    choice: str
    probs: dict
    logprobs: dict
    prompt_tokens: int
    output_tokens: int
    seconds: float
    candidate_tokens: dict
    sampled_text: str = ""


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description="frozen-VLM navigation baseline (short window vs text memory)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--condition", default="short_window", choices=sorted(CONDITIONS))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--episodes-offset", type=int, default=0,
                        help="start index into the test split; shard r of an "
                             "N-way split uses r * episodes so per-pair seeds "
                             "and headings match a single-process run")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--snapshot-bytes", type=int, default=12 * 1024)
    parser.add_argument("--cue-chars", type=int, default=120)
    parser.add_argument("--evidence-max", type=int, default=8)
    parser.add_argument("--actor-max-new-tokens", type=int, default=160)
    parser.add_argument("--summarizer-max-new-tokens", type=int, default=640)
    parser.add_argument("--summary-max-chars", type=int, default=600,
                        help="hard cap on the fixed-format summary text")
    parser.add_argument("--summary-section-chars", type=int, default=140,
                        help="per-section cap before the whole-text cap applies")
    parser.add_argument("--summary-k", type=int, default=0,
                        help="summary rewrite cadence; 0 keeps the condition's k")
    parser.add_argument("--context-tokens", type=int, default=4096,
                        help="audit only: counts actor prompts above this budget")
    parser.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size")
    parser.add_argument("--gpu-mem", type=float, default=0.85,
                        help="vLLM gpu_memory_utilization")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-images", type=int, default=8,
                        help="vLLM limit_mm_per_prompt; K=4 needs up to 5, "
                             "summary arms need summary_k+1")
    parser.add_argument("--max-num-seqs", type=int, default=0,
                        help="vLLM max_num_seqs; GDN models need <= available "
                             "Mamba blocks (27B needs ~128)")
    parser.add_argument("--summarizer-model", default=None,
                        help="separate frozen checkpoint for memory rewrites; "
                             "the actor keeps --model")
    parser.add_argument("--summarizer-gpu-mem", type=float, default=0.55,
                        help="vLLM gpu_memory_utilization for the summariser; "
                             "shares the card with the actor engine")
    parser.add_argument("--summarizer-max-model-len", type=int, default=8192)
    parser.add_argument("--summarizer-max-num-seqs", type=int, default=0,
                        help="0 keeps --max-num-seqs")
    parser.add_argument("--summarizer-tp", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--decision-prompt", default="original",
                        choices=["original", "decomposed"])
    parser.add_argument("--execution-state-enabled", action="store_true",
                        help="decomposed prompt only: carry a per-episode subgoal block")
    parser.add_argument("--thinking-enabled", action="store_true",
                        help="native reasoning region; final JSON answer is parsed alone")
    parser.add_argument("--thinking-max-new-tokens", type=int, default=1024,
                        help="generation cap when thinking is enabled (try 1024 or 2048)")
    parser.add_argument("--few-shot-enabled", action="store_true",
                        help="decomposed prompt only: three development demonstrations")
    parser.add_argument("--actor-mode", default="auto",
                        choices=["auto"] + list(ACTOR_MODES),
                        help="actor output contract: json (schema reply), json_line "
                             "(one-line JSON action), logit (score action tokens); "
                             "auto uses the condition default")
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.argv = list(argv) if argv is not None else None

    cfg = load_config(args.config)
    run_name = args.run_name or f"nav_{args.condition}_s{args.seed}"
    out = _resolve_output(args.out, run_name)
    summary_backend = None
    summary_model_info = None
    if args.dry_run:
        backend = ScriptedNavBackend()
        model_info = {"backend": "dry-run", "model": None}
    else:
        from .run_long_episode import _resolve_model

        if args.summarizer_model:
            if args.backend != "vllm":
                raise SystemExit("--summarizer-model needs --backend vllm")
            if not CONDITIONS[args.condition].get("summary"):
                raise SystemExit(f"{args.condition} has no memory rewrite, so "
                                 "--summarizer-model would never be called")
        model_path = _resolve_model(args.model)
        model_cfg = type(cfg.model)(**{**cfg.model.__dict__, "model_path": str(model_path)})
        if args.backend == "vllm":
            from .vlm_backend import VLLMVLM

            if CONDITIONS[args.condition].get("summary"):
                need = (args.summary_k or CONDITIONS[args.condition]["k"]) + 1
                if need > args.max_images:
                    raise SystemExit(f"{args.condition} sends {need} frames per "
                                     f"summary request but --max-images="
                                     f"{args.max_images}; raise it")
            backend = VLLMVLM(model_cfg, tensor_parallel_size=args.tp,
                              gpu_memory_utilization=args.gpu_mem,
                              max_model_len=args.max_model_len,
                              max_images=args.max_images,
                              enforce_eager=args.enforce_eager,
                              max_num_seqs=args.max_num_seqs)
            model_info = {"backend": "vllm", "model": str(model_path),
                          "dtype": model_cfg.dtype, "tp": args.tp,
                          "gpu_mem": args.gpu_mem,
                          "max_model_len": args.max_model_len,
                          "max_images": args.max_images,
                          "max_num_seqs": args.max_num_seqs}
            if args.summarizer_model:
                summarizer_path = _resolve_model(args.summarizer_model)
                summarizer_cfg = type(cfg.model)(**{
                    **cfg.model.__dict__, "model_path": str(summarizer_path)})
                summary_backend = VLLMVLM(
                    summarizer_cfg, tensor_parallel_size=args.summarizer_tp,
                    gpu_memory_utilization=args.summarizer_gpu_mem,
                    max_model_len=args.summarizer_max_model_len,
                    max_images=args.max_images,
                    enforce_eager=args.enforce_eager,
                    max_num_seqs=(args.summarizer_max_num_seqs
                                  or args.max_num_seqs))
                summary_model_info = {
                    "backend": "vllm", "model": str(summarizer_path),
                    "dtype": summarizer_cfg.dtype, "tp": args.summarizer_tp,
                    "gpu_mem": args.summarizer_gpu_mem,
                    "max_model_len": args.summarizer_max_model_len}
        else:
            from .vlm_backend import HFVLM

            backend = HFVLM(model_cfg)
            model_info = {"backend": "hf", "model": str(model_path),
                          "dtype": model_cfg.dtype, "device": model_cfg.device}
    result = run_condition(cfg, args, out, backend, model_info,
                           summary_backend=summary_backend,
                           summary_model_info=summary_model_info)
    return result


if __name__ == "__main__":
    main()
