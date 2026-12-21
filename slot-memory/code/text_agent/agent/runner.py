"""Episode runner: atomic execution, one format recovery, optional text memory."""

from __future__ import annotations

import json
import os
import queue
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from ..contracts import EpisodeSpec, Transition
from ..envs.base import TextEnv
from . import menu as menu_mod
from .memory import MemoryState, MemoryWriter
from .parsing import ActionParseError, parse_action
from .policy import Policy
from .prompts import build_actor_messages, build_recovery_messages
from .render import render_recent


@dataclass
class EpisodeConfig:
    window: int = 8
    memory_mode: str = "short_window"  # short_window | text_memory
    action_mode: str = "free_form"  # free_form | admissible_exact | admissible_menu
    recovery: bool = True
    recovery_retries: int = 1
    prompt_version: str = "v1"  # v1 | v2
    fallback_action: str = ""  # executed when every parse attempt fails
    memory_batch: int = 4
    record_reasoning: bool = False
    record_prompts: bool = False

    def __post_init__(self) -> None:
        if self.action_mode == "admissible_menu" and self.prompt_version != "v2":
            raise ValueError("admissible_menu requires prompt_version=v2")

    def condition_name(self, thinking: str) -> str:
        base = f"{thinking}__{self.action_mode}__{self.memory_mode}"
        # v1 keeps its historical directory names so old runs stay comparable.
        return base if self.prompt_version == "v1" else f"{base}__{self.prompt_version}"


def _parse_options(cfg: EpisodeConfig) -> dict:
    if cfg.prompt_version != "v2":
        return {}
    return {"strip_fence": True, "reject_placeholder": True, "normalize_admissible": True}


def _describe_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def run_episode(
    spec: EpisodeSpec,
    env: TextEnv,
    actor: Policy,
    cfg: EpisodeConfig,
    condition: str,
    thinking: str,
    memory_writer: MemoryWriter | None = None,
) -> dict:
    started = time.monotonic()
    history: list[Transition] = []
    step_records: list[dict] = []
    request_log: list[dict] = []
    parse_errors: Counter[str] = Counter()
    generation = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0}
    protocol = {
        "first_answer_ok": None,
        "recovered": False,
        "reasoning_only_truncation": 0,
        "admissible_checks": 0,
        "admissible_failures": 0,
        "menu_steps": 0,
        "menu_lines": 0,
        "menu_hits": 0,
        "fallbacks": 0,
    }
    memory_state = MemoryState() if cfg.memory_mode == "text_memory" else None
    memory_log: list[dict] = []
    infra_error: str | None = None
    end_reason = "budget_truncated"
    success = False
    score: float | None = None
    terminated = False
    truncated = False

    def record_generation(purpose: str, step: int, result, messages=None) -> None:
        generation["requests"] += 1
        generation["prompt_tokens"] += result.prompt_tokens
        generation["completion_tokens"] += result.completion_tokens
        generation["latency_ms"] += result.latency_ms
        if thinking == "on" and result.finish_reason == "length" and not result.final_text.strip():
            protocol["reasoning_only_truncation"] += 1
        entry = {
            "step": step,
            "purpose": purpose,
            "final_text": result.final_text,
            "reasoning_chars": len(result.reasoning_text),
            "reasoning": result.reasoning_text if cfg.record_reasoning else None,
            "finish_reason": result.finish_reason,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "latency_ms": round(result.latency_ms, 3),
        }
        if cfg.record_prompts and messages is not None:
            entry["prompt"] = messages
        request_log.append(entry)

    try:
        observation = env.reset(spec)
    except Exception as exc:  # noqa: BLE001 - env failure is data
        return _episode_record(
            spec, condition, thinking, cfg, history, step_records, request_log,
            generation, protocol, memory_state, memory_log, "infra_error", False, None,
            False, False, started, _describe_error(exc), parse_errors,
        )

    current_obs = observation.observation_text
    initial_obs = observation.observation_text
    task_text = observation.task_text
    admissible = observation.admissible_commands
    parse_opts = _parse_options(cfg)
    empty_recent = (
        "(no commands executed yet; the scene above is the current observation)"
        if cfg.prompt_version == "v2"
        else None
    )

    try:
        for step in range(1, spec.step_limit + 1):
            if memory_state is not None and memory_writer is not None:
                batch = memory_state.scheduler.due(len(history))
                if batch is not None:
                    prompt_before = generation["requests"]
                    tokens_before = generation["completion_tokens"]
                    snapshot, error = memory_writer.write(task_text, memory_state.snapshot, history, batch)
                    written = error is None
                    if written:
                        memory_state.snapshot = snapshot
                        memory_state.written += 1
                    else:
                        memory_state.skipped.append({"range": list(batch), "error": error})
                        memory_state.failures += 1
                    memory_state.scheduler.advance(batch[1])
                    memory_log.append(
                        {
                            "steps": list(batch),
                            "ok": written,
                            "error": error,
                            "completion_tokens": generation["completion_tokens"] - tokens_before,
                            "requests": generation["requests"] - prompt_before,
                        }
                    )

            recent = render_recent(history, current_obs, cfg.window, empty_text=empty_recent)
            snapshot = memory_state.snapshot if memory_state is not None else None
            use_admissible = cfg.action_mode == "admissible_exact"
            menu_text: str | None = None
            menu_offered: set[str] = set()
            if cfg.action_mode == "admissible_menu":
                focus = "\n".join([task_text, recent])
                selection = menu_mod.select(
                    admissible, "\n".join([focus, initial_obs]), focus
                )
                menu_text = menu_mod.render_selected(selection)
                menu_offered = {line for items in selection.values() for line in items}
                protocol["menu_steps"] += 1
                protocol["menu_lines"] += len(menu_offered)
            messages = build_actor_messages(
                task_text,
                recent,
                memory=snapshot,
                admissible=admissible if use_admissible else None,
                prompt_version=cfg.prompt_version,
                scene=initial_obs,
                menu=menu_text,
            )
            attempts = 1 + (cfg.recovery_retries if cfg.recovery else 0)
            action: str | None = None
            last_error: ActionParseError | None = None
            last_text = ""
            for attempt in range(attempts):
                if attempt > 0:
                    messages = build_recovery_messages(
                        task_text,
                        recent,
                        memory=snapshot,
                        admissible=admissible if use_admissible else None,
                        prompt_version=cfg.prompt_version,
                        scene=initial_obs,
                        previous_text=last_text,
                        error_kind=last_error.kind if last_error else "",
                        menu=menu_text,
                    )
                try:
                    result = actor.generate(messages)
                except Exception as exc:  # noqa: BLE001 - transport failure
                    infra_error = _describe_error(exc)
                    end_reason = "infra_error"
                    break
                record_generation("actor" if attempt == 0 else "recovery", step, result, messages)
                try:
                    if use_admissible:
                        protocol["admissible_checks"] += 1
                    action = parse_action(
                        result.final_text,
                        admissible if use_admissible else None,
                        **parse_opts,
                    )
                except ActionParseError as exc:
                    parse_errors[exc.kind] += 1
                    request_log[-1]["parse_error"] = exc.kind
                    if use_admissible and exc.kind == "not_admissible":
                        protocol["admissible_failures"] += 1
                    if protocol["first_answer_ok"] is None and attempt == 0:
                        protocol["first_answer_ok"] = False
                    last_error = exc
                    last_text = result.final_text
                    continue
                if attempt == 0:
                    if protocol["first_answer_ok"] is None:
                        protocol["first_answer_ok"] = True
                else:
                    protocol["recovered"] = True
                break
            if infra_error:
                break

            if action is None:
                if not cfg.fallback_action:
                    end_reason = "format_failure"
                    break
                action = cfg.fallback_action
                protocol["fallbacks"] += 1
                request_log[-1]["fallback_action"] = action
            elif menu_offered and menu_mod.normalize(action) in menu_offered:
                protocol["menu_hits"] += 1

            try:
                outcome = env.step(action)
            except Exception as exc:  # noqa: BLE001 - env failure after a parsed action
                infra_error = _describe_error(exc)
                end_reason = "infra_error"
                break

            history.append(Transition(step=step, command=action, observation=outcome.observation_text))
            current_obs = outcome.observation_text
            admissible = outcome.admissible_commands
            score = outcome.score
            terminated = outcome.terminated
            truncated = outcome.truncated
            success = bool(outcome.success)
            step_records.append(
                {
                    "step": step,
                    "command": action,
                    "observation": outcome.observation_text,
                    "reward": outcome.reward,
                    "score": outcome.score,
                    "terminated": outcome.terminated,
                    "truncated": outcome.truncated,
                    "reason": outcome.reason,
                }
            )
            end_reason = outcome.reason
            if outcome.terminated or outcome.truncated:
                break
    except Exception as exc:  # noqa: BLE001 - unexpected failure is data
        infra_error = _describe_error(exc)
        end_reason = "infra_error"

    return _episode_record(
        spec, condition, thinking, cfg, history, step_records, request_log,
        generation, protocol, memory_state, memory_log, end_reason, success, score,
        terminated, truncated, started, infra_error, parse_errors,
        task_text=task_text, initial_observation=initial_obs,
    )


def _episode_record(
    spec: EpisodeSpec,
    condition: str,
    thinking: str,
    cfg: EpisodeConfig,
    history: list[Transition],
    step_records: list[dict],
    request_log: list[dict],
    generation: dict,
    protocol: dict,
    memory_state: MemoryState | None,
    memory_log: list[dict],
    end_reason: str,
    success: bool,
    score: float | None,
    terminated: bool,
    truncated: bool,
    started: float,
    infra_error: str | None,
    parse_errors: Counter[str],
    task_text: str | None = None,
    initial_observation: str | None = None,
) -> dict:
    requests = generation["requests"]
    record = {
        "episode_id": spec.episode_id,
        "condition": condition,
        "thinking": thinking,
        "env": spec.env,
        "task": spec.task,
        "variation": spec.variation,
        "split": spec.split,
        "task_text": task_text,
        "initial_observation": initial_observation,
        "step_limit": spec.step_limit,
        "success": bool(success),
        "score": score,
        "steps": len(history),
        "terminated": terminated,
        "truncated": truncated,
        "end_reason": end_reason,
        "infra_error": infra_error,
        "protocol": {
            **protocol,
            "parse_errors": dict(parse_errors),
        },
        "generation": {
            **generation,
            "latency_ms_mean": generation["latency_ms"] / requests if requests else 0.0,
        },
        "memory": {
            "mode": cfg.memory_mode,
            "writes": memory_state.written if memory_state else 0,
            "skipped": memory_state.skipped if memory_state else [],
            "snapshot": memory_state.snapshot if memory_state else None,
            "events": memory_log,
        },
        "wall_sec": time.monotonic() - started,
        "transitions": step_records,
        "config": asdict(cfg),
    }
    record["_request_log"] = request_log
    return record


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "w") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)


def run_suite(
    specs: list[EpisodeSpec],
    env_factory: Callable[[], TextEnv],
    actor_factory: Callable[[], Policy],
    cfg: EpisodeConfig,
    condition: str,
    thinking: str,
    out_dir: str | Path,
    concurrency: int = 8,
    memory_writer_factory: Callable[[], MemoryWriter] | None = None,
    progress_every: int = 10,
) -> list[dict]:
    out_root = Path(out_dir)
    ep_dir = out_root / "episodes" / _safe(condition)
    req_dir = out_root / "requests" / _safe(condition)
    ep_dir.mkdir(parents=True, exist_ok=True)
    req_dir.mkdir(parents=True, exist_ok=True)
    tasks: queue.Queue[EpisodeSpec] = queue.Queue()
    for spec in specs:
        tasks.put(spec)
    lock = threading.Lock()
    results: list[dict] = []
    done = 0
    started = time.monotonic()
    jsonl_path = out_root / "episodes.jsonl"

    def worker() -> None:
        nonlocal done
        env = None
        actor = None
        writer = None
        try:
            while True:
                try:
                    spec = tasks.get_nowait()
                except queue.Empty:
                    return
                try:
                    if env is None:
                        env = env_factory()
                    if actor is None:
                        actor = actor_factory()
                    if memory_writer_factory is not None and writer is None:
                        writer = memory_writer_factory()
                    record = run_episode(spec, env, actor, cfg, condition, thinking, writer)
                    if record.get("infra_error"):
                        try:
                            env.close()
                        except Exception:  # noqa: BLE001
                            pass
                        env = None
                except Exception as exc:  # noqa: BLE001 - keep the sweep alive
                    record = {
                        "episode_id": spec.episode_id,
                        "condition": condition,
                        "env": spec.env,
                        "task": spec.task,
                        "variation": spec.variation,
                        "split": spec.split,
                        "success": False,
                        "score": None,
                        "steps": 0,
                        "end_reason": "infra_error",
                        "infra_error": _describe_error(exc),
                        "_request_log": [],
                    }
                    env = None
                request_log = record.pop("_request_log", [])
                _write_json(ep_dir / f"{spec.episode_id}.json", record)
                with open(req_dir / f"{spec.episode_id}.jsonl", "w") as handle:
                    for entry in request_log:
                        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                with lock:
                    results.append(record)
                    done += 1
                    with open(jsonl_path, "a") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if progress_every and done % progress_every == 0:
                        elapsed = time.monotonic() - started
                        rate = done / elapsed if elapsed else 0.0
                        print(
                            f"[{condition}] {done}/{len(specs)} episodes "
                            f"({rate:.2f}/s, elapsed {elapsed/60:.1f} min)",
                            flush=True,
                        )
                tasks.task_done()
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, concurrency))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results
