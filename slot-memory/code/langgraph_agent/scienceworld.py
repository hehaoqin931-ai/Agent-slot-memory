"""Run the frozen ScienceWorld text agent on the LangGraph runtime.

The graph is `langgraph_agent.runtime.AgentRuntime`; prompts, menu selection,
parsing guards and end-reason names come from the current `text_agent` package.
This module only builds episodes from a text_agent manifest and writes the
baseline-compatible `episodes.jsonl` + `summary.json/md`.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from .config import Episode, RuntimeConfig
from .runtime import AgentRuntime


def add_text_agent_path(path: str | None) -> None:
    if path:
        resolved = str(Path(path).resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


def condition_name(cfg: RuntimeConfig, thinking: str) -> str:
    if not cfg.memory_enabled:
        memory = "short_window"
    elif cfg.memory_representation == "slot":
        memory = "slot_memory" if cfg.slot_scope == "episode" else "slot_continual"
    else:
        memory = "text_memory"
    base = f"{thinking}__{cfg.action_mode}__{memory}"
    return base if cfg.prompt_version == "v1" else f"{base}__{cfg.prompt_version}"


def episode_specs(manifest: dict, options: dict, limit: int = 0) -> list[Episode]:
    specs: list[Episode] = []
    for item in manifest["episodes"][: limit or None]:
        per_episode = dict(options)
        per_episode["split"] = item.get("split", "dev")
        per_episode["simplifications"] = item.get("simplifications", "")
        specs.append(Episode(
            episode_id=item["episode_id"],
            environment="scienceworld",
            task=item["task"],
            memory_stream=item.get("memory_stream", item["task"]),
            variation=int(item["variation"]),
            seed=0,
            max_steps=int(item.get("step_limit") or manifest.get("step_limit_default", 100)),
            options=per_episode,
        ))
    return specs


def _read_json(path: Path):
    return json.loads(path.read_text())


def _transitions(folder: Path) -> list[dict]:
    steps_dir = folder / "transitions"
    if not steps_dir.is_dir():
        return []
    records = []
    for path in sorted(steps_dir.glob("*.json")):
        item = _read_json(path)
        audit = item.get("audit") or {}
        records.append({
            "step": item["index"] + 1,
            "command": item["action"],
            "observation": item["after"]["text"],
            "reward": (item.get("reward_components") or {}).get("native"),
            "score": audit.get("score"),
            "terminated": item.get("terminated"),
            "truncated": item.get("truncated"),
            "reason": audit.get("reason"),
        })
    return records


def episode_record(result: dict, spec: Episode, cfg: RuntimeConfig,
                   condition: str, thinking: str, run_root: Path) -> dict:
    folder = run_root / "episodes" / spec.episode_id
    try:
        public = _read_json(folder / "observations" / "000000.json")["public"]
    except FileNotFoundError:  # reset itself failed; keep the infra record inspectable
        public = {"task": spec.task, "text": None}
    return {
        "episode_id": spec.episode_id,
        "condition": condition,
        "thinking": thinking,
        "env": "scienceworld",
        "task": spec.task,
        "variation": spec.variation,
        "split": spec.options.get("split", "dev"),
        "task_text": public.get("task"),
        "initial_observation": public.get("text"),
        "step_limit": spec.max_steps,
        "success": bool(result.get("success")),
        "score": result.get("score"),
        "steps": int(result.get("step") or 0),
        "terminated": bool(result.get("terminated")),
        "truncated": bool(result.get("truncated")),
        "end_reason": result.get("end_reason"),
        "infra_error": result.get("error"),
        "protocol": result.get("protocol") or {
            "recovered": False, "parse_errors": {}, "reasoning_only_truncation": 0},
        "generation": result.get("generation") or {
            "requests": 0, "prompt_tokens": 0, "completion_tokens": 0},
        "memory": {"mode": ("short_window" if not cfg.memory_enabled else
                            "slot" if cfg.memory_representation == "slot" else "text_memory"),
                   "slot_binding": result.get("slot_binding"),
                   "writes": 0, "skipped": [], "snapshot": None, "events": []},
        "wall_sec": result.get("wall_sec") or 0.0,
        "transitions": _transitions(folder),
        "config": cfg.to_dict(),
    }


async def run_condition(specs: list[Episode], cfg: RuntimeConfig, thinking: str,
                        out_dir: Path, transport_factory=None) -> tuple[dict, list[dict]]:
    if cfg.prompt_version == "v3" and thinking != "off":
        raise ValueError("prompt_version=v3 is the no-analysis actor; run thinking off only")
    arm = replace(cfg, actor=replace(cfg.actor, thinking=thinking == "on"))
    condition = condition_name(arm, thinking)
    run_root = out_dir / "conditions" / condition
    transport = transport_factory(arm) if transport_factory else None
    runtime = AgentRuntime(arm, run_root, transport)
    try:
        summary = await runtime.run(specs)
    finally:
        await runtime.close()
    records = [episode_record(result, spec, arm, condition, thinking, run_root)
               for spec, result in zip(specs, summary["results"])]
    return summary, records


async def run_suite(specs: list[Episode], cfg: RuntimeConfig, out_dir: str | Path,
                    conditions: list[str], transport_factory=None,
                    manifest: dict | None = None) -> dict:
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes").mkdir(exist_ok=True)
    episodes_path = out / "episodes.jsonl"
    episodes_path.write_text("")
    all_records: list[dict] = []
    arms: dict[str, dict] = {}
    started = time.monotonic()
    for thinking in conditions:
        summary, records = await run_condition(specs, cfg, thinking, out, transport_factory)
        condition = records[0]["condition"] if records else condition_name(cfg, thinking)
        condition_dir = out / "episodes" / condition
        condition_dir.mkdir(parents=True, exist_ok=True)
        with episodes_path.open("a") as handle:
            for record in records:
                (condition_dir / f"{record['episode_id']}.json").write_text(
                    json.dumps(record, ensure_ascii=False, indent=1))
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        all_records.extend(records)
        arms[condition] = {
            "episodes": summary["episodes"],
            "successes": summary["successes"],
            "transitions": summary["transitions"],
            "wall_sec": summary["actual_wall_seconds"],
            "infra_errors": summary["infra_errors"],
            "environment_workers": summary["environment_workers"],
        }
        if "slot_binding" in summary:
            arms[condition]["slot_binding"] = summary["slot_binding"]
        print(f"[{condition}] episodes={summary['episodes']} successes={summary['successes']} "
              f"transitions={summary['transitions']}", flush=True)

    from text_agent.eval.metrics import write_summary
    summary = write_summary(all_records, out)
    infra_errors = sum(arm["infra_errors"] for arm in arms.values())
    job = {
        "status": "infra_error" if infra_errors else "completed",
        "infra_errors": infra_errors,
        "env": "scienceworld",
        "episodes": len(specs),
        "conditions": conditions,
        "arms": arms,
        "manifest_sha": (manifest or {}).get("episode_sha256"),
        "config": cfg.to_dict(),
        "wall_sec": time.monotonic() - started,
        "summary": summary["conditions"],
    }
    (out / "job_summary.json").write_text(json.dumps(job, ensure_ascii=False, indent=1))
    return job
