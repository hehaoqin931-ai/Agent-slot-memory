"""Run the structured summary over a collected dataset and report memory shape.

Inputs are the archives produced by :mod:`langgraph_agent.episodic_summary.collect`
(or any real LangGraph ScienceWorld archive). The actor is never loaded: the only
model calls are the summary writer's structured patch requests.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from ..artifacts import write_json
from .__main__ import summarize
from .adapters import minigrid, scienceworld
from .prompts import PROMPT_VARIANTS
from .writer import Settings

COVERAGE = {
    "scienceworld": ["cupboard", "fridge", "freezer", "oven", "sink", "bowl", "apple",
                     "banana", "orange", "potato", "door", "chair", "painting", "box",
                     "jar", "lighter", "room", "agent", "air"],
    "minigrid": ["key", "door", "goal", "wall", "inventory", "front", "visible"],
}


def _trace_name(domain, episode_id):
    return f"{domain}__{episode_id}".replace("/", "_")


def _memory_counts(memory):
    return {name: len(values) for name, values in memory.items()}


def _coverage(domain, memory):
    words = COVERAGE.get(domain, [])
    if not words:
        return None
    text = []
    for entity in memory["entities"]:
        text.extend([entity.get("label", ""), entity.get("ref", ""), entity.get("kind", "")])
    for fact in memory["facts"]:
        text.extend([fact.get("subject", ""), fact.get("predicate", "")])
    blob = " ".join(str(item) for item in text).lower()
    return round(sum(word in blob for word in words) / len(words), 3)


def _slot_summary(result):
    states = result.get("slot_states") or {}
    rows = []
    for step in sorted(states, key=int):
        state = json.loads(states[step])
        rows.append({"step": int(step), "entities": len(state["entities"]),
                     "facts": len(state["facts"])})
    return rows


def _preview(domain, episode_id, result, metrics):
    memory = result["memory"]
    lines = [f"## {domain} · {episode_id}", ""]
    writes = result["writes"]
    lines.append(f"- writes: {sum(w['committed'] for w in writes)}/{len(writes)} committed, "
                 f"attempts {sum(w['attempts'] for w in writes)}, "
                 f"errors {sum(bool(w['error']) for w in writes)}")
    lines.append(f"- wall: {metrics['wall_s']:.1f}s, requests {metrics['requests']}, "
                 f"tokens {metrics['prompt_tokens']}+{metrics['completion_tokens']}")
    lines.append(f"- final memory: " + ", ".join(f"{k} {v}" for k, v in _memory_counts(memory).items())
                 + f"; coverage {metrics['coverage']}")
    slots = _slot_summary(result)
    if slots:
        lines.append("- slot states: " + ", ".join(
            f"step {row['step']} ({row['entities']}e/{row['facts']}f)" for row in slots))
    lines.append(f"- slot segments: {len(result['slot_segments'])}")
    if memory["entities"]:
        lines.append("")
        lines.append("| entity | kind | label |")
        lines.append("| --- | --- | --- |")
        for entity in sorted(memory["entities"], key=lambda x: x["ref"])[:40]:
            lines.append(f"| {entity['ref']} | {entity['kind']} | {entity['label']} |")
    if memory["facts"]:
        lines.append("")
        lines.append("| subject | predicate | value | status |")
        lines.append("| --- | --- | --- | --- |")
        status = {(f["subject"], f["predicate"]) for f in memory["facts"]}
        for fact in sorted(memory["facts"], key=lambda x: (x["subject"], x["predicate"]))[:60]:
            value = fact["value"]
            if isinstance(value, dict):
                value = value.get("ref", json.dumps(value, ensure_ascii=False))
            lines.append(f"| {fact['subject']} | {fact['predicate']} | {value} | known |")
        for fact in sorted(memory["uncertainties"], key=lambda x: (x["subject"], x["predicate"]))[:20]:
            if (fact["subject"], fact["predicate"]) in status:
                continue
            lines.append(f"| {fact['subject']} | {fact['predicate']} | — | "
                         f"uncertain ({fact['reason']}) |")
    lines.append("")
    return "\n".join(lines)


def discover(root: Path, domains):
    jobs = []
    if "scienceworld" in domains:
        for manifest in sorted((root / "scienceworld").glob("*/manifest.json")):
            jobs.append(("scienceworld", manifest.parent))
    if "minigrid" in domains:
        for path in sorted((root / "minigrid").glob("*.jsonl")):
            jobs.append(("minigrid", path))
    return jobs


def build_trace(domain, path, *, view, goal, with_commands):
    if domain == "scienceworld":
        return scienceworld(path, with_commands=with_commands)
    return minigrid(path, 0, goal=goal, view=view)


async def run(args):
    settings = Settings(args.interval, args.max_frames, slot_facts=args.slot_facts,
                        unknown_reserve=args.unknown_reserve, prompt_version=args.prompt_version)
    jobs = discover(args.root, set(args.domains.split(",")))
    if args.limit:
        jobs = jobs[:args.limit]
    if not jobs:
        raise SystemExit(f"no summary inputs under {args.root}")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, previews = [], []
    for index, (domain, path) in enumerate(jobs, 1):
        trace = build_trace(domain, path, view=args.view,
                            goal=args.goal, with_commands=args.with_commands)
        name = _trace_name(domain, trace.episode_id)
        started = time.monotonic()
        result = await summarize(
            trace, endpoint=args.endpoint, model=args.model, revision=args.revision,
            backend=args.backend, settings=settings, max_tokens=args.max_tokens,
            structured=args.structured)
        wall = time.monotonic() - started
        metrics = result["inference_metrics"]
        row = {
            "name": name, "domain": domain, "episode_id": trace.episode_id,
            "prompt_version": settings.prompt_version,
            "observations": len(trace.observations), "actions": len(trace.actions),
            "complete": trace.complete,
            "writes": len(result["writes"]),
            "committed": sum(w["committed"] for w in result["writes"]),
            "attempts": sum(w["attempts"] for w in result["writes"]),
            "write_errors": sum(bool(w["error"]) for w in result["writes"]),
            "memory": _memory_counts(result["memory"]),
            "slot_states": len(result["slot_states"]),
            "slot_segments": len(result["slot_segments"]),
            "coverage": _coverage(domain, result["memory"]),
            "structured_output": result["structured_output"],
            "wall_s": round(wall, 3),
            "requests": metrics["requests"],
            "prompt_tokens": metrics["prompt_tokens"],
            "completion_tokens": metrics["completion_tokens"],
            "errors": metrics["errors"],
        }
        rows.append(row)
        write_json(args.output / "runs" / f"{name}.json", result)
        previews.append(_preview(domain, trace.episode_id, result, row))
        print(json.dumps(row, ensure_ascii=False), flush=True)
    header = [f"# Summary memory preview — {args.model}", "",
              f"revision `{args.revision}`, {len(rows)} traces, view `{args.view}`, "
              f"interval {args.interval}, max_frames {args.max_frames}, "
              f"structured `{args.structured}`, prompt `{settings.prompt_version}`", ""]
    write_json(args.output / "index.json", {
        "model": args.model, "revision": args.revision, "backend": args.backend,
        "view": args.view, "interval": args.interval, "max_frames": args.max_frames,
        "slot_facts": args.slot_facts, "unknown_reserve": args.unknown_reserve,
        "max_tokens": args.max_tokens, "structured": args.structured,
        "prompt_version": settings.prompt_version,
        "traces": rows})
    (args.output / "preview.md").write_text("\n".join(header) + "\n".join(previews),
                                            encoding="utf-8")
    return 1 if any(row["committed"] < row["writes"] for row in rows) else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Summarize a collected trace dataset.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--backend", choices=("vllm", "sglang"), default="vllm")
    parser.add_argument("--structured", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--prompt-version", choices=PROMPT_VARIANTS, default="state_v1")
    parser.add_argument("--domains", default="scienceworld,minigrid")
    parser.add_argument("--view", choices=("rgb", "assisted"), default="assisted")
    parser.add_argument("--goal", default="Obtain the yellow key, unlock and open the yellow door, then reach the green goal.")
    parser.add_argument("--with-commands", action="store_true")
    parser.add_argument("--interval", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=4)
    parser.add_argument("--slot-facts", type=int, default=32)
    parser.add_argument("--unknown-reserve", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
