"""Aggregate episode records into report-ready metrics."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


LEGACY_END_REASONS = {
    "invalid_action": "penalized_action",
    "invalid_actor_output": "format_failure",
}


def _end_reason(record: dict) -> str:
    reason = record.get("end_reason", "unknown")
    return LEGACY_END_REASONS.get(reason, reason)


def aggregate(records: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record.get("condition", "unknown")].append(record)

    summary: dict = {"episodes": len(records), "conditions": {}, "by_task": {}}
    for condition, items in sorted(groups.items()):
        n = len(items)
        scores = [float(r["score"]) for r in items if r.get("score") is not None]
        steps = [float(r["steps"]) for r in items]
        successes = sum(1 for r in items if r.get("success"))
        reasons = Counter(_end_reason(r) for r in items)
        protocol = Counter()
        parse_errors = Counter()
        for r in items:
            proto = r.get("protocol") or {}
            for key in ("recovered", "reasoning_only_truncation", "admissible_failures"):
                protocol[key] += int(proto.get(key) or 0)
            for kind, count in (proto.get("parse_errors") or {}).items():
                parse_errors[kind] += int(count)
        generation = [r.get("generation") or {} for r in items]
        completion_tokens = sum(int(g.get("completion_tokens") or 0) for g in generation)
        prompt_tokens = sum(int(g.get("prompt_tokens") or 0) for g in generation)
        requests = sum(int(g.get("requests") or 0) for g in generation)
        wall = sum(float(r.get("wall_sec") or 0) for r in items)
        summary["conditions"][condition] = {
            "episodes": n,
            "successes": successes,
            "success_rate": _rate(successes, n),
            "mean_score": _mean(scores),
            "positive_score_rate": _rate(sum(1 for s in scores if s > 0), len(scores)),
            "mean_steps": _mean(steps),
            "end_reasons": dict(reasons),
            "format_failure": reasons.get("format_failure", 0),
            "penalized_action": reasons.get("penalized_action", 0),
            "budget_truncated": reasons.get("budget_truncated", 0),
            "infra_errors": sum(1 for r in items if r.get("infra_error")),
            "recovered": protocol["recovered"],
            "reasoning_only_truncation": protocol["reasoning_only_truncation"],
            "admissible_failures": protocol["admissible_failures"],
            "parse_errors": dict(parse_errors),
            "requests": requests,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "mean_completion_tokens": _mean(
                [float(g.get("completion_tokens") or 0) for g in generation]
            ),
            "wall_sec": wall,
            "episodes_per_hour": (n / wall * 3600.0) if wall else None,
        }

    task_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        task_groups[(record.get("condition", "unknown"), record.get("task", "unknown"))].append(record)
    for (condition, task), items in sorted(task_groups.items()):
        summary["by_task"].setdefault(condition, {})[task] = {
            "episodes": len(items),
            "success_rate": _rate(sum(1 for r in items if r.get("success")), len(items)),
            "mean_score": _mean([float(r["score"]) for r in items if r.get("score") is not None]),
        }
    return summary


def format_markdown(summary: dict) -> str:
    lines = ["| condition | n | success | mean score | positive | mean steps | format fail | penalized | trunc | infra |", "|---|---|---|---|---|---|---|---|---|---|"]
    for condition, stats in summary["conditions"].items():
        def pct(value):
            return "-" if value is None else f"{100*value:.1f}%"

        lines.append(
            "| {c} | {n} | {s} | {m} | {p} | {st} | {io} | {ia} | {tr} | {inf} |".format(
                c=condition,
                n=stats["episodes"],
                s=pct(stats["success_rate"]),
                m="-" if stats["mean_score"] is None else f"{stats['mean_score']:.1f}",
                p=pct(stats["positive_score_rate"]),
                st="-" if stats["mean_steps"] is None else f"{stats['mean_steps']:.1f}",
                io=stats["format_failure"],
                ia=stats["penalized_action"],
                tr=stats["budget_truncated"],
                inf=stats["infra_errors"],
            )
        )
    return "\n".join(lines)


def write_summary(records: list[dict], out_dir: str | Path) -> dict:
    summary = aggregate(records)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    (out / "summary.md").write_text(format_markdown(summary) + "\n")
    return summary
