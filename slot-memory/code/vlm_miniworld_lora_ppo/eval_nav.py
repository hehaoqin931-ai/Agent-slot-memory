"""Offline evaluation of a navigation run (spec §7).

Reads ``steps.jsonl``, ``truth.jsonl``, ``summaries.jsonl`` and the episode
records from a run directory. Truth is only read here: prompt construction and
event scheduling never touch these files.

Reported metrics keep their definitions explicit: a door crossing is a change
of the nearest-room label, a blocked forward is a FORWARD whose translation is
below half the 0.15 m step, and post-start metrics drop everything up to the
first step outside the start room.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import load_config
from .maze import MazeGeometry, heading_error

PAIRED_METRICS = ("success", "first_crossing", "first_crossing_step", "left_start",
                  "doorway_attempts", "doorway_successes", "forward_progress",
                  "progress_m", "repeated_blocked", "longest_no_progress",
                  "translation", "turn_fraction", "longest_turn_only",
                  "forward_blocked", "unique_rooms", "unique_directed_links",
                  "repeated_links", "coverage", "steps")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_run(directory: str | Path) -> dict:
    directory = Path(directory)
    episodes = {}
    for path in sorted((directory / "episodes").glob("episode-*.json")):
        record = json.loads(path.read_text())
        episodes[int(record["index"])] = record
    return {
        "dir": directory,
        "result": json.loads((directory / "result.json").read_text()),
        "episodes": episodes,
        "steps": _read_jsonl(directory / "steps.jsonl"),
        "truth": _read_jsonl(directory / "truth.jsonl"),
        "summaries": _read_jsonl(directory / "summaries.jsonl"),
    }


def _episode_truth(run: dict) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for entry in run["truth"]:
        grouped[int(entry["episode"])].append(entry)
    for entries in grouped.values():
        entries.sort(key=lambda item: item["step"])
    return grouped


def _episode_steps(run: dict) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for entry in run["steps"]:
        grouped[int(entry["episode"])].append(entry)
    for entries in grouped.values():
        entries.sort(key=lambda item: item["step"])
    return grouped


def _episode_summaries(run: dict) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for entry in run["summaries"]:
        grouped[int(entry["episode"])].append(entry)
    return grouped


def episode_metrics(record: dict, truth: list[dict], steps: list[dict],
                    summaries: list[dict], geometry: MazeGeometry, cfg) -> dict:
    start_cell = tuple(record["start"])
    cells = [tuple(entry["truth"]["cell"]) if entry["truth"]["cell"] else start_cell
             for entry in truth]
    positions = [entry["truth"]["agent_xy"] for entry in truth]
    actions = [entry["action"] for entry in truth]
    per_action: list[float | None] = []
    for index, entry in enumerate(truth):
        if entry.get("moved") is not None:
            per_action.append(float(entry["moved"]))
        elif index == 0:
            per_action.append(None)
        else:
            per_action.append(float(np.linalg.norm(
                np.asarray(positions[index], np.float64)
                - np.asarray(positions[index - 1], np.float64))))
    known_moves = [value for value in per_action if value is not None]

    transitions = []
    previous = start_cell
    for cell in cells:
        if cell != previous:
            transitions.append((previous, cell))
        previous = cell
    directed = list(dict.fromkeys(transitions))
    repeats = len(transitions) - len(directed)
    first_crossing_step = None
    previous = start_cell
    for index, cell in enumerate(cells):
        if cell != previous:
            first_crossing_step = index + 1
            break
        previous = cell

    turn_only = 0
    longest = 0
    for action in actions:
        if action == "FORWARD":
            turn_only = 0
        else:
            turn_only += 1
            longest = max(longest, turn_only)
    step_length = 0.5 * cfg.forward_step
    blocked = sum(1 for action, distance in zip(actions, per_action)
                  if action == "FORWARD" and distance is not None
                  and distance < step_length)
    forward_progress = sum(1 for action, distance in zip(actions, per_action)
                           if action == "FORWARD" and distance is not None
                           and distance >= step_length)
    progress_m = sum(distance for action, distance in zip(actions, per_action)
                     if action == "FORWARD" and distance is not None)

    stall = longest_stall = no_progress_steps = 0
    for distance in per_action:
        if distance is None or distance < step_length:
            no_progress_steps += 1
            stall += 1
            longest_stall = max(longest_stall, stall)
        else:
            stall = 0

    repeated_blocked = 0
    blocked_cells: set = set()
    previous = start_cell
    for cell, action, distance in zip(cells, actions, per_action):
        if cell != previous:
            blocked_cells = set()
        if action == "FORWARD" and distance is not None and distance < step_length:
            if cell in blocked_cells:
                repeated_blocked += 1
            else:
                blocked_cells.add(cell)
        previous = cell

    doorway_attempts = doorway_successes = 0
    for index, (cell, action) in enumerate(zip(cells, actions)):
        if action != "FORWARD" or index == 0:
            continue
        before_cell = cells[index - 1]
        before = positions[index - 1]
        heading = math.radians(float(truth[index - 1]["truth"].get("heading_deg", 0.0)))
        aimed = any(
            abs(heading_error(heading, (before[0], before[1]),
                              tuple(geometry.cell_center(neighbor)))) <= math.radians(30.0)
            for neighbor in geometry.adjacency.get(before_cell, []))
        if not aimed:
            continue
        doorway_attempts += 1
        if cell != before_cell:
            doorway_successes += 1

    first_out = 0
    while first_out < len(cells) and cells[first_out] == start_cell:
        first_out += 1
    post_cells = cells[first_out:]
    post_previous = cells[first_out - 1] if first_out else start_cell
    post_transitions = []
    for cell in post_cells:
        if cell != post_previous:
            post_transitions.append((post_previous, cell))
        post_previous = cell
    post_distances = per_action[first_out:]

    calls = len(summaries)
    ok_updates = [item for item in summaries if item["ok"]]
    lags = [item["pending_transitions"] for item in ok_updates]
    actor_prompts = [entry["actor"]["prompt_tokens"] for entry in steps
                     if entry["actor"]["action"] is not None]
    return {
        "episode": record["index"],
        "condition": record["condition"],
        "success": bool(record["success"]),
        "steps": int(record["steps"]),
        "termination": record.get("termination"),
        "coverage": float(record.get("coverage", 0.0)),
        "first_crossing": first_crossing_step is not None,
        "first_crossing_step": first_crossing_step,
        "left_start": first_crossing_step is not None,
        "left_start_step": first_crossing_step,
        "doorway_attempts": doorway_attempts,
        "doorway_successes": doorway_successes,
        "forward_progress": int(forward_progress),
        "progress_m": round(float(progress_m), 4),
        "repeated_blocked": int(repeated_blocked),
        "no_progress_steps": int(no_progress_steps),
        "longest_no_progress": int(longest_stall),
        "translation": round(float(sum(known_moves)), 4),
        "turn_fraction": (sum(1 for action in actions if action != "FORWARD")
                          / len(actions) if actions else 0.0),
        "longest_turn_only": int(longest),
        "forward_blocked": int(blocked),
        "unique_rooms": len({start_cell, *cells}),
        "unique_directed_links": len(directed),
        "repeated_links": int(repeats),
        "post_start_steps": len(post_cells),
        "post_start_translation": round(float(sum(
            value for value in post_distances if value is not None)), 4),
        "post_start_forward_blocked": sum(
            1 for action, distance in zip(actions[first_out:], post_distances)
            if action == "FORWARD" and distance is not None
            and distance < step_length),
        "post_start_unique_rooms": len({post_previous, *post_cells}),
        "post_start_unique_links": len(set(post_transitions)),
        "memory_calls": calls,
        "memory_empty": int(sum(1 for item in summaries
                                if item["ok"] and not item["changed"])),
        "memory_skipped": int(sum(1 for item in summaries if not item["ok"])),
        "memory_validation_failures": int(sum(1 for item in summaries
                                              if item.get("reason") == "validation")),
        "memory_unparsable": int(sum(1 for item in summaries
                                     if item.get("reason") == "unparsable")),
        "memory_exceptions": int(sum(1 for item in summaries
                                     if item.get("reason") == "exception")),
        "memory_retried": int(sum(1 for item in summaries if item.get("retried"))),
        "memory_tokens_in": int(sum(int(item.get("prompt_tokens") or 0)
                                    for item in summaries)),
        "memory_tokens_out": int(sum(int(item.get("output_tokens") or 0)
                                     for item in summaries)),
        "memory_seconds": round(float(sum(float(item.get("seconds") or 0.0)
                                          for item in summaries)), 1),
        "write_lag_mean": float(np.mean(lags)) if lags else None,
        "write_lag_max": int(max(lags)) if lags else None,
        "cursor": int(record.get("cursor", 0)),
        "through_step": record.get("through_step"),
        "unwritten_at_end": int(record["steps"] - record.get("cursor", 0)),
        "actor_prompt_tokens_mean": (float(np.mean(actor_prompts))
                                     if actor_prompts else None),
        "actor_prompt_tokens_max": int(max(actor_prompts)) if actor_prompts else 0,
        "actor_repairs": int(sum(1 for entry in steps if entry["actor"]["repaired"])),
        "invalid_actor_outputs": int(sum(1 for entry in steps
                                         if entry["actor"]["invalid"])),
        "actor_thinking_tokens": int(record.get("actor_thinking_tokens", 0)),
        "actor_answer_tokens": int(record.get("actor_answer_tokens", 0)),
        "actor_hit_token_limit": int(record.get("actor_hit_token_limit", 0)),
        "subgoal_starts": int(record.get("subgoal_starts", 0)),
    }


def evaluate_run(directory: str | Path) -> dict:
    run = load_run(directory)
    cfg = load_config(Path(directory) / "config.json")
    geometry = MazeGeometry(cfg.env)
    truth = _episode_truth(run)
    steps = _episode_steps(run)
    summaries = _episode_summaries(run)
    metrics = [episode_metrics(record, truth.get(index, []), steps.get(index, []),
                               summaries.get(index, []), geometry, cfg.env)
               for index, record in sorted(run["episodes"].items())]
    return {
        "dir": str(directory),
        "condition": run["result"].get("condition"),
        "config_hash": run["result"].get("config_hash"),
        "layout_sha256": geometry.layout_sha256,
        "summary": run["result"].get("summary"),
        "episodes": metrics,
        "definitions": {
            "forward_blocked": "FORWARD with translation < 0.5 * forward_step (0.075 m)",
            "first_crossing_step": "1-based action count when the nearest-room label "
                                   "first changes (room labels from truth cells)",
            "left_start": "the same event as first_crossing (first truth cell change "
                          "away from the start cell); the step is the 1-based count",
            "doorway_attempts": "FORWARD actions (from the second step on) whose "
                                "pre-action heading lies within 30 degrees of an open "
                                "neighbour cell of the pre-action cell",
            "doorway_successes": "doorway attempts whose executed result changed the "
                                 "truth cell label; attempts without a change are "
                                 "aimed but not passed",
            "forward_progress": "FORWARD actions with measured displacement >= 0.5 * "
                                "forward_step; progress_m sums those displacements",
            "repeated_blocked": "blocked FORWARDs executed in a cell that already had a "
                                "blocked FORWARD since the last cell change",
            "longest_no_progress": "longest run of actions with displacement < 0.5 * "
                                   "forward_step (turns and blocked FORWARDs count); "
                                   "no_progress_steps is the episode total",
            "post_start": "all samples after the first step outside the start room",
        },
    }


def _condition_summary(metrics: list[dict]) -> dict:
    if not metrics:
        return {"episodes": 0}
    steps = np.array([m["steps"] for m in metrics], np.float64)
    success = np.array([m["success"] for m in metrics], np.float64)
    crossed = np.array([m["first_crossing"] for m in metrics], np.float64)
    cross_steps = [m["first_crossing_step"] for m in metrics
                   if m["first_crossing_step"] is not None]
    calls = sum(m["memory_calls"] for m in metrics)
    return {
        "episodes": len(metrics),
        "success_rate": float(success.mean()),
        "success_steps": [int(m["steps"]) for m in metrics if m["success"]],
        "first_crossing_rate": float(crossed.mean()),
        "first_crossing_steps": cross_steps,
        "mean_steps": float(steps.mean()),
        "mean_translation": float(np.mean([m["translation"] for m in metrics])),
        "mean_turn_fraction": float(np.mean([m["turn_fraction"] for m in metrics])),
        "mean_longest_turn_only": float(np.mean([m["longest_turn_only"]
                                                 for m in metrics])),
        "mean_forward_blocked": float(np.mean([m["forward_blocked"] for m in metrics])),
        "mean_unique_rooms": float(np.mean([m["unique_rooms"] for m in metrics])),
        "mean_unique_links": float(np.mean([m["unique_directed_links"]
                                            for m in metrics])),
        "mean_repeated_links": float(np.mean([m["repeated_links"] for m in metrics])),
        "mean_post_start_unique_rooms": float(np.mean([m["post_start_unique_rooms"]
                                                       for m in metrics])),
        "mean_post_start_unique_links": float(np.mean([m["post_start_unique_links"]
                                                       for m in metrics])),
        "mean_coverage": float(np.mean([m["coverage"] for m in metrics])),
        "left_start_rate": float(np.mean([m["left_start"] for m in metrics])),
        "mean_left_start_step": (float(np.mean(
            [m["left_start_step"] for m in metrics
             if m["left_start_step"] is not None]))
            if any(m["left_start_step"] is not None for m in metrics) else None),
        "mean_doorway_attempts": float(np.mean([m["doorway_attempts"]
                                                for m in metrics])),
        "mean_doorway_successes": float(np.mean([m["doorway_successes"]
                                                 for m in metrics])),
        "mean_forward_progress": float(np.mean([m["forward_progress"]
                                                for m in metrics])),
        "mean_progress_m": float(np.mean([m["progress_m"] for m in metrics])),
        "mean_repeated_blocked": float(np.mean([m["repeated_blocked"]
                                                for m in metrics])),
        "mean_no_progress_steps": float(np.mean([m["no_progress_steps"]
                                                 for m in metrics])),
        "mean_longest_no_progress": float(np.mean([m["longest_no_progress"]
                                                   for m in metrics])),
        "actor_thinking_tokens_per_episode": float(np.mean(
            [m["actor_thinking_tokens"] for m in metrics])),
        "actor_answer_tokens_per_episode": float(np.mean(
            [m["actor_answer_tokens"] for m in metrics])),
        "hit_token_limit_rate": (sum(1 for m in metrics if m["actor_hit_token_limit"]
                                     > 0) / len(metrics)),
        "mean_subgoal_starts": float(np.mean([m["subgoal_starts"] for m in metrics])),
        "memory_calls": calls,
        "memory_calls_per_episode": calls / len(metrics),
        "empty_update_rate": (sum(m["memory_empty"] for m in metrics) / calls
                              if calls else None),
        "validation_failure_rate": (sum(m["memory_validation_failures"]
                                        for m in metrics) / calls if calls else None),
        "skip_rate": (sum(m["memory_skipped"] for m in metrics) / calls
                      if calls else None),
        "memory_tokens_in_per_episode": (sum(m["memory_tokens_in"] for m in metrics)
                                         / len(metrics)),
        "memory_tokens_out_per_episode": (sum(m["memory_tokens_out"] for m in metrics)
                                          / len(metrics)),
        "memory_seconds_per_episode": (sum(m["memory_seconds"] for m in metrics)
                                       / len(metrics)),
        "mean_write_lag": float(np.mean([m["write_lag_mean"] for m in metrics
                                         if m["write_lag_mean"] is not None]))
        if any(m["write_lag_mean"] is not None for m in metrics) else None,
        "mean_unwritten_at_end": float(np.mean([m["unwritten_at_end"]
                                                for m in metrics])),
        "actor_prompt_tokens_mean": float(np.mean(
            [m["actor_prompt_tokens_mean"] for m in metrics
             if m["actor_prompt_tokens_mean"] is not None]))
        if any(m["actor_prompt_tokens_mean"] is not None for m in metrics) else None,
        "actor_repairs": int(sum(m["actor_repairs"] for m in metrics)),
        "invalid_actor_outputs": int(sum(m["invalid_actor_outputs"] for m in metrics)),
    }


def paired_report(short: dict, text: dict) -> dict:
    by_short = {m["episode"]: m for m in short["episodes"]}
    by_text = {m["episode"]: m for m in text["episodes"]}
    pairs = []
    for index in sorted(set(by_short) & set(by_text)):
        a, b = by_short[index], by_text[index]
        row = {"episode": index}
        for name in PAIRED_METRICS:
            value_a, value_b = a.get(name), b.get(name)
            if isinstance(value_a, bool):
                value_a = int(value_a)
            if isinstance(value_b, bool):
                value_b = int(value_b)
            row[f"short_{name}"] = value_a
            row[f"text_{name}"] = value_b
            row[f"delta_{name}"] = (None if value_a is None or value_b is None
                                    else value_b - value_a)
        pairs.append(row)
    summary = {"episodes": len(pairs)}
    for name in PAIRED_METRICS:
        deltas = [row[f"delta_{name}"] for row in pairs if row[f"delta_{name}"] is not None]
        summary[name] = {
            "mean_delta": float(np.mean(deltas)) if deltas else None,
            "improved": int(sum(delta > 0 for delta in deltas)),
            "worsened": int(sum(delta < 0 for delta in deltas)),
            "unchanged": int(sum(delta == 0 for delta in deltas)),
            "pairs": len(deltas),
        }
    return {"pairs": pairs, "summary": summary}


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(report: dict) -> str:
    lines = ["# Navigation baseline report", ""]
    if report.get("layout_sha256"):
        lines.append(f"layout sha256: `{report['layout_sha256']}`")
    lines.append("")

    def table(rows: list[tuple[str, str, str]]):
        lines.append("| metric | short window | text memory |")
        lines.append("|---|---|---|")
        for name, a, b in rows:
            lines.append(f"| {name} | {a} | {b} |")
        lines.append("")

    short = report.get("short")
    text = report.get("text")
    if short and text:
        table([
            ("episodes", _fmt(short["episodes"]), _fmt(text["episodes"])),
            ("success rate", _fmt(short["success_rate"]), _fmt(text["success_rate"])),
            ("first door crossing rate", _fmt(short["first_crossing_rate"]),
             _fmt(text["first_crossing_rate"])),
            ("mean steps", _fmt(short["mean_steps"], 1), _fmt(text["mean_steps"], 1)),
            ("mean translation (m)", _fmt(short["mean_translation"], 3),
             _fmt(text["mean_translation"], 3)),
            ("turn fraction", _fmt(short["mean_turn_fraction"]),
             _fmt(text["mean_turn_fraction"])),
            ("longest turn-only run", _fmt(short["mean_longest_turn_only"], 1),
             _fmt(text["mean_longest_turn_only"], 1)),
            ("repeated forward blocked", _fmt(short["mean_forward_blocked"], 2),
             _fmt(text["mean_forward_blocked"], 2)),
            ("left start rate", _fmt(short["left_start_rate"]),
             _fmt(text["left_start_rate"])),
            ("doorway attempts", _fmt(short["mean_doorway_attempts"], 2),
             _fmt(text["mean_doorway_attempts"], 2)),
            ("doorway successes", _fmt(short["mean_doorway_successes"], 2),
             _fmt(text["mean_doorway_successes"], 2)),
            ("forward with progress", _fmt(short["mean_forward_progress"], 2),
             _fmt(text["mean_forward_progress"], 2)),
            ("forward progress (m)", _fmt(short["mean_progress_m"], 3),
             _fmt(text["mean_progress_m"], 3)),
            ("repeated blocked at cell", _fmt(short["mean_repeated_blocked"], 2),
             _fmt(text["mean_repeated_blocked"], 2)),
            ("longest no-progress run", _fmt(short["mean_longest_no_progress"], 1),
             _fmt(text["mean_longest_no_progress"], 1)),
            ("no-progress steps", _fmt(short["mean_no_progress_steps"], 1),
             _fmt(text["mean_no_progress_steps"], 1)),
            ("thinking tokens / episode", _fmt(short["actor_thinking_tokens_per_episode"], 1),
             _fmt(text["actor_thinking_tokens_per_episode"], 1)),
            ("hit token limit rate", _fmt(short["hit_token_limit_rate"]),
             _fmt(text["hit_token_limit_rate"])),
            ("unique rooms", _fmt(short["mean_unique_rooms"], 2),
             _fmt(text["mean_unique_rooms"], 2)),
            ("unique directed links", _fmt(short["mean_unique_links"], 2),
             _fmt(text["mean_unique_links"], 2)),
            ("repeated links", _fmt(short["mean_repeated_links"], 2),
             _fmt(text["mean_repeated_links"], 2)),
            ("memory calls / episode", _fmt(short["memory_calls_per_episode"], 2),
             _fmt(text["memory_calls_per_episode"], 2)),
            ("empty update rate", _fmt(short["empty_update_rate"]),
             _fmt(text["empty_update_rate"])),
            ("validation failure rate", _fmt(short["validation_failure_rate"]),
             _fmt(text["validation_failure_rate"])),
            ("skip rate", _fmt(short["skip_rate"]), _fmt(text["skip_rate"])),
            ("mean write lag", _fmt(short["mean_write_lag"], 2),
             _fmt(text["mean_write_lag"], 2)),
            ("mean unwritten at end", _fmt(short["mean_unwritten_at_end"], 2),
             _fmt(text["mean_unwritten_at_end"], 2)),
        ])
        paired = report["paired"]["summary"]
        lines.append("## Paired deltas (text − short, same episode pairs)")
        lines.append("")
        lines.append("| metric | mean delta | improved | worsened | unchanged |")
        lines.append("|---|---|---|---|---|")
        for name in PAIRED_METRICS:
            entry = paired.get(name, {})
            lines.append(f"| {name} | {_fmt(entry.get('mean_delta'))} | "
                         f"{entry.get('improved', 0)} | {entry.get('worsened', 0)} | "
                         f"{entry.get('unchanged', 0)} |")
        lines.append("")
    elif report.get("episodes"):
        lines.append(f"condition: `{report.get('condition')}`")
        lines.append("")
        lines.append("| episode | success | steps | crossing | translation | rooms | "
                     "links | blocked | memory calls |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for row in report["episodes"]:
            lines.append(
                f"| {row['episode']} | {int(row['success'])} | {row['steps']} | "
                f"{_fmt(row['first_crossing_step'])} | {_fmt(row['translation'], 2)} | "
                f"{row['unique_rooms']} | {row['unique_directed_links']} | "
                f"{row['forward_blocked']} | {row['memory_calls']} |")
        lines.append("")
    definitions = report.get("definitions") or {}
    if definitions:
        lines.append("## Definitions")
        for key, value in definitions.items():
            lines.append(f"- `{key}`: {value}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="offline metrics for nav baseline runs")
    parser.add_argument("--run", default=None, help="single run directory")
    parser.add_argument("--short", default=None, help="short_window run directory")
    parser.add_argument("--text", default=None, help="text_k4 run directory")
    parser.add_argument("--out", default=None, help="report directory")
    args = parser.parse_args(argv)

    report: dict = {}
    if args.run:
        single = evaluate_run(args.run)
        report = {"condition": single["condition"], "summary": single,
                  "layout_sha256": single["layout_sha256"],
                  "definitions": single["definitions"]}
        report["episodes"] = single["episodes"]
    elif args.short and args.text:
        short = evaluate_run(args.short)
        text = evaluate_run(args.text)
        report = {
            "layout_sha256": short["layout_sha256"],
            "config_hash_short": short["config_hash"],
            "config_hash_text": text["config_hash"],
            "short": _condition_summary(short["episodes"]),
            "text": _condition_summary(text["episodes"]),
            "paired": paired_report(short, text),
            "short_episodes": short["episodes"],
            "text_episodes": text["episodes"],
            "definitions": short["definitions"],
        }
    else:
        parser.error("pass --run, or both --short and --text")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=2))
        (out / "report.md").write_text(render_markdown(report))
        print(f"[eval] wrote {out / 'report.json'} and {out / 'report.md'}")
    else:
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
