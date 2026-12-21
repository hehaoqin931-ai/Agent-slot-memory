"""Paired analysis for the frozen-VLM memory study (structured vs none).

Reads the two arm directories written by ``run_long_episode`` and reports the
paired comparison: per-episode outcomes, token cost, parse failures,
compression behaviour and checkpoint-free sanity signals (action mix, stuck
runs, memory updates). Usage::

    python -m vlm_miniworld_lora_ppo.analyze_memory_study \
        --root "$PRIMUS_SAVE_CHECKPOINT_DIR/miniworld-long-episode-9b-r1"

Writes ``report.json`` and ``report.md`` next to the arm directories (or to
``--out``). Nothing here touches the model or the maze.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ARMS = ("structured", "none")
ACTION_NAMES = {0: "left", 1: "right", 2: "forward"}
ACTION_SET = ("left", "right", "forward")


def _action_name(value) -> str:
    if isinstance(value, bool) or value is None:
        return "unparsed"
    if isinstance(value, int):
        return ACTION_NAMES.get(value, "unparsed")
    if isinstance(value, str) and value in ACTION_SET:
        return value
    return "unparsed"


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    text = path.read_text()
    if text and not text.endswith("\n"):
        # a snapshot taken while the job is still appending: drop the partial tail
        text = text[: text.rfind("\n") + 1]
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _cell_key(cell) -> tuple | None:
    if not cell:
        return None
    return tuple(int(round(float(v))) if math.isfinite(float(v)) else 0 for v in cell)


def _steps_by_episode(steps: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for row in steps:
        grouped.setdefault(int(row["episode"]), []).append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: r["step"])
    return grouped


def _zero_move_run(rows: list[dict]) -> tuple[int, float]:
    """Longest run of steps with no displacement and its share of the episode."""
    longest = run = 0
    prev = None
    for row in rows:
        xy = row.get("audit", {}).get("agent_xy")
        if prev is not None:
            moved = math.dist(xy, prev) if xy else 0.0
            run = 0 if moved > 1e-6 else run + 1
            longest = max(longest, run)
        prev = xy
    share = longest / len(rows) if rows else 0.0
    return longest, share


def _first_visible_step(rows: list[dict]) -> int | None:
    for row in rows:
        if row.get("feedback", {}).get("target_visible"):
            return int(row["step"])
    return None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


def _distribution(values: list[float]) -> dict:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0, "min": None, "p50": None, "mean": None, "max": None}
    return {"n": len(vals), "min": min(vals), "p50": _percentile(vals, 0.5),
            "mean": mean(vals), "max": max(vals)}


def _signed_turn(prev, cur) -> float | None:
    if prev is None or cur is None:
        return None
    delta = (float(cur) - float(prev)) % 360.0
    return delta - 360.0 if delta > 180.0 else delta


_NOMINAL_TURN = {"left": 15.0, "right": -15.0}


def _turn_structure(rows: list[dict], actions: list[str], headings: list) -> dict:
    """Signed turn-angle histogram and turn sequencing; audit fields only."""
    pairs = [(name, _signed_turn(a, b)) for name, a, b in
             zip(actions[1:], headings, headings[1:])]
    turns = [t for _, t in pairs if t is not None]
    histogram: Counter = Counter()
    for turn in turns:
        histogram[str(int(round(turn)))] += 1

    turn_names = [name for name, _ in pairs if name in _NOMINAL_TURN]
    matched = sum(1 for name, turn in pairs
                  if name in _NOMINAL_TURN and turn is not None
                  and abs(turn - _NOMINAL_TURN[name]) < 1e-6)

    sign_runs: list[int] = []
    run, previous = 0, None
    for name in turn_names:
        if name == previous:
            run += 1
        else:
            if run:
                sign_runs.append(run)
            run, previous = 1, name
    if run:
        sign_runs.append(run)
    switches = sum(1 for a, b in zip(turn_names, turn_names[1:]) if a != b)

    best_no_forward = run_no_forward = 0
    for name in actions:
        run_no_forward = run_no_forward + 1 if name != "forward" else 0
        best_no_forward = max(best_no_forward, run_no_forward)

    post = {"left": 0, "right": 0, "forward": 0}
    for before, after in zip(rows, rows[1:]):
        if before.get("feedback", {}).get("blocked"):
            name = _action_name(after["actor"]["action"])
            if name in post:
                post[name] += 1
    post_total = sum(post.values())

    rotations: list[float] = []
    gaps: list[float] = []
    still_blocked = 0
    for i, row in enumerate(rows):
        if not row.get("feedback", {}).get("blocked"):
            continue
        heading = row.get("audit", {}).get("heading_deg")
        retry = next((r for r in rows[i + 1:]
                      if _action_name(r["actor"]["action"]) == "forward"), None)
        if retry is None:
            continue
        turn = _signed_turn(heading, retry.get("audit", {}).get("heading_deg"))
        if turn is None:
            continue
        rotations.append(abs(turn))
        gaps.append(float(int(retry["step"]) - int(row["step"])))
        still_blocked += bool(retry.get("feedback", {}).get("blocked"))

    return {
        "action_counts": {name: actions.count(name)
                          for name in ("left", "right", "forward")},
        "turn_histogram": dict(sorted(histogram.items(), key=lambda kv: int(kv[0]))),
        "turn_action_match_rate": matched / len(turn_names) if turn_names else None,
        "turn_sign_run_max": max(sign_runs) if sign_runs else 0,
        "turn_sign_run_mean": mean(sign_runs) if sign_runs else None,
        "turn_sign_switch_rate": (switches / (len(turn_names) - 1)
                                  if len(turn_names) > 1 else None),
        "no_forward_run_max": best_no_forward,
        "post_block_next_counts": post,
        "post_block_next": {k: (v / post_total if post_total else None)
                            for k, v in post.items()},
        "retry_after_block": {
            "n": len(rotations),
            "still_blocked": still_blocked,
            "rotation_p50": _percentile(rotations, 0.5),
            "rotation_max": max(rotations) if rotations else None,
            "steps_p50": _percentile(gaps, 0.5),
            "rotations": [round(v, 3) for v in rotations],
        },
    }


def _behaviour(rows: list[dict]) -> dict:
    """Geometry-derived motion metrics; audit fields only, never model-visible."""
    xy = [r.get("audit", {}).get("agent_xy") for r in rows]
    headings = [r.get("audit", {}).get("heading_deg") for r in rows]
    cells = [_cell_key(r.get("audit", {}).get("cell")) for r in rows]
    actions = [_action_name(r["actor"]["action"]) for r in rows]

    steps_d = [math.dist(a, b) if a and b else 0.0 for a, b in zip(xy, xy[1:])]
    moves = sum(1 for d in steps_d if d > 1e-6)
    path_length = sum(steps_d)
    start = xy[0] if xy and xy[0] else None
    net = math.dist(start, xy[-1]) if start and xy[-1] else 0.0
    radius = [math.dist(start, p) for p in xy if start and p]

    turns = [t for t in (_signed_turn(a, b) for a, b in zip(headings, headings[1:]))
             if t is not None]
    turn_abs = sum(abs(t) for t in turns)
    turn_net = sum(turns) % 360.0
    if turn_net > 180.0:
        turn_net -= 360.0
    heading_bins = {int(round((float(h) % 360.0) / 15.0)) % 24
                    for h in headings if h is not None}

    longest_run = longest_run_action = best_forward = 0
    run = 1
    for i in range(1, len(actions)):
        if actions[i] == actions[i - 1]:
            run += 1
        else:
            if run > longest_run:
                longest_run, longest_run_action = run, actions[i - 1]
            run = 1
    if actions and run > longest_run:
        longest_run, longest_run_action = run, actions[-1]
    forward_run = 0
    for name in actions:
        forward_run = forward_run + 1 if name == "forward" else 0
        best_forward = max(best_forward, forward_run)

    forward_attempts = sum(1 for name in actions if name == "forward")
    forward_blocked = sum(1 for r, name in zip(rows, actions)
                          if name == "forward" and r.get("feedback", {}).get("blocked"))

    distinct: list[tuple] = []
    for cell in cells:
        if cell is None:
            continue
        if not distinct or distinct[-1] != cell:
            distinct.append(cell)
    edges = {frozenset((a, b)) for a, b in zip(distinct, distinct[1:])}
    backtracks = sum(1 for a, b, c in zip(distinct, distinct[1:], distinct[2:])
                     if a == c and a != b)

    dwell = run_cell = 1 if cells and cells[0] is not None else 0
    for prev, cur in zip(cells, cells[1:]):
        if cur is not None and cur == prev:
            run_cell += 1
            dwell = max(dwell, run_cell)
        else:
            run_cell = 1 if cur is not None else 0

    total = len(rows)
    quart = max(total // 4, 1)
    seen: set[tuple] = set()
    first_seen: list[int | None] = [None] * total
    for i, cell in enumerate(cells):
        if cell is not None and cell not in seen:
            seen.add(cell)
            first_seen[i] = i
    new_by_q = [sum(1 for i in range(q * quart, min((q + 1) * quart, total))
                    if first_seen[i] is not None) for q in range(4)]
    if total > 4 * quart:
        new_by_q[3] += sum(1 for i in range(4 * quart, total)
                           if first_seen[i] is not None)
    first_move = next((int(r["step"]) for r, d in zip(rows[1:], steps_d)
                       if d > 1e-6), None)
    start_cell = next((c for c in cells if c is not None), None)
    second_cell = next((int(r["step"]) for r, c in zip(rows, cells)
                        if c is not None and c != start_cell), None)
    coverages = [r.get("audit", {}).get("coverage") for r in rows]
    coverages = [c for c in coverages if c is not None]
    cov_q = [coverages[min((q + 1) * quart, len(coverages)) - 1]
             for q in range(4)] if coverages else []

    out = {
        "coverage_by_quartile": cov_q,
        "path_length": path_length,
        "net_displacement": net,
        "net_over_path": (net / path_length) if path_length > 1e-9 else None,
        "max_radius": max(radius) if radius else None,
        "final_radius": radius[-1] if radius else None,
        "move_steps": moves,
        "move_rate": moves / total if total else None,
        "still_step_share": (total - moves) / total if total else None,
        "turn_abs_deg": turn_abs,
        "turn_net_deg": turn_net,
        "full_spins": turn_abs / 360.0,
        "heading_bins": len(heading_bins),
        "longest_same_action": longest_run,
        "longest_same_action_name": longest_run_action,
        "longest_forward_run": best_forward,
        "forward_attempts": forward_attempts,
        "forward_blocked": forward_blocked,
        "forward_blocked_rate": (forward_blocked / forward_attempts
                                 if forward_attempts else None),
        "cell_changes": len(distinct) - 1 if distinct else 0,
        "unique_edges": len(edges),
        "immediate_backtracks": backtracks,
        "max_dwell": dwell,
        "new_cells_by_quartile": new_by_q,
        "steps_to_first_move": first_move,
        "steps_to_second_cell": second_cell,
    }
    out.update(_turn_structure(rows, actions, headings))
    return out


def _goal_geometry(rows: list[dict], record: dict) -> dict:
    """Audit-only distance diagnostics; the goal cell never reaches the model."""
    goal = _cell_key(record.get("goal"))
    cells = [_cell_key(r.get("audit", {}).get("cell")) for r in rows]
    cells = [c for c in cells if c is not None]
    if not goal or not cells:
        return {"distances": [], "start": None, "final": None, "min": None,
                "min_step": None, "closer_share": None, "by_quartile": []}
    dists = [math.dist(c, goal) for c in cells]
    best = min(dists)
    best_i = dists.index(best)
    closer = [a - b for a, b in zip(dists, dists[1:]) if b < a - 1e-9]
    total = len(dists)
    quart = max(total // 4, 1)
    by_q = [dists[min((q + 1) * quart, total) - 1] for q in range(4)]
    return {
        "start": dists[0],
        "final": dists[-1],
        "min": best,
        "min_step": int(rows[best_i]["step"]) if best_i < len(rows) else None,
        "closer_share": len(closer) / (total - 1) if total > 1 else None,
        "improvement": dists[0] - best,
        "by_quartile": by_q,
    }


def _memory_trajectory(compressions: list[dict]) -> dict:
    per_episode: dict[int, list[dict]] = {}
    for item in compressions:
        memory = item.get("memory") or {}
        belief = memory.get("current_belief") or {}
        sources = [s for s in (belief.get("source_steps") or []) if isinstance(s, int)]
        step = item.get("step")

        def count(key: str) -> int:
            return len(memory.get(key) or [])

        record = {
            "step": step,
            "ok": bool(item.get("ok")),
            "memory_tokens": item.get("memory_tokens"),
            "prompt_tokens": item.get("prompt_tokens"),
            "output_tokens": item.get("output_tokens"),
            "goal_state": (memory.get("goal_status") or {}).get("state"),
            "confidence": belief.get("confidence"),
            "landmarks": count("landmarks"),
            "edges": count("topological_edges"),
            "visited": count("visited_or_tested"),
            "frontiers": count("frontiers"),
            "failed": count("failed_actions_and_corrections"),
            "uncertainties": count("uncertainties"),
            "supersedes": count("supersedes_steps"),
            "lag": (step - max(sources)) if sources and step is not None else None,
            "digest": (hashlib.sha1(json.dumps(memory, sort_keys=True,
                                              ensure_ascii=False).encode()).hexdigest()[:12]
                       if memory else None),
        }
        per_episode.setdefault(int(item["episode"]), []).append(record)

    episode_summary = {}
    for episode, records in per_episode.items():
        records.sort(key=lambda r: (r["step"] if r["step"] is not None else 0))
        timeline = []
        for rec in records:
            if not timeline or timeline[-1][1] != rec["goal_state"]:
                timeline.append([rec["step"], rec["goal_state"]])
        ok = [r for r in records if r["ok"]]
        episode_summary[episode] = {
            "calls": len(records),
            "ok": len(ok),
            "goal_timeline": timeline,
            "goal_states": dict(Counter(r["goal_state"] for r in ok)),
            "nonempty_calls": {field: sum(1 for r in ok if r[field])
                               for field in ("landmarks", "edges", "visited", "frontiers",
                                             "failed", "uncertainties", "supersedes")},
            "confidence": _distribution([r["confidence"] for r in ok]),
            "lag": _distribution([r["lag"] for r in ok]),
            "distinct_memories": len({r["digest"] for r in ok if r["digest"]}),
            "memory_tokens": _distribution([r["memory_tokens"] for r in ok]),
        }

    ok_all = [r for records in per_episode.values() for r in records if r["ok"]]
    return {
        "episodes": episode_summary,
        "goal_states": dict(Counter(r["goal_state"] for r in ok_all)),
        "nonempty_share": {field: (sum(1 for r in ok_all if r[field]) / len(ok_all)
                                   if ok_all else None)
                           for field in ("landmarks", "edges", "visited", "frontiers",
                                         "failed", "uncertainties", "supersedes")},
        "confidence": _distribution([r["confidence"] for r in ok_all]),
        "lag": _distribution([r["lag"] for r in ok_all]),
        "distinct_memories": (mean([len({r["digest"] for r in recs if r["digest"]})
                                    for recs in per_episode.values()])
                              if per_episode else None),
        "memory_tokens": _distribution([r["memory_tokens"] for r in ok_all]),
    }


def _episode_step_stats(rows: list[dict], context_tokens: int) -> dict:
    actions = Counter(_action_name(r["actor"]["action"]) for r in rows)
    prompt = [int(r["actor"]["prompt_tokens"]) for r in rows]
    output = [int(r["actor"]["output_tokens"]) for r in rows]
    cells = [_cell_key(r.get("audit", {}).get("cell")) for r in rows]
    unique_cells = {c for c in cells if c is not None}
    visible = sum(1 for r in rows if r.get("feedback", {}).get("target_visible"))
    blocked = sum(1 for r in rows if r.get("feedback", {}).get("blocked"))
    longest_still, still_share = _zero_move_run(rows)
    memories = {r.get("memory_sha1") for r in rows if r.get("memory_sha1")}
    raw = [r["actor"].get("raw_output") for r in rows]
    decisions = [((r["actor"].get("payload") or {}).get("decision_note") or "")
                 for r in rows]
    said_forward = [i for i, note in enumerate(decisions) if "forward" in note.lower()]
    said_forward_but_turned = [i for i in said_forward
                               if _action_name(rows[i]["actor"]["action"]) != "forward"]
    seconds = [float(r["actor"].get("seconds") or 0.0) for r in rows]
    windows = [len(r.get("window_steps") or []) for r in rows]
    return {
        "steps": len(rows),
        "actions": {name: actions.get(name, 0) for name in ACTION_SET},
        "unparsed_actions": actions.get("unparsed", 0),
        "action_share_forward": actions.get("forward", 0) / len(rows) if rows else None,
        "parse_ok_rate": (sum(1 for r in rows if r["actor"]["parse_ok"]) / len(rows)
                          if rows else None),
        "repaired_steps": sum(1 for r in rows if r["actor"]["repaired"]),
        "steps_over_budget": sum(1 for p in prompt if p > context_tokens),
        "actor_prompt_tokens_per_step": mean(prompt) if prompt else None,
        "max_actor_prompt_tokens": max(prompt) if prompt else 0,
        "prompt_tokens": _distribution(prompt),
        "actor_output_tokens_per_step": mean(output) if output else None,
        "output_tokens": _distribution(output),
        "seconds": _distribution(seconds),
        "window_steps": _distribution(windows),
        "duplicate_raw_share": (sum(1 for a, b in zip(raw, raw[1:]) if a == b)
                                / (len(raw) - 1) if len(raw) > 1 else None),
        "decision_mentions_forward_share": (len(said_forward) / len(rows)
                                            if rows else None),
        "decision_forward_but_turned_share": (len(said_forward_but_turned) / len(rows)
                                             if rows else None),
        "unique_decisions": len({d for d in decisions if d}),
        "target_visible_steps": visible,
        "blocked_steps": blocked,
        "unique_cells": len(unique_cells),
        "longest_still_run": longest_still,
        "still_share": still_share,
        "memory_updates": max(len(memories) - 1, 0),
        "first_visible_step": _first_visible_step(rows),
        **_behaviour(rows),
    }


def load_arm(arm_dir: Path) -> dict:
    result_path = arm_dir / "result.json"
    if not result_path.exists():
        raise FileNotFoundError(result_path)
    result = json.loads(result_path.read_text())
    steps = _read_jsonl(arm_dir / "steps.jsonl")
    compressions = _read_jsonl(arm_dir / "compressions.jsonl")
    mcfg = result.get("memory_config") or {}
    context_tokens = int(mcfg.get("context_token_budget") or 4096)
    grouped = _steps_by_episode(steps)
    episodes = []
    for record in result.get("episodes", []):
        rows = grouped.get(int(record["index"]), [])
        episodes.append({
            "record": record,
            "step_stats": _episode_step_stats(rows, context_tokens),
            "goal_geometry": _goal_geometry(rows, record),
        })
    episodes.sort(key=lambda e: int(e["record"]["index"]))
    reasons = Counter(c.get("reason") for c in compressions if not c.get("ok"))
    tokens = [c.get("memory_tokens") for c in compressions if c.get("memory_tokens") is not None]
    return {
        "dir": str(arm_dir),
        "memory": result.get("memory"),
        "model": result.get("model"),
        "memory_config": mcfg,
        "summary": result.get("summary", {}),
        "episodes": episodes,
        "steps": len(steps),
        "compressions": {
            "calls": len(compressions),
            "ok": sum(1 for c in compressions if c.get("ok")),
            "failure_reasons": dict(reasons),
            "repaired": sum(1 for c in compressions if c.get("repaired")),
            "memory_tokens_mean": mean(tokens) if tokens else None,
            "memory_tokens_max": max(tokens) if tokens else None,
            "memory_tokens": _distribution(tokens),
            "prompt_tokens": _distribution([c.get("prompt_tokens") for c in compressions]),
            "output_tokens": _distribution([c.get("output_tokens") for c in compressions]),
        },
        "memory_trajectory": _memory_trajectory(compressions),
        "token_distributions": {
            "prompt": _distribution([r["actor"]["prompt_tokens"] for r in steps]),
            "output": _distribution([r["actor"]["output_tokens"] for r in steps]),
            "seconds": _distribution([r["actor"].get("seconds") for r in steps]),
            "window_steps": _distribution([len(r.get("window_steps") or []) for r in steps]),
        },
        "action_trace": {(int(r["episode"]), int(r["step"])): _action_name(r["actor"]["action"])
                         for r in steps},
        "final_memory": {int(r["index"]): r.get("final_memory")
                         for r in result.get("episodes", [])},
    }


def _rate(values: list[bool]) -> dict:
    hits = sum(1 for v in values if v)
    return {"count": hits, "total": len(values),
            "rate": hits / len(values) if values else None}


def paired_report(structured: dict, none: dict) -> dict:
    s_idx = {int(e["record"]["index"]): e for e in structured["episodes"]}
    n_idx = {int(e["record"]["index"]): e for e in none["episodes"]}
    shared = sorted(set(s_idx) & set(n_idx))
    if set(s_idx) != set(n_idx):
        raise ValueError(f"arm episode indices differ: structured={sorted(s_idx)} "
                         f"none={sorted(n_idx)}")
    rows = []
    for index in shared:
        s, n = s_idx[index], n_idx[index]

        def arm_row(entry: dict) -> dict:
            stats, record, geo = entry["step_stats"], entry["record"], entry["goal_geometry"]
            return {
                "steps": record["steps"], "success": record["success"],
                "discovered": record["discovered"], "coverage": record["coverage"],
                "compressions": record["compressions"],
                "parse_failures": record["parse_failures"],
                "first_visible_step": stats["first_visible_step"],
                "moves": stats["move_steps"], "path_length": stats["path_length"],
                "net_displacement": stats["net_displacement"],
                "max_radius": stats["max_radius"],
                "unique_cells": stats["unique_cells"], "unique_edges": stats["unique_edges"],
                "still_step_share": stats["still_step_share"],
                "max_dwell": stats["max_dwell"],
                "longest_same_action": stats["longest_same_action"],
                "longest_same_action_name": stats["longest_same_action_name"],
                "longest_forward_run": stats["longest_forward_run"],
                "forward_attempts": stats["forward_attempts"],
                "forward_blocked_rate": stats["forward_blocked_rate"],
                "full_spins": stats["full_spins"], "heading_bins": stats["heading_bins"],
                "new_cells_by_quartile": stats["new_cells_by_quartile"],
                "steps_to_first_move": stats["steps_to_first_move"],
                "decode_forward_but_turned_share":
                    stats["decision_forward_but_turned_share"],
                "goal_start": geo["start"], "goal_final": geo["final"],
                "goal_min": geo["min"], "goal_min_step": geo["min_step"],
                "goal_closer_share": geo["closer_share"],
                "goal_by_quartile": geo["by_quartile"],
                "coverage_by_quartile": stats["coverage_by_quartile"],
                "action_counts": stats["action_counts"],
                "turn_histogram": stats["turn_histogram"],
                "turn_sign_run_max": stats["turn_sign_run_max"],
                "turn_sign_switch_rate": stats["turn_sign_switch_rate"],
                "no_forward_run_max": stats["no_forward_run_max"],
                "post_block_next": stats["post_block_next"],
                "retry_after_block": stats["retry_after_block"],
            }

        s_row, n_row = arm_row(s), arm_row(n)
        numeric = ("moves", "path_length", "net_displacement", "unique_cells",
                   "unique_edges", "goal_start", "goal_final", "goal_min",
                   "forward_attempts", "full_spins")
        rows.append({
            "index": index,
            "start": s["record"]["start"],
            "goal": s["record"]["goal"],
            "heading_deg": s["record"]["heading_deg"],
            "structured": s_row,
            "none": n_row,
            "deltas": {key: (s_row[key] - n_row[key]
                             if s_row[key] is not None and n_row[key] is not None else None)
                       for key in numeric},
            "delta_coverage": s_row["coverage"] - n_row["coverage"],
            "delta_steps": s_row["steps"] - n_row["steps"],
        })

    def arm_rollup(arm: dict) -> dict:
        eps = [e["record"] for e in arm["episodes"]]
        stats = [e["step_stats"] for e in arm["episodes"]]
        return {
            "episodes": len(eps),
            "success": _rate([e["success"] for e in eps]),
            "discovered": _rate([e["discovered"] for e in eps]),
            "mean_coverage": mean([e["coverage"] for e in eps]) if eps else None,
            "mean_steps": mean([e["steps"] for e in eps]) if eps else None,
            "truncated": sum(1 for e in eps if e["truncated"]),
            "mean_revisits": mean([e["revisits"] for e in eps]) if eps else None,
            "mean_collisions": mean([e["collisions"] for e in eps]) if eps else None,
            "parse_failures": sum(e["parse_failures"] for e in eps),
            "parse_ok_rate": (mean([s["parse_ok_rate"] for s in stats])
                              if stats else None),
            "actor_prompt_tokens_per_step": (mean([s["actor_prompt_tokens_per_step"]
                                                   for s in stats]) if stats else None),
            "max_actor_prompt_tokens": max((s["max_actor_prompt_tokens"] for s in stats),
                                           default=0),
            "steps_over_budget": sum(s["steps_over_budget"] for s in stats),
            "action_share_forward": (mean([s["action_share_forward"] for s in stats])
                                     if stats else None),
            "still_share": mean([s["still_share"] for s in stats]) if stats else None,
            "unique_cells": mean([s["unique_cells"] for s in stats]) if stats else None,
            "mean_moves": mean([s["move_steps"] for s in stats]) if stats else None,
            "mean_path_length": mean([s["path_length"] for s in stats]) if stats else None,
            "mean_unique_edges": mean([s["unique_edges"] for s in stats]) if stats else None,
            "mean_still_step_share": (mean([s["still_step_share"] for s in stats])
                                       if stats else None),
            "mean_forward_attempts": (mean([s["forward_attempts"] for s in stats])
                                      if stats else None),
            "mean_full_spins": mean([s["full_spins"] for s in stats]) if stats else None,
            "episodes_with_movement": sum(1 for s in stats if s["move_steps"] > 0),
            "mean_duplicate_raw_share": (mean([s["duplicate_raw_share"] for s in stats
                                               if s["duplicate_raw_share"] is not None])
                                          if any(s["duplicate_raw_share"] is not None
                                                 for s in stats) else None),
            "mean_decision_forward_but_turned": (
                mean([s["decision_forward_but_turned_share"] for s in stats
                      if s["decision_forward_but_turned_share"] is not None])
                if any(s["decision_forward_but_turned_share"] is not None
                       for s in stats) else None),
            "mean_unique_decisions": (mean([s["unique_decisions"] for s in stats])
                                      if stats else None),
            "steps_to_first_move": _distribution([s["steps_to_first_move"] for s in stats]),
            "mean_goal_min": (mean([e["goal_geometry"]["min"] for e in arm["episodes"]
                                    if e["goal_geometry"]["min"] is not None])
                              if any(e["goal_geometry"]["min"] is not None
                                     for e in arm["episodes"]) else None),
            "first_visible": _rate([s["first_visible_step"] is not None for s in stats]),
            "mean_first_visible_step": (mean([s["first_visible_step"] for s in stats
                                              if s["first_visible_step"] is not None])
                                        if any(s["first_visible_step"] is not None
                                               for s in stats) else None),
            "compressions": arm["compressions"],
            "tokens": arm["token_distributions"],
            "summary_tokens_per_episode": arm["summary"].get("summary_tokens_per_episode"),
        }

    s_roll, n_roll = arm_rollup(structured), arm_rollup(none)

    def behaviour_distributions(arm: dict) -> dict:
        stats = [e["step_stats"] for e in arm["episodes"]]
        keys = ("path_length", "net_displacement", "max_radius", "unique_cells",
                "unique_edges", "still_step_share", "max_dwell", "longest_same_action",
                "longest_forward_run", "forward_attempts", "forward_blocked_rate",
                "full_spins", "heading_bins", "steps_to_first_move")
        return {key: _distribution([s[key] for s in stats]) for key in keys}

    def turn_rollup(arm: dict) -> dict:
        stats = [e["step_stats"] for e in arm["episodes"]]
        histogram: Counter = Counter()
        post: Counter = Counter()
        rotations: list[float] = []
        steps: list[float] = []
        still_blocked = retries = 0
        for s in stats:
            histogram.update(s["turn_histogram"])
            post.update(s["post_block_next_counts"])
            retry = s["retry_after_block"]
            rotations.extend(retry["rotations"])
            if retry["steps_p50"] is not None:
                steps.append(retry["steps_p50"])
            still_blocked += retry["still_blocked"]
            retries += retry["n"]
        post_total = sum(post.values())
        return {
            "histogram": dict(sorted(histogram.items(), key=lambda kv: int(kv[0]))),
            "transitions": sum(histogram.values()),
            "action_match_rate": mean([s["turn_action_match_rate"] for s in stats
                                       if s["turn_action_match_rate"] is not None])
                                  if any(s["turn_action_match_rate"] is not None
                                         for s in stats) else None,
            "sign_run_max": max((s["turn_sign_run_max"] for s in stats), default=0),
            "mean_sign_switch_rate": mean([s["turn_sign_switch_rate"] for s in stats
                                           if s["turn_sign_switch_rate"] is not None])
                                     if any(s["turn_sign_switch_rate"] is not None
                                            for s in stats) else None,
            "no_forward_run_max": max((s["no_forward_run_max"] for s in stats), default=0),
            "post_block_next": {k: (v / post_total if post_total else None)
                                for k, v in post.items()},
            "post_block_next_n": post_total,
            "retry_n": retries,
            "retry_still_blocked": still_blocked,
            "retry_still_blocked_share": (still_blocked / retries if retries else None),
            "retry_rotation_p50": _percentile(rotations, 0.5),
            "retry_rotation_max": max(rotations) if rotations else None,
            "retry_steps_p50": _percentile(steps, 0.5),
        }

    def goal_rollup(arm: dict) -> dict:
        geos = [e["goal_geometry"] for e in arm["episodes"]]
        out = {key: _distribution([g[key] for g in geos])
               for key in ("start", "final", "min", "closer_share", "improvement")}
        out["min_step"] = _distribution([g["min_step"] for g in geos])
        return out

    def curves(arm: dict) -> dict:
        cov = [e["step_stats"]["coverage_by_quartile"] for e in arm["episodes"]
               if len(e["step_stats"]["coverage_by_quartile"]) == 4]
        dist = [e["goal_geometry"]["by_quartile"] for e in arm["episodes"]
                if len(e["goal_geometry"]["by_quartile"]) == 4]
        return {
            "coverage": [mean([c[i] for c in cov]) if cov else None for i in range(4)],
            "goal_distance": [mean([d[i] for d in dist]) if dist else None for i in range(4)],
        }

    def action_agreement(s_arm: dict, n_arm: dict) -> dict:
        s_trace, n_trace = s_arm["action_trace"], n_arm["action_trace"]
        keys = sorted(set(s_trace) & set(n_trace))
        per_episode: dict[int, dict] = {}
        disagreements: Counter = Counter()
        for key in keys:
            entry = per_episode.setdefault(key[0], {"n": 0, "same": 0})
            entry["n"] += 1
            if s_trace[key] == n_trace[key]:
                entry["same"] += 1
            else:
                disagreements[(s_trace[key], n_trace[key])] += 1
        return {
            "steps": len(keys),
            "agree_rate": (sum(1 for key in keys if s_trace[key] == n_trace[key]) / len(keys)
                           if keys else None),
            "per_episode": {ep: {"n": v["n"], "agree_rate": v["same"] / v["n"]}
                            for ep, v in sorted(per_episode.items())},
            "disagreements": [{"structured": a, "none": b, "n": c}
                              for (a, b), c in disagreements.most_common()],
            "structured_forward_none_turn": sum(
                c for (a, b), c in disagreements.items() if a == "forward" and b != "forward"),
            "none_forward_structured_turn": sum(
                c for (a, b), c in disagreements.items() if b == "forward" and a != "forward"),
        }

    return {
        "root": None,
        "memory_config": structured["memory_config"] or none["memory_config"],
        "model": structured["model"] or none["model"],
        "structured": s_roll,
        "none": n_roll,
        "paired": {
            "success_delta": s_roll["success"]["rate"] - n_roll["success"]["rate"],
            "discovery_delta": (s_roll["discovered"]["rate"]
                                - n_roll["discovered"]["rate"]),
            "mean_coverage_delta": mean([r["delta_coverage"] for r in rows]) if rows else None,
            "mean_steps_delta": mean([r["delta_steps"] for r in rows]) if rows else None,
            "coverage_wins": sum(1 for r in rows if r["delta_coverage"] > 1e-9),
            "episodes": len(rows),
        },
        "behaviour": {
            "structured": behaviour_distributions(structured),
            "none": behaviour_distributions(none),
        },
        "turns": {"structured": turn_rollup(structured), "none": turn_rollup(none)},
        "goal": {
            "structured": goal_rollup(structured),
            "none": goal_rollup(none),
        },
        "curves": {"structured": curves(structured), "none": curves(none)},
        "action_agreement": action_agreement(structured, none),
        "memory_trajectory": structured["memory_trajectory"],
        "episodes": rows,
        "final_memory": structured["final_memory"],
    }


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _frac(entry: dict) -> str:
    return f"{entry['count']}/{entry['total']}"


def _dist_cell(dist: dict | None, digits: int = 2) -> str:
    if not dist or not dist.get("n"):
        return "–"
    return (f"{dist['p50']:.{digits}f} [{dist['min']:.{digits}f},"
            f"{dist['max']:.{digits}f}]")


def render_markdown(report: dict) -> str:
    s, n, p = report["structured"], report["none"], report["paired"]
    cfg = report["memory_config"] or {}
    model = (report["model"] or {}).get("model_class")
    lines = [
        "# 长程记忆配对分析（structured vs none）",
        "",
        f"- 模型：{model or '–'}",
        f"- 上下文预算：{cfg.get('context_token_budget')} token；记忆上限："
        f"{cfg.get('memory_token_cap')} token；窗口 {cfg.get('window_rounds')} 轮；"
        f"每 {cfg.get('compress_every')} 轮淘汰压缩",
        f"- 配对回合：{p['episodes']}",
        "",
        "## 总体",
        "",
        "| 指标 | structured | none | 差值 |",
        "|---|---|---|---|",
        f"| 成功率 | {_frac(s['success'])} | {_frac(n['success'])} | {p['success_delta']:+.3f} |",
        f"| 发现红盒 | {_frac(s['discovered'])} | {_frac(n['discovered'])} | {p['discovery_delta']:+.3f} |",
        f"| 平均覆盖率 | {_fmt(s['mean_coverage'], 4)} | {_fmt(n['mean_coverage'], 4)} | {p['mean_coverage_delta']:+.4f} |",
        f"| 平均步数 | {_fmt(s['mean_steps'], 1)} | {_fmt(n['mean_steps'], 1)} | {p['mean_steps_delta']:+.1f} |",
        f"| 首次可见步数（均值） | {_fmt(s['mean_first_visible_step'], 1)} | {_fmt(n['mean_first_visible_step'], 1)} | – |",
        f"| 平均重访 | {_fmt(s['mean_revisits'], 1)} | {_fmt(n['mean_revisits'], 1)} | – |",
        f"| 平均碰撞 | {_fmt(s['mean_collisions'], 1)} | {_fmt(n['mean_collisions'], 1)} | – |",
        f"| 截断回合 | {s['truncated']}/{s['episodes']} | {n['truncated']}/{n['episodes']} | – |",
        f"| 有位移回合 | {s['episodes_with_movement']}/{s['episodes']} | {n['episodes_with_movement']}/{n['episodes']} | – |",
        "",
        "## 行为细化（逐回合，位移单位=maze 世界坐标）",
        "",
        "| arm | # | moves | path | net | max半径 | cells | edges | still步占比 | max停留 | 最长同动作 | 最长前进 | 前进/受阻 | 圈数 | 新格Q1-4 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_name in ARMS:
        for row in report["episodes"]:
            m = row[arm_name]
            lines.append(
                f"| {arm_name} | {row['index']} | {m['moves']} | {_fmt(m['path_length'], 2)} | "
                f"{_fmt(m['net_displacement'], 2)} | {_fmt(m['max_radius'], 2)} | "
                f"{m['unique_cells']} | {m['unique_edges']} | "
                f"{_fmt(m['still_step_share'], 2)} | {m['max_dwell']} | "
                f"{m['longest_same_action']}×{m['longest_same_action_name']} | "
                f"{m['longest_forward_run']} | {m['forward_attempts']}/"
                f"{_fmt(m['forward_blocked_rate'], 2)} | {_fmt(m['full_spins'], 1)} | "
                f"{'/'.join(str(v) for v in m['new_cells_by_quartile'])} |")
    turns = report["turns"]

    def hist_cell(entry: dict) -> str:
        return " / ".join(f"{k}°:{v}" for k, v in entry["histogram"].items()) or "–"

    def post_cell(entry: dict) -> str:
        return "/".join(_fmt(entry["post_block_next"].get(k), 2)
                        for k in ("left", "right", "forward"))

    lines += [
        "",
        "## 转向结构（audit heading 差分；left=+15°，right=-15°）",
        "",
        "| 量 | structured | none |",
        "|---|---|---|",
        f"| 步间转角分布 | {hist_cell(turns['structured'])} | {hist_cell(turns['none'])} |",
        f"| 动作-转角一致率 | {_fmt(turns['structured']['action_match_rate'])} | "
        f"{_fmt(turns['none']['action_match_rate'])} |",
        f"| 同向连转最长 | {turns['structured']['sign_run_max']} | "
        f"{turns['none']['sign_run_max']} |",
        f"| 左右翻转率（转向序列） | {_fmt(turns['structured']['mean_sign_switch_rate'])} | "
        f"{_fmt(turns['none']['mean_sign_switch_rate'])} |",
        f"| 无前进最长步数 | {turns['structured']['no_forward_run_max']} | "
        f"{turns['none']['no_forward_run_max']} |",
        f"| 撞墙后下一步 L/R/F | {post_cell(turns['structured'])} | "
        f"{post_cell(turns['none'])} |",
        f"| 撞墙后重试 forward（n/仍被挡） | {turns['structured']['retry_n']}/"
        f"{turns['structured']['retry_still_blocked']} | {turns['none']['retry_n']}/"
        f"{turns['none']['retry_still_blocked']} |",
        f"| 重试前转角 p50/max | {_fmt(turns['structured']['retry_rotation_p50'], 0)}/"
        f"{_fmt(turns['structured']['retry_rotation_max'], 0)} | "
        f"{_fmt(turns['none']['retry_rotation_p50'], 0)}/"
        f"{_fmt(turns['none']['retry_rotation_max'], 0)} |",
        f"| 重试步数 p50 | {_fmt(turns['structured']['retry_steps_p50'], 0)} | "
        f"{_fmt(turns['none']['retry_steps_p50'], 0)} |",
        "",
        "| arm | # | L/R/F | 同向连转max | 翻转率 | 无前进max | 撞墙后 L/R/F | 重试 n/仍挡/转角p50 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm_name in ARMS:
        for row in report["episodes"]:
            m = row[arm_name]
            counts = m["action_counts"]
            left, right, forward = counts["left"], counts["right"], counts["forward"]
            retry = m["retry_after_block"]
            lines.append(
                f"| {arm_name} | {row['index']} | {left}/{right}/{forward} | "
                f"{m['turn_sign_run_max']} | {_fmt(m['turn_sign_switch_rate'], 2)} | "
                f"{m['no_forward_run_max']} | "
                f"{'/'.join(_fmt(m['post_block_next'].get(k), 2) for k in ('left', 'right', 'forward'))} | "
                f"{retry['n']}/{retry['still_blocked']}/"
                f"{_fmt(retry['rotation_p50'], 0)} |")
    lines += [
        "",
        "## 目标几何（audit-only，模型不可见）",
        "",
        "| # | 起点距离 S/N | 终点距离 S/N | 最近距离 S/N | 最近步 S/N | 靠近步占比 S/N | 改善 S/N |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["episodes"]:
        a, b = row["structured"], row["none"]
        lines.append(
            f"| {row['index']} | {_fmt(a['goal_start'], 2)}/{_fmt(b['goal_start'], 2)} | "
            f"{_fmt(a['goal_final'], 2)}/{_fmt(b['goal_final'], 2)} | "
            f"{_fmt(a['goal_min'], 2)}/{_fmt(b['goal_min'], 2)} | "
            f"{_fmt(a['goal_min_step'], 0)}/{_fmt(b['goal_min_step'], 0)} | "
            f"{_fmt(a['goal_closer_share'], 3)}/{_fmt(b['goal_closer_share'], 3)} | "
            f"{_fmt(a['goal_start'] - a['goal_min'], 2)}/"
            f"{_fmt(b['goal_start'] - b['goal_min'], 2)} |")
    agree = report["action_agreement"]
    lines += [
        "",
        "## 每步动作一致性（两臂同一回合同一步）",
        "",
        f"- 可比步数：{agree['steps']}；一致率：{_fmt(agree['agree_rate'], 4)}",
        f"- structured 前进而 none 转向：{agree['structured_forward_none_turn']} 步；"
        f"none 前进而 structured 转向：{agree['none_forward_structured_turn']} 步",
        "- 分歧组合（前 5）：" + ("; ".join(
            f"{d['structured']}vs{d['none']}×{d['n']}" for d in agree["disagreements"][:5]) or "–"),
        "",
        "| # | 一致率 |",
        "|---|---|",
    ]
    for row in report["episodes"]:
        entry = agree["per_episode"].get(row["index"])
        lines.append(f"| {row['index']} | "
                     f"{_fmt(entry['agree_rate'], 3) if entry else '–'} |")
    lines += [
        "",
        "## 四分位曲线（episode 内跨回合均值）",
        "",
        "| 量 | Q1 | Q2 | Q3 | Q4 |",
        "|---|---|---|---|---|",
    ]
    for label, key in (("覆盖率 structured", ("structured", "coverage")),
                       ("覆盖率 none", ("none", "coverage")),
                       ("目标距离 structured", ("structured", "goal_distance")),
                       ("目标距离 none", ("none", "goal_distance"))):
        arm_name, curve_name = key
        values = report["curves"][arm_name][curve_name]
        cells = [_fmt(values[i], 4) if i < len(values) and values[i] is not None else "–"
                 for i in range(4)]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 工程合同",
        "",
        "| 指标 | structured | none |",
        "|---|---|---|",
        f"| 动作解析成功率 | {_fmt(s['parse_ok_rate'])} | {_fmt(n['parse_ok_rate'])} |",
        f"| 解析失败步数 | {s['parse_failures']} | {n['parse_failures']} |",
        f"| 每步 actor prompt token | {_fmt(s['actor_prompt_tokens_per_step'], 1)} | {_fmt(n['actor_prompt_tokens_per_step'], 1)} |",
        f"| prompt token p50[min,max] | {_dist_cell(s['tokens']['prompt'], 0)} | {_dist_cell(n['tokens']['prompt'], 0)} |",
        f"| 输出 token p50[min,max] | {_dist_cell(s['tokens']['output'], 0)} | {_dist_cell(n['tokens']['output'], 0)} |",
        f"| 每步耗时 s p50[min,max] | {_dist_cell(s['tokens']['seconds'])} | {_dist_cell(n['tokens']['seconds'])} |",
        f"| 窗口轮数 p50[max] | {_dist_cell(s['tokens']['window_steps'], 0)} | {_dist_cell(n['tokens']['window_steps'], 0)} |",
        f"| 最大 actor prompt token | {s['max_actor_prompt_tokens']} | {n['max_actor_prompt_tokens']} |",
        f"| 超预算步数 | {s['steps_over_budget']} | {n['steps_over_budget']} |",
        f"| 前进动作占比 | {_fmt(s['action_share_forward'])} | {_fmt(n['action_share_forward'])} |",
        f"| 逐字重复上一步输出占比 | {_fmt(s['mean_duplicate_raw_share'])} | {_fmt(n['mean_duplicate_raw_share'])} |",
        f"| decision 说 forward 却转向占比 | {_fmt(s['mean_decision_forward_but_turned'])} | {_fmt(n['mean_decision_forward_but_turned'])} |",
        f"| 不同 decision 文本数（回合均值） | {_fmt(s['mean_unique_decisions'], 1)} | {_fmt(n['mean_unique_decisions'], 1)} |",
        f"| 静止步占比（最长静止段） | {_fmt(s['still_share'])} | {_fmt(n['still_share'])} |",
        f"| 平均访问格数 | {_fmt(s['unique_cells'], 1)} | {_fmt(n['unique_cells'], 1)} |",
        f"| 摘要调用 | {s['compressions']['calls']} | 0 |",
        f"| 摘要成功 / 失败原因 | {s['compressions']['ok']} / {s['compressions']['failure_reasons'] or '{}'} | – |",
        f"| 记忆 token 均值 / 最大 | {_fmt(s['compressions']['memory_tokens_mean'], 1)} / {_fmt(s['compressions']['memory_tokens_max'])} | – |",
        f"| 每回合摘要 token | {_fmt(s['summary_tokens_per_episode'], 1)} | – |",
        "",
        "## 配对回合",
        "",
        "| # | start→goal | 朝向 | steps S/N | 成功 S/N | 发现 S/N | 覆盖率 S/N | Δ覆盖 | 压缩 | 解析失败 S/N |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["episodes"]:
        a, b = row["structured"], row["none"]
        lines.append(
            f"| {row['index']} | {tuple(row['start'])}→{tuple(row['goal'])} | "
            f"{_fmt(row['heading_deg'], 0)}° | {a['steps']}/{b['steps']} | "
            f"{int(a['success'])}/{int(b['success'])} | "
            f"{int(a['discovered'])}/{int(b['discovered'])} | "
            f"{a['coverage']:.4f}/{b['coverage']:.4f} | {row['delta_coverage']:+.4f} | "
            f"{a['compressions']} | {a['parse_failures']}/{b['parse_failures']} |")
    lines += ["", f"覆盖率胜出回合：structured {p['coverage_wins']}/{p['episodes']}", ""]
    traj = report.get("memory_trajectory") or {}
    if traj.get("episodes"):
        episodes = traj["episodes"]
        lines += [
            "## 结构化臂记忆演化（逐回合）",
            "",
            f"- 压缩成功：{sum(e['ok'] for e in episodes.values())}/"
            f"{sum(e['calls'] for e in episodes.values())}；"
            f"goal_state 分布：{traj['goal_states']}",
            "- 非空压缩占比：" + "; ".join(f"{k}={_fmt(v)}"
                                     for k, v in traj["nonempty_share"].items()),
            f"- confidence 分布 p50[min,max]：{_dist_cell(traj['confidence'])}；"
            f"source 滞后步 p50[min,max]：{_dist_cell(traj['lag'], 0)}；"
            f"每回合不同记忆内容数均值：{_fmt(traj['distinct_memories'], 1)}",
            "",
            "| # | 调用/成功 | goal 时间线（step:state） | landmarks | edges | visited | failed | lag p50[min,max] | 不同记忆 | tokens p50/max |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for ep in sorted(episodes):
            e = episodes[ep]
            timeline = " → ".join(f"{step}:{state}" for step, state in e["goal_timeline"][:6])
            if len(e["goal_timeline"]) > 6:
                timeline += " → …"
            tokens = e["memory_tokens"]
            lines.append(
                f"| {ep} | {e['calls']}/{e['ok']} | {timeline or '–'} | "
                f"{e['nonempty_calls']['landmarks']} | {e['nonempty_calls']['edges']} | "
                f"{e['nonempty_calls']['visited']} | {e['nonempty_calls']['failed']} | "
                f"{_dist_cell(e['lag'], 0)} | {e['distinct_memories']} | "
                f"{_fmt(tokens['p50'], 0) if tokens['n'] else '–'}/"
                f"{_fmt(tokens['max'], 0) if tokens['n'] else '–'} |")
        lines.append("")
    if report.get("final_memory"):
        lines += ["## 结构化臂最终记忆", ""]
        for index in sorted(report["final_memory"]):
            blob = json.dumps(report["final_memory"][index], ensure_ascii=False, default=str)
            if len(blob) > 400:
                blob = blob[:400] + "…"
            lines.append(f"- 回合 {index}: `{blob}`")
        lines.append("")
    return "\n".join(lines)


def analyse(root: Path | None, structured_dir: Path | None,
            none_dir: Path | None) -> dict:
    if root is not None:
        structured_dir = structured_dir or root / "structured"
        none_dir = none_dir or root / "none"
    if structured_dir is None or none_dir is None:
        raise ValueError("pass --root or both --structured and --none")
    report = paired_report(load_arm(Path(structured_dir)), load_arm(Path(none_dir)))
    report["root"] = str(root) if root is not None else None
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="paired analysis of the memory study")
    parser.add_argument("--root", default=None,
                        help="run root containing structured/ and none/")
    parser.add_argument("--structured", default=None)
    parser.add_argument("--none", default=None)
    parser.add_argument("--out", default=None,
                        help="report directory (default: the run root)")
    args = parser.parse_args(argv)
    root = Path(args.root) if args.root else None
    report = analyse(root,
                     Path(args.structured) if args.structured else None,
                     Path(args.none) if args.none else None)
    out = Path(args.out) if args.out else (root or Path(args.structured).parent)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    markdown = render_markdown(report)
    (out / "report.md").write_text(markdown)
    print(markdown)
    return report


if __name__ == "__main__":
    main()
