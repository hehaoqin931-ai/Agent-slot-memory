#!/usr/bin/env python
"""Fine-grained comparison of the two r4 conditions (short_window vs text_k4).

Reads the raw run artifacts (steps.jsonl / truth.jsonl / summaries.jsonl per
condition) and writes metrics.json plus PNG/PDF figures.

    python make_r4_fine_compare.py --data /tmp/r4_fine --out ./analysis_r4_viz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

CONDS = [
    ("short", "short_window · r4", "#6B7280"),
    ("text", "text_k4 · r4", "#2563EB"),
    ("short5", "short_window · r5", "#EA580C"),
]
COND_LABEL = {"short": "short r4", "text": "text_k4 r4", "short5": "short r5"}
COND_COLOR = {"short": "#6B7280", "text": "#2563EB", "short5": "#EA580C"}

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _load_steps(path: Path) -> pd.DataFrame:
    rows = []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            actor = rec["actor"]
            raw = actor.get("raw") or ""
            rows.append({
                "ep": rec["episode"],
                "t": rec["step"],
                "act": actor.get("action"),
                "executed": actor.get("executed"),
                "fallback": bool(actor.get("fallback")),
                "hit": bool(actor.get("hit_token_limit")),
                "closed": bool(actor.get("thinking_closed")),
                "invalid": bool(actor.get("invalid")),
                "prompt_tokens": actor.get("prompt_tokens") or 0,
                "output_tokens": actor.get("output_tokens") or 0,
                "think_tokens": actor.get("thinking_tokens") or 0,
                "answer_tokens": actor.get("answer_tokens") or 0,
                "seconds": actor.get("seconds") or 0.0,
                "raw_chars": len(raw),
                "memver": rec.get("memory_version"),
                "memstep": rec.get("memory_through_step"),
                "unwritten": rec.get("unwritten"),
                "written": rec.get("written_through"),
            })
    return pd.DataFrame(rows)


def _load_truth(path: Path) -> pd.DataFrame:
    rows = []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            truth = rec["truth"]
            rows.append({
                "ep": rec["episode"],
                "t": rec["step"],
                "moved": float(rec["moved"]),
                "cell": tuple(truth["cell"]),
                "coverage": float(truth["coverage"]),
                "heading": float(truth["heading_deg"]),
                "visible": bool(truth["target_visible"]),
                "discovered": bool(truth["discovered"]),
                "goal": tuple(truth["goal"]),
                "start": tuple(truth["start"]),
            })
    return pd.DataFrame(rows)


def load_condition(data_root: Path, tag: str) -> pd.DataFrame:
    steps = _load_steps(data_root / tag / "steps.jsonl")
    truth = _load_truth(data_root / tag / "truth.jsonl")
    df = steps.merge(truth, on=["ep", "t"], how="left", validate="one_to_one")
    df["forward"] = df["act"].eq("FORWARD")
    df["blocked"] = df["forward"] & (df["moved"] < 0.075)
    df["valid"] = ~df["hit"]
    df["turn"] = df["act"].ne("FORWARD")
    df["newcell"] = 0
    for _, idx in df.groupby("ep").groups.items():
        cells = df.loc[idx, "cell"].tolist()
        new = [0] + [int(a != b) for a, b in zip(cells[:-1], cells[1:])]
        df.loc[idx, "newcell"] = new
    df["unique_cells"] = df.groupby("ep")["newcell"].cumsum() + 1
    prev_blocked = df.groupby("ep")["blocked"].shift(1).fillna(False).astype(bool)
    df["prev_blocked"] = prev_blocked
    df["mem_new"] = df.groupby("ep")["memver"].diff().fillna(0).ne(0)
    return df


def _runs(flags: list[bool]) -> list[int]:
    out, cur = [], 0
    for f in flags:
        if f:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def _action_runs(seq: list[str]) -> dict[str, list[int]]:
    runs: dict[str, list[int]] = {}
    cur = seq[0]
    length = 1
    for a in seq[1:]:
        if a == cur:
            length += 1
        else:
            runs.setdefault(cur, []).append(length)
            cur, length = a, 1
    runs.setdefault(cur, []).append(length)
    return runs


def summarize(df: pd.DataFrame, tag: str, name: str) -> dict:
    n = len(df)
    valid = df[df["valid"]]
    exec_frac = df["act"].value_counts(normalize=True).to_dict()
    valid_frac = valid["act"].value_counts(normalize=True).to_dict()
    out = {
        "condition": name,
        "tag": tag,
        "steps": int(n),
        "episodes": int(df["ep"].nunique()),
        "executed_action_frac": {k: round(float(v), 4) for k, v in exec_frac.items()},
        "valid_action_frac": {k: round(float(v), 4) for k, v in valid_frac.items()},
        "fallback_frac": round(float(df["fallback"].mean()), 4),
        "truncation_frac": round(float(df["hit"].mean()), 4),
        "thinking_unclosed_frac": round(float((~df["closed"]).mean()), 4),
        "valid_thinking_tokens": {
            "mean": round(float(valid["think_tokens"].mean()), 1),
            "median": float(valid["think_tokens"].median()),
            "p90": float(valid["think_tokens"].quantile(0.9)),
            "p99": float(valid["think_tokens"].quantile(0.99)),
        },
        "truncated_raw_chars": {
            "mean": round(float(df.loc[df["hit"], "raw_chars"].mean()), 1),
            "median": float(df.loc[df["hit"], "raw_chars"].median()),
        },
        "prompt_tokens": {
            "mean": round(float(df["prompt_tokens"].mean()), 1),
            "max": int(df["prompt_tokens"].max()),
        },
        "output_tokens_mean": round(float(df["output_tokens"].mean()), 1),
        "seconds": {
            "mean": round(float(df["seconds"].mean()), 3),
            "median": round(float(df["seconds"].median()), 3),
            "p90": round(float(df["seconds"].quantile(0.9)), 3),
        },
        "wall_seconds_sum": round(float(df["seconds"].sum()), 1),
        "forward_steps": int(df["forward"].sum()),
        "forward_blocked_frac": round(float(df["blocked"].sum() / max(1, df["forward"].sum())), 4),
        "translation_m": round(float(df["moved"].sum()), 2),
        "translation_per_100_steps": round(float(df["moved"].sum() / n * 100), 2),
        "turns_per_forward": round(float(df["turn"].sum() / max(1, df["forward"].sum())), 3),
        "unique_cells_per_ep": {
            str(k): int(v) for k, v in df.groupby("ep")["unique_cells"].max().items()
        },
        "coverage_final_per_ep": {
            str(k): round(float(v), 4) for k, v in df.groupby("ep")["coverage"].max().items()
        },
        "new_cell_steps": int(df["newcell"].sum()),
        "steps_per_new_cell": round(float(n / max(1, df["newcell"].sum())), 1),
        "blocked_persistence": {
            "p_blocked_given_prev_blocked": round(float(
                df.loc[df["prev_blocked"] & df["forward"], "blocked"].mean()), 4),
            "p_blocked_given_prev_ok": round(float(
                df.loc[~df["prev_blocked"] & df["forward"], "blocked"].mean()), 4),
        },
    }
    # per-episode streaks / last discovery
    streaks, last_new, blocked_runs, trunc_runs, act_runs = [], [], [], [], []
    for ep, g in df.groupby("ep"):
        no_new = _runs(g["newcell"].eq(0).tolist())
        streaks.append(max(no_new) if no_new else 0)
        new_steps = g.loc[g["newcell"].eq(1), "t"]
        last_new.append(int(new_steps.max()) if len(new_steps) else -1)
        blocked_runs.extend(_runs(g["blocked"].tolist()))
        trunc_runs.extend(_runs(g["hit"].tolist()))
        for act, run in _action_runs(g["act"].tolist()).items():
            act_runs.extend((act, r) for r in run)
    out["max_no_new_cell_streak_per_ep"] = {str(k): int(v) for k, v in zip(sorted(df["ep"].unique()), streaks)}
    out["last_new_cell_step_per_ep"] = {str(k): int(v) for k, v in zip(sorted(df["ep"].unique()), last_new)}
    out["blocked_run"] = {
        "max": int(max(blocked_runs)) if blocked_runs else 0,
        "mean": round(float(np.mean(blocked_runs)), 2) if blocked_runs else 0,
        "n_runs": len(blocked_runs),
    }
    out["truncation_run"] = {
        "max": int(max(trunc_runs)) if trunc_runs else 0,
        "mean": round(float(np.mean(trunc_runs)), 2) if trunc_runs else 0,
        "n_runs": len(trunc_runs),
    }
    runs_df = pd.DataFrame(act_runs, columns=["act", "len"])
    out["action_run"] = {
        k: {"max": int(g["len"].max()), "mean": round(float(g["len"].mean()), 2)}
        for k, g in runs_df.groupby("act")
    }
    # transition matrix over executed actions, row-normalised
    acts = ["FORWARD", "LEFT", "RIGHT"]
    mat = pd.DataFrame(0, index=acts, columns=acts, dtype=float)
    for _, g in df.groupby("ep"):
        seq = g["act"].tolist()
        for a, b in zip(seq[:-1], seq[1:]):
            mat.loc[a, b] += 1
    out["transition_counts"] = mat.astype(int).to_dict()
    out["transition_row_frac"] = (mat.div(mat.sum(axis=1), axis=0)).round(3).fillna(0).to_dict()
    # truncation by phase
    out["truncation_first50"] = round(float(df.loc[df["t"] < 50, "hit"].mean()), 4)
    out["truncation_last50"] = round(float(df.loc[df["t"] >= df["t"].max() - 49, "hit"].mean()), 4)
    nxt_act = df.groupby("ep")["act"].shift(-1)
    nxt_hit = df.groupby("ep")["hit"].shift(-1)
    blocked_f = df["blocked"]
    out["after_blocked_forward"] = {
        "repeat_forward_frac": round(float(nxt_act[blocked_f].eq("FORWARD").mean()), 4),
        "turn_frac": round(float(nxt_act[blocked_f].ne("FORWARD").mean()), 4),
        "next_reply_truncation_frac": round(float(nxt_hit[blocked_f].mean()), 4),
    }
    prev_hit = df.groupby("ep")["hit"].shift(1).fillna(False).astype(bool)
    out["truncation_autocorr"] = {
        "p_hit_given_prev_hit": round(float(df.loc[prev_hit, "hit"].mean()), 4),
        "p_hit_given_prev_ok": round(float(df.loc[~prev_hit, "hit"].mean()), 4),
    }
    out["seconds_truncated_vs_valid"] = {
        "truncated": round(float(df.loc[df["hit"], "seconds"].mean()), 3),
        "valid": round(float(df.loc[~df["hit"], "seconds"].mean()), 3),
    }
    valid = df[df["valid"]]
    q = pd.cut(valid["t"], 4)
    out["valid_thinking_by_step_quartile"] = {
        f"q{i+1}": round(float(g["think_tokens"].mean()), 1)
        for i, (_, g) in enumerate(valid.groupby(q, observed=True))
    }
    out["valid_forward_frac_by_step_quartile"] = {
        f"q{i+1}": round(float(g["forward"].mean()), 4)
        for i, (_, g) in enumerate(valid.groupby(q, observed=True))
    }
    if tag == "text":
        out["trunc_when_memory_written"] = round(float(df.loc[df["mem_new"], "hit"].mean()), 4)
        out["trunc_when_no_memory_write"] = round(float(df.loc[~df["mem_new"], "hit"].mean()), 4)
        out["memory_updates_per_ep"] = {
            str(k): int(v) for k, v in df.groupby("ep")["mem_new"].sum().items()
        }
        pt = pd.qcut(df["prompt_tokens"], 4, duplicates="drop")
        out["truncation_by_prompt_quartile"] = {
            f"q{i+1}": round(float(g["hit"].mean()), 4)
            for i, (_, g) in enumerate(df.groupby(pt, observed=True))
        }
    return out


def summarize_memory(data_root: Path, tag: str) -> dict:
    path = data_root / tag / "summaries.jsonl"
    if not path.exists() or path.stat().st_size == 0:
        return {"calls": 0}
    rows = []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            o = json.loads(line)
            rows.append({
                "ep": o["episode"], "t": o["step"], "trigger": o["trigger"],
                "ok": bool(o["ok"]), "changed": bool(o["changed"]),
                "retried": bool(o["retried"]), "calls": o["calls"],
                "prompt_tokens": o["prompt_tokens"], "output_tokens": o["output_tokens"],
                "seconds": o["seconds"], "old": o["old_version"], "new": o["new_version"],
                "start": o["start_frame"], "end": o["end_frame"],
                "pending": o["pending_transitions"],
                "problems": o.get("problems") or [],
            })
    s = pd.DataFrame(rows)
    buckets: dict[str, int] = {}
    for probs in s["problems"] if "problems" in s else []:
        for p in probs or []:
            text = str(p)
            if "12288 cap" in text or "snapshot is" in text:
                key = "snapshot_over_cap"
            elif "missing outcome" in text:
                key = "missing_outcome"
            elif "unknown field" in text:
                key = "unknown_field"
            elif "over the 8 cap" in text:
                key = "evidence_over_cap"
            else:
                key = "other"
            buckets[key] = buckets.get(key, 0) + 1
    return {
        "calls": int(len(s)),
        "per_episode": {str(k): int(v) for k, v in s.groupby("ep").size().items()},
        "ok_frac": round(float(s["ok"].mean()), 4),
        "changed_frac": round(float(s["changed"].mean()), 4),
        "retried_frac": round(float(s["retried"].mean()), 4),
        "first_try_ok_frac": round(float((~s["retried"] & s["ok"]).mean()), 4),
        "changed_calls": int(s["changed"].sum()),
        "problem_buckets": buckets,
        "prompt_tokens_mean": round(float(s["prompt_tokens"].mean()), 1),
        "output_tokens_mean": round(float(s["output_tokens"].mean()), 1),
        "output_tokens_total": int(s["output_tokens"].sum()),
        "seconds_mean": round(float(s["seconds"].mean()), 2),
        "row": s,
    }


def _roll(series: np.ndarray, w: int) -> np.ndarray:
    s = pd.Series(series, dtype=float)
    return s.rolling(w, min_periods=1).mean().to_numpy()


def _bin_rate(df: pd.DataFrame, col: str, bin_size: int) -> tuple[np.ndarray, np.ndarray]:
    bins = np.arange(0, 384 + bin_size, bin_size)
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sub = df[(df["t"] >= lo) & (df["t"] < hi)]
        xs.append((lo + hi - 1) / 2)
        ys.append(sub[col].mean() if len(sub) else np.nan)
    return np.array(xs), np.array(ys)


def fig_trajectories(dfs, outdir: Path) -> None:
    nrow = len(CONDS)
    fig, axes = plt.subplots(nrow, 4, figsize=(10.5, 2.55 * nrow), sharex=True, sharey=True)
    if nrow == 1:
        axes = np.array([axes])
    for row, (tag, name, color) in enumerate(CONDS):
        df = dfs[tag]
        for col, (ep, g) in enumerate(df.groupby("ep")):
            ax = axes[row, col]
            for k in range(8):
                ax.axhline(k - 0.5, color="#E5E7EB", lw=0.4, zorder=0)
                ax.axvline(k - 0.5, color="#E5E7EB", lw=0.4, zorder=0)
            cells = np.array(g["cell"].tolist(), dtype=float)
            yx = cells[:, ::-1]  # x=col, y=row
            pts = yx.reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = LineCollection(segs, cmap="viridis", linewidths=1.0, alpha=0.9)
            lc.set_array(np.arange(len(segs)))
            ax.add_collection(lc)
            visited = np.unique(cells, axis=0)
            ax.scatter(visited[:, 1], visited[:, 0], s=18, facecolor="none",
                       edgecolor=color, linewidth=0.6, alpha=0.7, zorder=2)
            blocked = g[g["blocked"]]
            if len(blocked):
                bc = np.array(blocked["cell"].tolist(), dtype=float)
                ax.scatter(bc[:, 1], bc[:, 0], marker="x", s=14, color="#DC2626",
                           linewidth=0.7, alpha=0.55, zorder=3)
            start = np.array(g["start"].iloc[0], dtype=float)
            goal = np.array(g["goal"].iloc[0], dtype=float)
            ax.scatter([start[1]], [start[0]], marker="s", s=34, color="#16A34A", zorder=4)
            ax.scatter([goal[1]], [goal[0]], marker="*", s=90, color="#DC2626", zorder=4)
            cov = g["coverage"].max() * 100
            cells_n = int(g["unique_cells"].max())
            ax.set_title(f"ep{ep}  cov {cov:.1f}%  cells {cells_n}", pad=2)
            ax.set_xlim(-0.6, 7.6)
            ax.set_ylim(7.6, -0.6)
            ax.set_aspect("equal")
            ax.set_xticks(range(0, 8, 2))
            ax.set_yticks(range(0, 8, 2))
            if col == 0:
                ax.set_ylabel(f"{COND_LABEL[tag]}\nrow")
            if row == 1:
                ax.set_xlabel("col")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 383))
    cbar = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01)
    cbar.set_label("step")
    fig.legend(handles=[
        plt.Line2D([], [], marker="s", ls="", color="#16A34A", label="start"),
        plt.Line2D([], [], marker="*", ls="", color="#DC2626", markersize=8, label="goal"),
        plt.Line2D([], [], marker="x", ls="", color="#DC2626", label="blocked FORWARD"),
    ], loc="upper right", frameon=False, ncol=3)
    fig.savefig(outdir / "fig1_trajectories.png")
    fig.savefig(outdir / "fig1_trajectories.pdf")
    plt.close(fig)


def fig_exploration(dfs, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for tag, name, color in CONDS:
        df = dfs[tag]
        for ep, g in df.groupby("ep"):
            axes[0].plot(g["t"], g["coverage"] * 100, color=color, lw=0.5, alpha=0.35)
            axes[1].plot(g["t"], g["unique_cells"], color=color, lw=0.5, alpha=0.35)
        mean = df.groupby("t")[["coverage", "unique_cells"]].mean()
        axes[0].plot(mean.index, mean["coverage"] * 100, color=color, lw=1.6,
                     label=COND_LABEL[tag])
        axes[1].plot(mean.index, mean["unique_cells"], color=color, lw=1.6,
                     label=COND_LABEL[tag])
    axes[0].set_ylabel("coverage (%)")
    axes[1].set_ylabel("distinct cells visited")
    for ax in axes:
        ax.set_xlabel("step")
        ax.set_xlim(0, 383)
        ax.grid(color="#EEEEEE", lw=0.4)
    axes[0].legend(frameon=False, loc="upper left")
    fig.savefig(outdir / "fig2_exploration.png")
    fig.savefig(outdir / "fig2_exploration.pdf")
    plt.close(fig)


def fig_actions(dfs, outdir: Path) -> None:
    fig = plt.figure(figsize=(11.5, 3.2))
    ncol = len(CONDS) + 1
    gs = fig.add_gridspec(1, ncol, width_ratios=[1] * len(CONDS) + [0.85], wspace=0.45)
    colors = {"FORWARD": "#1F2937", "LEFT": "#D97706", "RIGHT": "#0EA5E9"}
    first = None
    for i, (tag, name, color) in enumerate(CONDS):
        ax = fig.add_subplot(gs[0, i], sharey=first)
        first = first or ax
        df = dfs[tag]
        for act in ["FORWARD", "LEFT", "RIGHT"]:
            series = df.groupby("t")["act"].apply(lambda s: (s == act).mean()).to_numpy()
            ax.plot(np.arange(len(series)), _roll(series, 25), color=colors[act], lw=1.2,
                    label=act)
        ax.set_title(COND_LABEL[tag], pad=2)
        ax.set_xlabel("step")
        ax.set_ylim(0, 1)
        ax.grid(color="#EEEEEE", lw=0.4)
    first.set_ylabel("executed action share (25-step mean)")
    handles = [plt.Line2D([], [], color=colors[a], lw=1.4, label=a)
               for a in ["FORWARD", "LEFT", "RIGHT"]]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.33, 1.07))
    ax2 = fig.add_subplot(gs[0, ncol - 1])
    width = 0.26
    for i, (tag, name, color) in enumerate(CONDS):
        df = dfs[tag]
        valid = df[df["valid"]]
        vals = [valid["act"].eq(a).mean() for a in ["FORWARD", "LEFT", "RIGHT"]]
        vals.append(df["fallback"].mean())
        xs = np.arange(4) + (i - 1) * width
        ax2.bar(xs, vals, width=width * 0.95, color=color, alpha=0.85,
                label=COND_LABEL[tag])
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(["F", "L", "R", "fallback"])
    ax2.set_title("valid mix + fallback", pad=14)
    ax2.set_ylabel("share of valid steps\n(fallback: of all steps)")
    ax2.legend(frameon=False, fontsize=6)
    fig.savefig(outdir / "fig3_actions.png")
    fig.savefig(outdir / "fig3_actions.pdf")
    plt.close(fig)


def fig_truncation(dfs, outdir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0))
    ax = axes[0, 0]
    for tag, name, color in CONDS:
        xs, ys = _bin_rate(dfs[tag], "hit", 32)
        ax.plot(xs, ys * 100, color=color, lw=1.4, marker="o", ms=2.5,
                label=COND_LABEL[tag])
    ax.set_xlabel("step")
    ax.set_ylabel("truncated replies (%)")
    ax.set_ylim(0, 100)
    ax.grid(color="#EEEEEE", lw=0.4)
    ax.legend(frameon=False)
    ax = axes[0, 1]
    bins = np.arange(0.5, 8.5, 1)
    for tag, name, color in CONDS:
        df = dfs[tag]
        runs = []
        for _, g in df.groupby("ep"):
            runs.extend(_runs(g["hit"].tolist()))
        hist, _ = np.histogram(runs, bins=bins)
        ax.bar(np.arange(1, 8) + (0.18 if tag == "text" else -0.18), hist,
               width=0.34, color=color, alpha=0.85, label=COND_LABEL[tag])
    ax.set_xlabel("consecutive truncated steps")
    ax.set_ylabel("run count")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    ax = axes[1, 0]
    labels, heights, colors = [], [], []
    for tag, name, color in CONDS:
        df = dfs[tag]
        if tag == "text":
            labels += ["text\nno write", "text\nwrite step"]
            heights += [df.loc[~df["mem_new"], "hit"].mean(),
                        df.loc[df["mem_new"], "hit"].mean()]
            colors += [color, "#93C5FD"]
        else:
            labels += [f"{COND_LABEL[tag]}\nall"]
            heights += [df["hit"].mean()]
            colors += [color]
    ax.bar(range(len(heights)), np.array(heights) * 100, color=colors)
    ax.set_xticks(range(len(heights)))
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("truncated replies (%)")
    ax.set_ylim(0, 100)
    ax = axes[1, 1]
    df = dfs["text"]
    pt = pd.qcut(df["prompt_tokens"], 4, duplicates="drop")
    rates = [g["hit"].mean() for _, g in df.groupby(pt, observed=True)]
    ax.plot(range(1, len(rates) + 1), np.array(rates) * 100, color=COND_COLOR["text"],
            marker="o", ms=3, lw=1.3, label="text_k4 by prompt quartile")
    ax.axhline(dfs["short"]["hit"].mean() * 100, color=COND_COLOR["short"], lw=1.0,
               ls="--", label="short_window mean")
    ax.set_xticks(range(1, len(rates) + 1))
    ax.set_xlabel("prompt-token quartile (Q1 low)")
    ax.set_ylabel("truncated replies (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(outdir / "fig4_truncation.png")
    fig.savefig(outdir / "fig4_truncation.pdf")
    plt.close(fig)


def _smooth(values: np.ndarray, w: int = 25) -> np.ndarray:
    s = pd.Series(values, dtype=float)
    return s.rolling(w, min_periods=w).mean().to_numpy()


def fig_cost(dfs, outdir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0))
    ax = axes[0, 0]
    for tag, name, color in CONDS:
        df = dfs[tag]
        mean = df[df["valid"]].groupby("t")["think_tokens"].mean()
        ax.plot(mean.index, _smooth(mean.to_numpy()), color=color, lw=1.3,
                label=COND_LABEL[tag])
    ax.set_xlabel("step")
    ax.set_ylabel("valid-step thinking tokens\n(25-step mean)")
    ax.set_xlim(0, 383)
    ax.legend(frameon=False)
    ax = axes[0, 1]
    for tag, name, color in CONDS:
        v = dfs[tag].loc[dfs[tag]["valid"], "think_tokens"].to_numpy()
        ax.hist(v, bins=np.arange(0, 4200, 200), weights=np.ones_like(v) / len(v) * 100,
                histtype="step", color=color, lw=1.2, label=COND_LABEL[tag])
    ax.set_xlabel("thinking tokens (valid steps)")
    ax.set_ylabel("share of valid steps (%)")
    ax.legend(frameon=False)
    ax = axes[1, 0]
    for tag, name, color in CONDS:
        df = dfs[tag]
        mean = df.groupby("t")["prompt_tokens"].mean()
        ax.plot(mean.index, _smooth(mean.to_numpy()), color=color, lw=1.3,
                label=COND_LABEL[tag])
    ax.set_xlabel("step")
    ax.set_ylabel("prompt tokens\n(25-step mean)")
    ax.set_xlim(0, 383)
    ax = axes[1, 1]
    for tag, name, color in CONDS:
        df = dfs[tag]
        mean = df.groupby("t")["seconds"].mean()
        ax.plot(mean.index, _smooth(mean.to_numpy()), color=color, lw=1.3,
                label=COND_LABEL[tag])
    ax.set_xlabel("step")
    ax.set_ylabel("wall seconds / step\n(25-step mean)")
    ax.set_xlim(0, 383)
    fig.savefig(outdir / "fig5_cost.png")
    fig.savefig(outdir / "fig5_cost.pdf")
    plt.close(fig)


def fig_motion(dfs, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9))
    ax = axes[0]
    for tag, name, color in CONDS:
        df = dfs[tag]
        xs, ys = _bin_rate(df, "blocked", 32)
        ax.plot(xs, ys * 100, color=color, lw=1.4, marker="o", ms=2.5,
                label=COND_LABEL[tag])
    ax.set_xlabel("step")
    ax.set_ylabel("blocked FORWARD share (%)")
    ax.set_ylim(0, 100)
    ax.grid(color="#EEEEEE", lw=0.4)
    ax.legend(frameon=False)
    ax = axes[1]
    for tag, name, color in CONDS:
        df = dfs[tag].copy()
        df["bin"] = (df["t"] // 32) * 32
        tr = df.groupby("bin")["moved"].sum()
        ax.plot(tr.index + 15.5, tr.to_numpy(), color=color, lw=1.4, marker="o",
                ms=2.5, label=COND_LABEL[tag])
    ax.set_xlabel("step")
    ax.set_ylabel("translation per 32 steps (m)")
    ax.grid(color="#EEEEEE", lw=0.4)
    ax.legend(frameon=False)
    ax = axes[2]
    width = 0.26
    for i, (tag, name, color) in enumerate(CONDS):
        df = dfs[tag]
        nxt = df.groupby("ep")["act"].shift(-1)
        blocked = df["blocked"]
        vals = [nxt[blocked].eq("FORWARD").mean(), nxt[blocked].ne("FORWARD").mean()]
        xs = np.arange(2) + (i - 1) * width
        ax.bar(xs, np.array(vals) * 100, width=width * 0.95, color=color,
               alpha=0.85, label=COND_LABEL[tag])
        trunc = df.groupby("ep")["hit"].shift(-1)[blocked].mean()
        ax.text(xs.mean(), 104, f"{trunc*100:.0f}%", ha="center", va="bottom",
                fontsize=5.5, color=color)
    ax.set_xticks(range(2))
    ax.set_xticklabels(["repeat F", "turn"])
    ax.set_xlabel("action after a blocked FORWARD")
    ax.set_ylabel("share of blocked FORWARD steps (%)")
    ax.set_ylim(0, 118)
    ax.text(0.02, 0.96, "labels: next-reply truncation", transform=ax.transAxes,
            fontsize=5.5, va="top", color="#374151")
    ax.legend(frameon=False, loc="center right", fontsize=6)
    fig.savefig(outdir / "fig6_motion.png")
    fig.savefig(outdir / "fig6_motion.pdf")
    plt.close(fig)


def fig_memory(dfs, mem, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.9, 2.8))
    df = dfs["text"]
    ax = axes[0]
    for ep, g in df.groupby("ep"):
        ax.step(g["t"], g["memver"], where="post", lw=0.9, alpha=0.8,
                label=f"ep{ep}")
        w = g[g["mem_new"]]
        ax.scatter(w["t"], w["memver"], s=6, color="#2563EB", zorder=3)
    ax.set_xlabel("step")
    ax.set_ylabel("memory version")
    ax.set_xlim(0, 383)
    ax.legend(frameon=False, ncol=2, fontsize=6)
    ax = axes[1]
    for tag, name, color in CONDS:
        g = dfs[tag][dfs[tag]["ep"] == 0]
        ax.plot(g["t"], g["prompt_tokens"], color=color, lw=0.8, alpha=0.9,
                label=f"{COND_LABEL[tag]} ep0")
    g = df[df["ep"] == 0]
    for t in g.loc[g["mem_new"], "t"]:
        ax.axvline(t, color="#93C5FD", lw=0.4, alpha=0.6)
    ax.set_xlabel("step")
    ax.set_ylabel("prompt tokens (ep0, raw)")
    ax.set_xlim(0, 383)
    ax.legend(frameon=False, fontsize=6)
    ax = axes[2]
    s = mem["row"]
    for ep, g in s.groupby("ep"):
        ax.scatter(g["t"], g["output_tokens"], s=9, alpha=0.8, label=f"ep{ep}")
    ax.axhline(s["output_tokens"].mean(), color="#111827", lw=0.8, ls="--")
    ax.set_xlabel("step")
    ax.set_ylabel("summary output tokens")
    ax.legend(frameon=False, ncol=2, fontsize=6)
    fig.savefig(outdir / "fig7_memory.png")
    fig.savefig(outdir / "fig7_memory.pdf")
    plt.close(fig)


def fig_transitions(dfs, outdir: Path) -> None:
    acts = ["FORWARD", "LEFT", "RIGHT"]
    fig, axes = plt.subplots(1, len(CONDS), figsize=(3.1 * len(CONDS), 2.9))
    if len(CONDS) == 1:
        axes = np.array([axes])
    im = None
    for ax, (tag, name, color) in zip(axes, CONDS):
        df = dfs[tag]
        df = df[df["valid"]]
        mat = pd.DataFrame(0, index=acts, columns=acts, dtype=float)
        for _, g in df.groupby("ep"):
            seq = g["act"].tolist()
            for a, b in zip(seq[:-1], seq[1:]):
                mat.loc[a, b] += 1
        frac = mat.div(mat.sum(axis=1), axis=0).fillna(0)
        im = ax.imshow(frac.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels([a[0] for a in acts])
        ax.set_yticklabels([a[0] for a in acts])
        ax.set_xlabel("next action (valid steps)")
        ax.set_title(COND_LABEL[tag])
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{frac.iloc[i, j]*100:.0f}", ha="center", va="center",
                        fontsize=7, color="white" if frac.iloc[i, j] > 0.6 else "#111827")
    axes[0].set_ylabel("current action (valid steps)")
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="row share")
    fig.savefig(outdir / "fig8_transitions.png")
    fig.savefig(outdir / "fig8_transitions.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/r4_fine")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    data_root = Path(args.data)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    dfs = {tag: load_condition(data_root, tag) for tag, _, _ in CONDS}
    metrics = {tag: summarize(dfs[tag], tag, name) for tag, name, _ in CONDS}
    mem = summarize_memory(data_root, "text")
    mem_public = {k: v for k, v in mem.items() if k != "row"}
    metrics["text"]["memory"] = mem_public
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))

    fig_trajectories(dfs, outdir)
    fig_exploration(dfs, outdir)
    fig_actions(dfs, outdir)
    fig_truncation(dfs, outdir)
    fig_cost(dfs, outdir)
    fig_motion(dfs, outdir)
    fig_memory(dfs, mem, outdir)
    fig_transitions(dfs, outdir)
    print(f"metrics -> {outdir / 'metrics.json'}")
    for f in sorted(outdir.glob("fig*")):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
