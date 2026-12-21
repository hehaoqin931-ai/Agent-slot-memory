"""Visualise exploration area and trajectories of the r2 structured / none arms.

Reads the per-step audit logs of the r2 long-episode run and draws
  fig_explore_overview.{png,pdf}  full maze + 8 trajectories per arm
  fig_explore_detail.{png,pdf}    2-arm x 8-episode room-level detail with heading arrows
Data are simulator truth (audit.agent_xy / heading_deg); prompts never saw them.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

PKG = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

plt.rcParams.update(
    {
        "font.family": ["Arial", "PingFang SC", "DejaVu Sans"],
        "font.size": 8,
        "axes.linewidth": 0.6,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
    }
)

ARM_TITLE = {"structured": "Structured memory (K=4, fold every 8)", "none": "No memory"}
ARM_ORDER = ["structured", "none"]
EP_COLORS = plt.get_cmap("tab10").colors


def load_pkg_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_config_and_maze():
    pkg = types.ModuleType("r2pkg")
    pkg.__path__ = [str(PKG)]
    sys.modules["r2pkg"] = pkg
    cfg_mod = load_pkg_module("r2pkg.config", PKG / "config.py")
    maze_mod = load_pkg_module("r2pkg.maze", PKG / "maze.py")
    return cfg_mod.EnvConfig(), maze_mod.build_layout


def read_steps(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class MazeDraw:
    def __init__(self, cfg, layout):
        self.cfg = cfg
        self.edges = {tuple(sorted(map(tuple, e))) for e in layout}
        self.pitch = cfg.pitch
        self.size = cfg.room_size

    def rect(self, cell):
        i, j = cell
        x0, z0 = i * self.pitch, j * self.pitch
        return x0, z0, self.size, self.size

    def walls(self):
        segs = []
        R, C, s = self.cfg.rows, self.cfg.cols, self.size
        for j in range(R):
            for i in range(C):
                x0, z0, w, h = self.rect((i, j))
                connected = {
                    "E": (i + 1, j) if i + 1 < C else None,
                    "W": (i - 1, j) if i > 0 else None,
                    "N": (i, j + 1) if j + 1 < R else None,
                    "S": (i, j - 1) if j > 0 else None,
                }
                for side, nb in connected.items():
                    if nb is not None and tuple(sorted(((i, j), nb))) in self.edges:
                        continue
                    if side == "E":
                        segs.append([(x0 + w, z0), (x0 + w, z0 + h)])
                    elif side == "W":
                        segs.append([(x0, z0), (x0, z0 + h)])
                    elif side == "N":
                        segs.append([(x0, z0 + h), (x0 + w, z0 + h)])
                    else:
                        segs.append([(x0, z0), (x0 + w, z0)])
        return segs

    def floors(self):
        return [self.rect((i, j)) for j in range(self.cfg.rows) for i in range(self.cfg.cols)]

    def draw(self, ax, lw=1.0):
        for (x0, z0, w, h) in self.floors():
            ax.add_patch(Rectangle((x0, z0), w, h, facecolor="#f7f7f2", edgecolor="none", zorder=0))
        ax.add_collection(LineCollection(self.walls(), colors="#2b2b2b", linewidths=lw, zorder=3))


def heading_xy(deg):
    r = np.deg2rad(deg)
    return np.cos(r), -np.sin(r)


def episode_arrays(rows, ep):
    E = [r for r in rows if r["episode"] == ep]
    E.sort(key=lambda r: r["step"])
    xy = np.array([r["audit"]["agent_xy"] for r in E], float)
    hd = np.array([r["audit"]["heading_deg"] for r in E], float)
    return E, xy, hd


def coverage_cells(all_xy, cell=0.5):
    keys = {(int(np.floor(x / cell)), int(np.floor(z / cell))) for x, z in all_xy}
    return keys


def fig_overview(arms, maze, res, n_ep, out_stem):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 5.7))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.855, bottom=0.115, wspace=0.05)
    for ax, arm in zip(axes, arms):
        rows = arms[arm]["rows"]
        maze.draw(ax, lw=1.0)
        all_xy = []
        for ep in range(n_ep):
            _, xy, _ = episode_arrays(rows, ep)
            all_xy.append(xy)
            ax.plot(xy[:, 0], xy[:, 1], color=EP_COLORS[ep % 10], lw=0.9, alpha=0.85, zorder=5)
        all_xy = np.concatenate(all_xy)
        keys = coverage_cells(all_xy)
        for (ki, kj) in keys:
            ax.add_patch(
                Rectangle((ki * 0.5, kj * 0.5), 0.5, 0.5, facecolor="#f0a24a", alpha=0.35,
                          edgecolor="none", zorder=1)
            )
        goals = []
        for ep in range(n_ep):
            info = res[arm]["episodes"][ep]
            sx, sz, _, _ = maze.rect(tuple(info["start"]))
            sx, sz = sx + 1.5, sz + 1.5
            gx, gz, _, _ = maze.rect(tuple(info["goal"]))
            gx, gz = gx + 1.5, gz + 1.5
            goals.append((gx, gz))
            ax.plot(sx, sz, "o", ms=8, mfc="white", mec=EP_COLORS[ep % 10], mew=1.4, zorder=6)
            ax.text(sx, sz, str(ep), ha="center", va="center", fontsize=5.2, zorder=7)
        for gx, gz in goals:
            ax.plot(gx, gz, "s", ms=6.5, mfc="#d62728", mec="#7a1616", mew=0.6, zorder=6)
        fine = coverage_cells(all_xy, cell=0.15)
        area = len(fine) * 0.15 ** 2
        free = maze.cfg.rows * maze.cfg.cols * maze.size ** 2
        rooms = len({(r["audit"]["cell"][0], r["audit"]["cell"][1]) for r in rows})
        path = sum(np.linalg.norm(np.diff(episode_arrays(rows, ep)[1], axis=0), axis=1).sum()
                   for ep in range(n_ep))
        lo = -0.6
        hi = maze.cfg.rows * maze.pitch - maze.cfg.gap + 0.6
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.5, 1.055, ARM_TITLE[arm], transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9.5)
        ax.text(0.5, 1.012,
                f"rooms {rooms}/64 · footprint {area:.1f} m² ({100*area/free:.2f}% of 576 m²) "
                f"· path {path:.1f} m",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=7.2, color="#444444")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", ls="none", mfc="white", mec="#555555", mew=1.2, ms=7,
               label="start (number = episode)"),
        Line2D([], [], marker="s", ls="none", mfc="#d62728", mec="#7a1616", ms=6,
               label="episode goal = red box position (one per episode, simulator truth)"),
        Rectangle((0, 0), 1, 1, fc="#f0a24a", alpha=0.4, ec="none", label="explored area (0.5 m cells)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.012), handlelength=1.4, columnspacing=2.2)
    fig.savefig(out_stem.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_detail(arms, maze, res, n_ep, out_stem):
    fig, axes = plt.subplots(2 * 2, 4, figsize=(13.6, 13.2), constrained_layout=True)
    for a_idx, arm in enumerate(arms):
        rows = arms[arm]["rows"]
        for local in range(8):
            ep = local
            r, c = a_idx * 2 + local // 4, local % 4
            ax = axes[r][c]
            info = res[arm]["episodes"][ep]
            x0, z0, w, h = maze.rect(tuple(info["start"]))
            for (fx, fz, fw, fh) in maze.floors():
                if fx + fw < x0 - 1.5 or fx > x0 + w + 1.5 or fz + fh < z0 - 1.5 or fz > z0 + h + 1.5:
                    continue
                ax.add_patch(Rectangle((fx, fz), fw, fh, facecolor="#f7f7f2", edgecolor="none", zorder=0))
            ax.add_collection(LineCollection(maze.walls(), colors="#2b2b2b", linewidths=0.8, zorder=3))
            _, xy, hd = episode_arrays(rows, ep)
            ax.plot(xy[:, 0], xy[:, 1], color="#1f77b4", lw=0.9, alpha=0.9, zorder=4)
            idx = np.linspace(0, len(xy) - 1, 16).astype(int)
            cols = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, len(idx)))
            u, v = heading_xy(hd[idx])
            ax.quiver(xy[idx, 0], xy[idx, 1], u, v, color=cols, angles="xy",
                      scale_units="xy", scale=1 / 0.34, width=0.012, zorder=5)
            ax.plot(xy[0, 0], xy[0, 1], "o", ms=5.5, mfc="white", mec="#1f77b4", mew=1.2, zorder=6)
            xmin = min(x0, xy[:, 0].min())
            xmax = max(x0 + w, xy[:, 0].max())
            zmin = min(z0, xy[:, 1].min())
            zmax = max(z0 + h, xy[:, 1].max())
            span = max(w + 0.6, (xmax - xmin) + 1.0, (zmax - zmin) + 1.0)
            cx, cz = (xmin + xmax) / 2, (zmin + zmax) / 2
            lo_x, lo_z = cx - span / 2, cz - span / 2
            ax.set_xlim(lo_x, lo_x + span)
            ax.set_ylim(lo_z, lo_z + span)
            bar_x, bar_z = lo_x + 0.09 * span, lo_z + 0.08 * span
            ax.plot([bar_x, bar_x + 1.0], [bar_z, bar_z], color="#444444", lw=1.4,
                    solid_capstyle="butt", zorder=8)
            ax.text(bar_x + 0.5, bar_z + 0.03 * span, "1 m", ha="center", va="bottom",
                    fontsize=5.5, color="#444444", zorder=8)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#999999")
                sp.set_linewidth(0.5)
            dx = xy[:, 0].max() - xy[:, 0].min()
            dz = xy[:, 1].max() - xy[:, 1].min()
            tag = "spin" if max(dx, dz) < 0.2 else "move"
            ax.set_title(f"ep{ep} · {tag}", fontsize=8, pad=2.5,
                         color="#444444" if tag == "spin" else "#1f77b4")
        axes[a_idx * 2][0].annotate(
            ARM_TITLE[arm], xy=(-0.16, 0.5), xycoords="axes fraction", rotation=90,
            va="center", ha="center", fontsize=8.5,
        )
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.032, pad=0.02, aspect=55)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["step 0", "step 384"])
    cbar.set_label("heading arrow time (each panel = one start room, 3 m x 3 m)", fontsize=7)
    fig.savefig(out_stem.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/mwm_r2")
    ap.add_argument("--n-ep", type=int, default=8)
    args = ap.parse_args()
    root = Path(args.root)

    cfg, build_layout = load_config_and_maze()
    layout = build_layout(cfg.layout_seed, cfg.rows, cfg.cols)
    maze = MazeDraw(cfg, layout)

    arms, res = {}, {}
    for arm in ARM_ORDER:
        arms[arm] = {"rows": read_steps(root / arm / "steps.jsonl")}
        res[arm] = json.loads((root / arm / "result.json").read_text())
    fig_overview(arms, maze, res, args.n_ep, OUT / "fig_explore_overview")
    fig_detail(arms, maze, res, args.n_ep, OUT / "fig_explore_detail")
    print("wrote", OUT / "fig_explore_overview.png", OUT / "fig_explore_detail.png")


if __name__ == "__main__":
    main()
