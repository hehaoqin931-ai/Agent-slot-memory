"""Build fixed MiniWorld train/confirmation manifests without model access."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import DataConfig, EnvConfig
from .data import task_split
from .maze import MazeGeometry
from .summary_ppo import load_exclusion_pairs
from .experiment_contract import environment_contract


def build_confirmation_manifest(env_cfg: EnvConfig, data_cfg: DataConfig,
                                exclusions: list, pairs_per_bin: int = 32,
                                repeats: int = 3, seed: int = 20261130,
                                valid_heading=None) -> dict:
    geometry = MazeGeometry(env_cfg)
    excluded = {(tuple(a), tuple(b)) for a, b in exclusions}
    candidates = [pair for pair in task_split(geometry, data_cfg)["test"]
                  if (tuple(pair[0]), tuple(pair[1])) not in excluded]
    if len(candidates) < pairs_per_bin * 4:
        raise ValueError(f"only {len(candidates)} unseen confirmation pairs; need "
                         f"{pairs_per_bin * 4}; do not duplicate pairs")
    buckets = [[] for _ in range(4)]
    for pair in candidates:
        distance = geometry.bfs_distance(tuple(pair[0]), tuple(pair[1]))
        bucket = min(3, max(0, (distance - 1) // 4))
        buckets[bucket].append((distance, pair))
    rng = np.random.default_rng(seed)
    selected = []
    for bucket_id, bucket in enumerate(buckets):
        indices = rng.permutation(len(bucket))
        bucket_selected = []
        for raw_index in indices:
            distance, pair = bucket[int(raw_index)]
            heading_index = ((len(selected) + len(bucket_selected)) * 5) % env_cfg.scan_turns
            if valid_heading is not None:
                headings = [(heading_index + offset) % env_cfg.scan_turns
                            for offset in range(env_cfg.scan_turns)]
                heading_index = next((h for h in headings
                                      if valid_heading(pair, h)), None)
                if heading_index is None:
                    continue
            bucket_selected.append((bucket_id, distance, pair, heading_index))
            if len(bucket_selected) == pairs_per_bin:
                break
        if len(bucket_selected) < pairs_per_bin:
            raise ValueError(f"distance stratum {bucket_id} has only "
                             f"{len(bucket_selected)} valid pairs")
        selected.extend(bucket_selected)
    selected.sort(key=lambda item: (item[0], item[1], item[2]))
    episodes = []
    for index, (bucket, distance, pair, heading_index) in enumerate(selected):
        # One orientation per scan step of the discrete action set.
        heading = float(np.deg2rad(env_cfg.turn_step_deg) * heading_index)
        for repeat in range(repeats):
            task_id = index * repeats + repeat
            episodes.append({"task_id": task_id, "start": list(pair[0]),
                             "goal": list(pair[1]), "heading": heading,
                             "seed": int(seed * 100 + task_id + 1),
                             "repeat": repeat, "distance_bin": bucket,
                             "graph_distance": distance})
    return {"layout_sha256": geometry.layout_sha256,
            "environment_contract": environment_contract(env_cfg),
            "data_split_seed": data_cfg.seed,
            "manifest_seed": seed,
            "source_split": "test",
            "exclusion_pair_count": len(excluded),
            "unique_confirmation_pairs": len(selected),
            "repeats_per_pair": repeats,
            "heading_validation": ("MiniWorld reset-tested" if valid_heading else
                                   "not run; evaluate rejected placements before confirmation"),
            "distance_bins": ["1-4", "5-8", "9-12", "13+"],
            "episodes": episodes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default=str(Path(__file__).parent /
        "configs" / "miniworld_summary_actor_ppo.json"))
    parser.add_argument("--exclude", default=str(
        Path(__file__).parent / "data" / "previous_eval_pairs.json"))
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--skip-env-validation", action="store_true")
    args = parser.parse_args(argv)
    payload = json.loads(Path(args.config).read_text())
    env_cfg = EnvConfig(**payload.get("env", {}))
    data_cfg = DataConfig(**payload.get("data", {}))
    validator = None
    env = None
    if not args.skip_env_validation:
        from .env import make_env
        env = make_env(env_cfg)
        def validator(pair, heading_index):
            try:
                env.reset(seed=args.seed,
                          options={"start": tuple(pair[0]), "goal": tuple(pair[1]),
                                   "heading": float(np.deg2rad(env_cfg.turn_step_deg * heading_index))})
                return True
            except ValueError as exc:
                if "placement rejected" in str(exc):
                    return False
                raise
    manifest = build_confirmation_manifest(env_cfg, data_cfg,
                                           load_exclusion_pairs(args.exclude), seed=args.seed,
                                           valid_heading=validator)
    if env is not None:
        env.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"out": str(out.resolve()),
                      "unique_pairs": manifest["unique_confirmation_pairs"],
                      "episodes": len(manifest["episodes"]),
                      "layout_sha256": manifest["layout_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
