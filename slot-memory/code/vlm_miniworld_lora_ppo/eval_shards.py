"""Shard a held-out manifest over single-process evals, then merge the reports.

``evaluate_summary_ppo`` refuses ``WORLD_SIZE>1`` and drives one environment, so a
384-episode confirmation manifest would run sequentially for ~30 h. Sharding is
done here, outside that function: each shard is a disjoint interleaved slice of
the same manifest (so every shard spans the same distance bins and repeat slots),
each shard runs on its own card, and the merge re-checks coverage against the
parent manifest before publishing a combined summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SHARD_FIELDS = ("shard_index", "episodes_completed", "episodes_rejected",
                "success_rate", "discovery_rate", "mean_steps", "wall_seconds")


def shard_manifest(manifest_path, target_dir, count: int) -> list[Path]:
    payload = json.loads(Path(manifest_path).read_text())
    episodes = payload["episodes"]
    if count < 1 or count > len(episodes):
        raise ValueError(f"shard count {count} outside 1..{len(episodes)}")
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        shard = dict(payload)
        shard["episodes"] = episodes[index::count]
        shard["shard_index"] = index
        shard["shard_count"] = count
        shard["parent_manifest"] = str(Path(manifest_path).resolve())
        path = target / f"shard-{index}.json"
        path.write_text(json.dumps(shard, ensure_ascii=False))
        paths.append(path)
    return paths


def merge_shards(out_dir, count: int, greedy: bool = False,
                 parent_manifest=None) -> dict:
    out = Path(out_dir)
    shards, episodes, missing = [], [], []
    for index in range(count):
        root = out / f"shard-{index}"
        summary = root / "summary.json"
        if not summary.is_file():
            missing.append(index)
            continue
        report = json.loads(summary.read_text())
        report["shard_index"] = index
        shards.append(report)
        rows = [json.loads(line) for line in
                (root / "episodes.jsonl").read_text().splitlines() if line.strip()]
        episodes.extend(rows)
    if missing:
        (out / "merge_failure.json").write_text(
            json.dumps({"missing_shards": missing}, indent=2))
        raise RuntimeError(f"shards without summary.json: {missing}")
    ids = [int(e["task_id"]) for e in episodes]
    if len(ids) != len(set(ids)):
        raise RuntimeError("merged shards contain duplicate task_id")
    if parent_manifest is not None:
        parent = json.loads(Path(parent_manifest).read_text())
        expected = {int(e["task_id"]) for e in parent["episodes"]}
        if set(ids) != expected:
            raise RuntimeError(
                f"merged coverage differs from parent manifest: "
                f"missing={sorted(expected - set(ids))[:8]} "
                f"extra={sorted(set(ids) - expected)[:8]}")
    complete = [e for e in episodes if e.get("status") == "complete"]
    rejected = [e for e in episodes if e.get("status") != "complete"]
    successes = sum(int(e["success"]) for e in complete)
    discoveries = sum(int(bool(e.get("discovered"))) for e in complete)
    steps = sum(int(e["steps"]) for e in complete)
    merged = {
        "status": "complete", "shards": count, "greedy": bool(greedy),
        "episodes_requested": len(episodes), "episodes_completed": len(complete),
        "episodes_rejected": len(rejected),
        "success_rate": successes / len(complete) if complete else 0.0,
        "successes": successes,
        "discovery_rate": discoveries / len(complete) if complete else 0.0,
        "mean_steps": steps / len(complete) if complete else 0.0,
        "total_steps": steps,
        "termination_counts": {t: sum(1 for e in complete if e.get("termination") == t)
                               for t in sorted({e.get("termination") for e in complete})},
        "writer_calls": sum(s.get("writer_calls", 0) for s in shards),
        "shard_wall_seconds_max": max(s.get("wall_seconds", 0.0) for s in shards),
        "shard_wall_seconds_sum": sum(s.get("wall_seconds", 0.0) for s in shards),
        "checkpoint": shards[0].get("checkpoint"),
        "memory_mode": shards[0].get("memory_mode"),
        "writer_checkpoint_sha256": shards[0].get("writer_checkpoint_sha256"),
        "per_shard": [{k: s.get(k) for k in SHARD_FIELDS} for s in shards],
        "caveat": ("held-out test-split manifest; actor sampled at T=1.0 unless greedy; "
                   "writer greedy; single seed per episode; shards are independent "
                   "single-process evaluations of one checkpoint"),
    }
    (out / "episodes.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes))
    (out / "summary.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    return merged


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    shard = sub.add_parser("shard")
    shard.add_argument("--manifest", required=True)
    shard.add_argument("--target", required=True)
    shard.add_argument("--count", type=int, required=True)
    merge = sub.add_parser("merge")
    merge.add_argument("--out", required=True)
    merge.add_argument("--count", type=int, required=True)
    merge.add_argument("--parent-manifest", default=None)
    merge.add_argument("--greedy", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "shard":
        for path in shard_manifest(args.manifest, args.target, args.count):
            payload = json.loads(path.read_text())
            print(f"{path.name}: {len(payload['episodes'])} episodes")
        return 0
    merged = merge_shards(args.out, args.count, args.greedy, args.parent_manifest)
    print(json.dumps(merged, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())