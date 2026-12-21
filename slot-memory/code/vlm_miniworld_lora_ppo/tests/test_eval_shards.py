"""Sharding/merge behaviour for the sharded held-out evaluation.

The eval itself is untouched and single-process, so all parallel correctness
lives here: disjoint coverage of the parent manifest, balanced distance bins per
shard, and a merge that refuses to publish a partial or duplicated result.
"""
from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from vlm_miniworld_lora_ppo.eval_shards import merge_shards, shard_manifest

PACKAGE = Path(__file__).resolve().parents[1]
LAUNCHER = PACKAGE / "run_eval_shards_primus.sh"
MANIFEST = PACKAGE / "data" / "miniworld_junction_summary_ppo_confirmation.json"


def _write_shard(out: Path, index: int, episodes: list[dict], wall: float = 10.0) -> None:
    root = out / f"shard-{index}"
    root.mkdir(parents=True, exist_ok=True)
    complete = [e for e in episodes if e.get("status") == "complete"]
    successes = sum(int(e["success"]) for e in complete)
    steps = sum(int(e["steps"]) for e in complete)
    report = {"status": "complete", "episodes_completed": len(complete),
              "episodes_rejected": len(episodes) - len(complete),
              "success_rate": successes / len(complete) if complete else 0.0,
              "discovery_rate": 0.5, "mean_steps": steps / len(complete) if complete else 0.0,
              "writer_calls": 7, "wall_seconds": wall, "checkpoint": "/ckpt.pt",
              "memory_mode": "frozen_summary", "writer_checkpoint_sha256": "abc"}
    (root / "summary.json").write_text(json.dumps(report))
    (root / "episodes.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in episodes))


def _episode(task_id: int, success: bool, steps: int = 10) -> dict:
    return {"task_id": task_id, "status": "complete", "success": success,
            "discovered": True, "steps": steps,
            "termination": "success" if success else "time_limit"}


def test_real_manifest_shards_are_disjoint_and_cover_every_episode(tmp_path):
    parent = json.loads(MANIFEST.read_text())
    paths = shard_manifest(MANIFEST, tmp_path / "shards", 8)
    assert len(paths) == 8
    seen, sizes = [], []
    for path in paths:
        shard = json.loads(path.read_text())
        sizes.append(len(shard["episodes"]))
        seen.extend(int(e["task_id"]) for e in shard["episodes"])
        assert shard["environment_contract"] == parent["environment_contract"]
        assert shard["layout_sha256"] == parent["layout_sha256"]
    assert sizes == [48] * 8
    assert len(seen) == len(set(seen)) == len(parent["episodes"])
    assert set(seen) == {int(e["task_id"]) for e in parent["episodes"]}


def test_interleaving_keeps_distance_bins_balanced_across_shards(tmp_path):
    parent = json.loads(MANIFEST.read_text())
    bins = Counter(e.get("distance_bin") for e in parent["episodes"])
    paths = shard_manifest(MANIFEST, tmp_path / "shards", 8)
    for path in paths:
        shard = json.loads(path.read_text())
        local = Counter(e.get("distance_bin") for e in shard["episodes"])
        for name, total in bins.items():
            assert abs(local[name] - total / 8) <= 1


def test_shard_count_outside_range_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        shard_manifest(MANIFEST, tmp_path / "shards", 0)
    with pytest.raises(ValueError):
        shard_manifest(MANIFEST, tmp_path / "shards", 10_000)


def test_merge_recomputes_rates_from_episodes_not_shard_reports(tmp_path):
    _write_shard(tmp_path, 0, [_episode(1, True, 20), _episode(2, False, 100)], wall=30.0)
    _write_shard(tmp_path, 1, [_episode(3, False, 40), _episode(4, True, 60)], wall=50.0)
    merged = merge_shards(tmp_path, 2)
    assert merged["episodes_completed"] == 4
    assert merged["successes"] == 2
    assert merged["success_rate"] == 0.5
    assert merged["total_steps"] == 220
    assert merged["mean_steps"] == 55.0
    assert merged["termination_counts"] == {"success": 2, "time_limit": 2}
    assert merged["writer_calls"] == 14
    assert merged["shard_wall_seconds_max"] == 50.0
    assert merged["shard_wall_seconds_sum"] == 80.0
    assert json.loads((tmp_path / "summary.json").read_text())["success_rate"] == 0.5
    assert len((tmp_path / "episodes.jsonl").read_text().splitlines()) == 4


def test_merge_counts_rejected_placements_without_inflating_the_rate(tmp_path):
    _write_shard(tmp_path, 0, [_episode(1, True), {"task_id": 2, "status": "rejected"}])
    merged = merge_shards(tmp_path, 1)
    assert merged["episodes_requested"] == 2
    assert merged["episodes_completed"] == 1
    assert merged["episodes_rejected"] == 1
    assert merged["success_rate"] == 1.0


def test_merge_refuses_a_missing_shard_and_records_which(tmp_path):
    _write_shard(tmp_path, 0, [_episode(1, True)])
    with pytest.raises(RuntimeError, match="without summary.json"):
        merge_shards(tmp_path, 2)
    assert json.loads((tmp_path / "merge_failure.json").read_text())["missing_shards"] == [1]
    assert not (tmp_path / "summary.json").exists()


def test_merge_refuses_duplicate_task_ids(tmp_path):
    _write_shard(tmp_path, 0, [_episode(1, True)])
    _write_shard(tmp_path, 1, [_episode(1, False)])
    with pytest.raises(RuntimeError, match="duplicate task_id"):
        merge_shards(tmp_path, 2)


def test_merge_refuses_incomplete_coverage_of_the_parent_manifest(tmp_path):
    parent = tmp_path / "parent.json"
    parent.write_text(json.dumps({"episodes": [{"task_id": 1}, {"task_id": 2}]}))
    _write_shard(tmp_path, 0, [_episode(1, True)])
    with pytest.raises(RuntimeError, match="coverage differs"):
        merge_shards(tmp_path, 1, parent_manifest=parent)


def test_launcher_is_valid_shell():
    done = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_every_shard_gets_an_explicit_single_rank_environment():
    text = LAUNCHER.read_text()
    assert 'env CUDA_VISIBLE_DEVICES="$i" WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1' in text
    assert 'if wait "${PIDS[$i]}"; then' in text
    assert "--parent-manifest \"$MANIFEST\"" in text


def test_greedy_flag_reaches_both_the_eval_and_the_merge():
    text = LAUNCHER.read_text()
    assert 'if [ "$GREEDY" = "1" ]; then GREEDY_FLAG=(--greedy); fi' in text
    assert 'if [ "$GREEDY" = "1" ]; then MERGE_ARGS=(--greedy); fi' in text


def test_checkpoint_bytes_are_hash_gated_before_any_gpu_work():
    text = LAUNCHER.read_text()
    gate = text.index("sha256sum -c -")
    assert gate < text.index("eval_shards shard")
    assert "CHECKPOINT_HASH_MISMATCH" in text