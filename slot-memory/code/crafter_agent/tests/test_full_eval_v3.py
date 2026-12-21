import asyncio
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
from textwrap import dedent

import pytest

from crafter_agent.full_eval_v3 import aggregate, run_worker, select_tasks


def make_args(tmp_path, **overrides):
    values = dict(
        config=[], output=tmp_path / "out", seeds=[100, 101],
        arms=["none", "slot_memory"], pretrain_episodes=2, eval_episodes=1, steps=2,
        workers=2, base_url=None, summary_base_url=None, embedder="lexical-hash-v1",
        mode=None, thinking=None, update_memory_during_eval=None, mock=True, smoke=True,
        task_shard_index=0, task_shard_count=1, local_shard_index=0, local_shard_count=1,
        task_timeout_s=0.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_select_tasks_partitions_all_tasks():
    arms, seeds = ["none", "slot_memory", "mem0"], [100, 101, 102]
    all_tasks = {(arm, seed) for arm in arms for seed in seeds}
    remote_parts = [select_tasks(arms, seeds, task_shard_index=index, task_shard_count=2)
                    for index in range(2)]
    assert set(remote_parts[0]) | set(remote_parts[1]) == all_tasks
    assert not (set(remote_parts[0]) & set(remote_parts[1]))
    local_parts = [select_tasks(arms, seeds, local_shard_index=index, local_shard_count=3)
                   for index in range(3)]
    assert set(local_parts[0]) | set(local_parts[1]) | set(local_parts[2]) == all_tasks
    assert sum(len(part) for part in local_parts) == len(all_tasks)


def test_full_eval_worker_phases_curve_and_frozen_eval(tmp_path, monkeypatch):
    monkeypatch.delenv("PRIMUS_SAVE_CHECKPOINT_DIR", raising=False)
    args = make_args(tmp_path)
    assert asyncio.run(run_worker(args)) is True

    for arm in ("none", "slot_memory"):
        for seed in (100, 101):
            task_dir = args.output / "streams" / arm / f"seed-{seed}"
            summary = json.loads((task_dir / "summary.json").read_text())
            assert summary["arm"] == arm and summary["seed"] == seed
            assert summary["pretrain_episodes"] == 2 and summary["eval_episodes"] == 1
            episodes = summary["episodes"]
            assert [(ep["phase"], ep["episode_in_phase"]) for ep in episodes] == [
                ("pretrain", 0), ("pretrain", 1), ("eval", 0)]
            assert [ep["memory_updated"] for ep in episodes] == [True, True, False]
            assert all("total_reward" in ep and "mean_reward" in ep for ep in episodes)
            assert episodes[-1]["memory"] == {"frozen": True}
            if arm == "slot_memory":
                assert episodes[0]["memory"]["optimizer_steps"] > 0
                assert episodes[1]["memory"]["optimizer_steps"] >= episodes[0]["memory"]["optimizer_steps"]
                assert episodes[1]["memory"]["observed_edges"] > episodes[0]["memory"]["observed_edges"]
            curve_lines = (task_dir / "learning_curve.jsonl").read_text().strip().splitlines()
            assert len(curve_lines) == 3
            rows = [json.loads(line) for line in curve_lines]
            assert [row["phase"] for row in rows] == ["pretrain", "pretrain", "eval"]
            assert [row["memory_updated"] for row in rows] == [True, True, False]


def test_full_eval_aggregate_merges_shards_and_reports_distribution(tmp_path, monkeypatch):
    monkeypatch.delenv("PRIMUS_SAVE_CHECKPOINT_DIR", raising=False)
    root0, root1 = tmp_path / "job0", tmp_path / "job1"
    assert asyncio.run(run_worker(make_args(tmp_path, output=root0, task_shard_index=0, task_shard_count=2)))
    assert asyncio.run(run_worker(make_args(tmp_path, output=root1, task_shard_index=1, task_shard_count=2)))
    assert len(list((root0 / "streams").glob("*/seed-*/summary.json"))) == 2
    assert len(list((root1 / "streams").glob("*/seed-*/summary.json"))) == 2

    output = tmp_path / "aggregate"
    result = aggregate([root0, root1], output, expected_seeds=[100, 101],
                       expected_arms=["none", "slot_memory"])
    assert result["missing_tasks"] == []
    assert set(result["by_arm"]) == {"none", "slot_memory"}
    curve = list(csv.DictReader((output / "learning_curve.csv").open()))
    assert len(curve) == 2 * 2 * 3
    aggregate_rows = list(csv.DictReader((output / "learning_curve_aggregate.csv").open()))
    pretrain_rows = [row for row in aggregate_rows if row["phase"] == "pretrain"]
    assert len(pretrain_rows) == 2 * 2
    assert all(int(row["n_seeds"]) == 2 for row in pretrain_rows)
    eval_rows = list(csv.DictReader((output / "eval_by_seed.csv").open()))
    assert len(eval_rows) == 4
    distribution = json.loads((output / "full_eval_summary.json").read_text())
    for arm in ("none", "slot_memory"):
        entry = distribution["by_arm"][arm]
        assert len(entry["pretrain_learning_curve"]["unlocked_count"]["episode"]) == 2
        assert entry["eval"]["distribution"]["survival_steps"]["n"] == 2
        assert entry["eval"]["distribution"]["crafter_score"]["ci_low"] <= \
            entry["eval"]["distribution"]["crafter_score"]["mean"] <= \
            entry["eval"]["distribution"]["crafter_score"]["ci_high"]
    assert "paired_vs_none" in distribution["by_arm"]["slot_memory"]

    partial = aggregate([root0], tmp_path / "partial", expected_seeds=[100, 101],
                        expected_arms=["none", "slot_memory"])
    assert len(partial["missing_tasks"]) == 2


TIMEOUT = """\
import subprocess
import sys

assert sys.argv[1] == "--kill-after=10s"
try:
    sys.exit(subprocess.run(sys.argv[3:], timeout=int(sys.argv[2])).returncode)
except subprocess.TimeoutExpired:
    sys.exit(124)
"""


def _executable(path, text):
    path.write_text(text, encoding="utf-8")
    path.chmod(0o700)


def test_full_eval_launcher_local_mock_with_two_local_shards(tmp_path):
    root = Path(__file__).resolve().parents[2]
    bin_path = tmp_path / "bin"
    bin_path.mkdir()
    _executable(bin_path / "timeout", "#!" + sys.executable + "\n" + dedent(TIMEOUT))
    pythonpath = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item]
    local_deps = Path("/tmp/v3_local_deps")
    if local_deps.is_dir() and str(local_deps) not in pythonpath:
        pythonpath.insert(0, str(local_deps))
    env = {
        **os.environ,
        "PATH": os.pathsep.join((str(bin_path), str(Path(sys.executable).parent), os.environ["PATH"])),
        "PYTHONPATH": os.pathsep.join(pythonpath),
        "LOGURU_LEVEL": "ERROR",
        "PRIMUS_SAVE_CHECKPOINT_DIR": str(tmp_path / "save"),
        "CA_RUN_STAMP": "fixture", "CA_LOCAL_MOCK": "1",
        "CA_SEEDS": "100", "CA_ARMS": "none slot_memory",
        "CA_PRETRAIN_EPISODES": "1", "CA_EVAL_EPISODES": "1", "CA_STEPS": "2",
        "CA_WORKERS_PER_GPU": "1", "CA_GPU_IDS": "0 1",
        "CA_INSTALL_DEPS": "0", "CA_PREFLIGHT_TIMEOUT_S": "60",
        "CA_TIMEOUT_COMMAND": str(bin_path / "timeout"),
    }
    env.pop("SUMMARY_VLM_BASE_URL", None)
    env.pop("SUMMARY_VLM_MODEL", None)
    result = subprocess.run(
        ["bash", str(root / "crafter_agent/launch_full_eval_v3_primus.sh")],
        cwd=root, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    run = tmp_path / "save/crafter_full_eval_v3/fixture"
    assert (run / "worker_gpu0.exit").read_text().strip() == "0"
    assert (run / "worker_gpu1.exit").read_text().strip() == "0"
    assert "CA_FULL_EVAL_AGGREGATE" in result.stdout
    assert "CA_FULL_EVAL_SUMMARY" in result.stdout
    assert "CA_FULL_EVAL_CURVE arm=none" in result.stdout
    summary = json.loads((run / "aggregate/full_eval_summary.json").read_text())
    assert summary["missing_tasks"] == []
    assert summary["expected"]["seeds"] == [100]
    assert set(summary["by_arm"]) == {"none", "slot_memory"}
    assert len(list((run / "streams").glob("*/seed-100/summary.json"))) == 2
