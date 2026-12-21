"""Behavioural tests for the Primus launcher's multi-node arithmetic.

The launcher is shell, so these extract the real blocks and run them under bash
rather than matching text: a wrong PER_NODE or a missing MASTER_ADDR guard only
shows up on a 2-node job, which is expensive to discover on hardware.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "run_summary_ppo_primus.sh"


def _block(start: str, stop: str) -> str:
    text = LAUNCHER.read_text()
    begin = text.index(start)
    end = text.index(stop, begin)
    return text[begin:end]


def _run(block: str, env: dict, echo: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", block + "\n" + echo],
                          capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", **env})


def test_launcher_is_valid_shell():
    done = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("gpus,nnodes,per_node", [(16, 2, 8), (8, 1, 8), (4, 1, 4), (8, 2, 4)])
def test_per_node_splits_the_total_across_nodes(gpus, nnodes, per_node):
    block = _block('NNODES="${NNODES:-1}"', 'mkdir -p "$OUT"')
    done = _run(block, {"GPUS": str(gpus), "NNODES": str(nnodes)}, 'echo "$PER_NODE"')
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str(per_node)


def test_indivisible_topology_is_rejected_before_any_gpu_work():
    block = _block('NNODES="${NNODES:-1}"', 'mkdir -p "$OUT"')
    done = _run(block, {"GPUS": "16", "NNODES": "3"}, 'echo "$PER_NODE"')
    assert done.returncode == 2
    assert "not divisible" in done.stdout


@pytest.mark.parametrize("env,expected", [({"RANK": "1"}, "1"), ({"ROLE_RANK": "1"}, "1"), ({}, "0")])
def test_node_rank_follows_the_platform_injection(env, expected):
    block = _block('NNODES="${NNODES:-1}"', 'mkdir -p "$OUT"')
    done = _run(block, {"GPUS": "16", "NNODES": "2", **env}, 'echo "$NODE_RANK"')
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == expected


def test_single_node_keeps_the_proven_standalone_rendezvous():
    block = _block("RENDEZVOUS=(--standalone", "torchrun ")
    done = _run(block, {"NNODES": "1"}, 'echo "${RENDEZVOUS[@]}"')
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "--standalone --nnodes=1"


def test_multi_node_rendezvous_uses_the_injected_master():
    block = _block("RENDEZVOUS=(--standalone", "torchrun ")
    done = _run(block, {"NNODES": "2", "NODE_RANK": "1", "MASTER_ADDR": "10.0.0.7",
                        "MASTER_PORT": "23456"}, 'echo "${RENDEZVOUS[@]}"')
    assert done.returncode == 0, done.stderr
    tokens = done.stdout.split()
    assert "--nnodes=2" in tokens
    assert "--node_rank=1" in tokens
    assert "--master_addr=10.0.0.7" in tokens
    assert "--master_port=23456" in tokens
    assert "--standalone" not in tokens


def test_multi_node_without_a_master_fails_loudly():
    block = _block("RENDEZVOUS=(--standalone", "torchrun ")
    done = _run(block, {"NNODES": "2"}, 'echo "${RENDEZVOUS[@]}"')
    assert done.returncode != 0
    assert "MASTER_ADDR" in done.stderr


def test_scale_mode_shortens_only_the_step_budget():
    block = _block("EXTRA=()", "run_lifecycle_stage()")
    done = _run(block, {"MODE": "scale", "SUMMARY_PPO_SCALE_STEPS": "262144"},
                'echo "${EXTRA[@]}"')
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["--total-global-steps", "262144"]


def test_smoke_mode_still_overrides_envs_and_rollout():
    block = _block("EXTRA=()", "run_lifecycle_stage()")
    done = _run(block, {"MODE": "smoke"}, 'echo "${EXTRA[@]}"')
    assert done.returncode == 0, done.stderr
    tokens = done.stdout.split()
    assert "--n-envs-per-rank" in tokens
    assert "--rollout-steps" in tokens