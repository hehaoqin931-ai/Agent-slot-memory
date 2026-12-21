"""Real two-process CPU checks of learner/serving communicator isolation."""
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vlm_miniworld_lora_ppo import summary_ppo as ppo


def _communication_worker(rank, rendezvous, output):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    cfg = ppo.SummaryPPOConfig(learner_collective_seconds=30, diag_barrier_seconds=30)
    device = torch.device("cpu")
    log = ppo.StageLog(Path(output) / f"rank-{rank}.jsonl", rank)
    diag = ppo._diagnostic_group(2, 30)
    ppo._init_learner_group(device, cfg, log)
    # All ranks create groups in the same order; serving does rank-local work
    # with different request counts, without touching learner collectives.
    serving = [dist.new_group([i], backend="gloo") for i in range(2)]
    parameter = torch.nn.Parameter(torch.tensor([float(rank + 1)]))
    policy = SimpleNamespace(trainable_parameters=lambda: [parameter])
    ppo._sync_trainable(policy)
    assert parameter.item() == 1
    try:
        for update in range(3):
            for _ in range(rank * 4 + update):
                dist.all_reduce(torch.ones(1), group=serving[rank])
            result = ppo._learner_communication_probe(device, diag, cfg, log,
                                                      "after_serving", update)
            assert result["scalar_sum"] == 3
            mean, std, count = ppo.global_advantage_stats([rank + 1.] * (rank + 1), device)
            assert count == 3 and mean == pytest.approx(5 / 3)
            assert std == pytest.approx((2 / 9) ** .5)
            # A rank with no local gradient still participates and receives
            # exactly the average gradient, as in uneven writer minibatches.
            parameter.grad = torch.tensor([2.]) if rank == 0 else None
            ppo._sync_gradients(policy)
            assert parameter.grad.item() == 1
    finally:
        log.close()
        dist.destroy_process_group(ppo._LEARNER_GROUP)
        ppo._LEARNER_GROUP = None
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_ranks_keep_learner_collectives_aligned_after_unequal_serving(tmp_path):
    mp.spawn(_communication_worker,
             args=(f"file://{tmp_path / 'rendezvous'}", str(tmp_path)),
             nprocs=2, join=True)
    for rank in range(2):
        rows = [json.loads(line) for line in (tmp_path / f"rank-{rank}.jsonl").read_text().splitlines()]
        assert sum(row["stage"] == "learner_communication_pass" for row in rows) == 3


def test_all_training_reductions_use_the_learner_group(monkeypatch):
    group = object()
    calls = []
    monkeypatch.setattr(ppo, "_LEARNER_GROUP", group)
    monkeypatch.setattr(ppo, "_world", lambda: 2)
    monkeypatch.setattr(ppo.dist, "all_reduce", lambda t, **kw: calls.append(kw))
    monkeypatch.setattr(ppo.dist, "broadcast", lambda t, **kw: calls.append(kw))
    parameter = torch.nn.Parameter(torch.ones(1))
    policy = SimpleNamespace(trainable_parameters=lambda: [parameter])
    ppo._allreduce(torch.ones(1))
    ppo.global_advantage_stats([1.], "cpu")
    ppo._sync_trainable(policy)
    ppo._sync_gradients(policy)
    assert len(calls) == 4 and all(call["group"] is group for call in calls)


def test_distributed_probe_cannot_silently_skip_a_missing_group(monkeypatch, tmp_path):
    monkeypatch.setattr(ppo, "_world", lambda: 2)
    monkeypatch.setattr(ppo, "_LEARNER_GROUP", None)
    log = ppo.StageLog(tmp_path / "stages.jsonl", 0)
    try:
        with pytest.raises(RuntimeError, match="requires isolated and diagnostic groups"):
            ppo._learner_communication_probe(torch.device("cpu"), None,
                                             ppo.SummaryPPOConfig(), log, "before_rollout")
    finally:
        log.close()


@pytest.mark.parametrize("deadline", [0, -1, float("inf"), float("nan")])
def test_invalid_collective_deadline_rejected(deadline):
    with pytest.raises(ValueError, match="learner collective deadline"):
        ppo.SummaryPPOConfig(learner_collective_seconds=deadline).validate(1)


def test_probe_deadline_restored_even_on_failure(tmp_path):
    log = ppo.StageLog(tmp_path / "stages.jsonl", 0, deadline_seconds=3600)
    try:
        with pytest.raises(RuntimeError):
            with log.stage("learner_cuda_quiesce", deadline_seconds=30):
                assert log.deadline == 30
                raise RuntimeError("device stall")
        assert log.deadline == 3600
    finally:
        log.close()
