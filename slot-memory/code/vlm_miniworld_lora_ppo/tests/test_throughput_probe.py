from types import SimpleNamespace

import torch

from vlm_miniworld_lora_ppo.throughput_probe import (GpuUtilizationSampler,
                                                     _restore_learner_state,
                                                     _snapshot_learner_state,
                                                     batch_shape_report,
                                                     learner_grid,
                                                     pick_learner_setting,
                                                     pick_rollout_setting)


def test_learner_grid_covers_every_pair_once():
    grid = learner_grid((1, 4), (1, 8))
    assert grid == [{"microbatch": 1, "rollout_scoring_microbatch": 1},
                    {"microbatch": 4, "rollout_scoring_microbatch": 1},
                    {"microbatch": 1, "rollout_scoring_microbatch": 8},
                    {"microbatch": 4, "rollout_scoring_microbatch": 8}]


def test_rollout_pick_prefers_throughput_not_raw_speed():
    rows = [{"n_envs_per_rank": 8, "env_steps": 128, "seconds": 20.0,
             "env_steps_per_second": 6.4},
            {"n_envs_per_rank": 64, "env_steps": 1024, "seconds": 100.0,
             "env_steps_per_second": 10.24},
            {"n_envs_per_rank": 32, "env_steps": 0, "seconds": 0.0}]
    assert pick_rollout_setting(rows) == {"n_envs_per_rank": 64,
                                          "env_steps_per_second": 10.24}
    assert pick_rollout_setting([]) is None


def test_learner_pick_ignores_settings_the_guard_rejected():
    rows = [{"microbatch": 16, "rollout_scoring_microbatch": 32, "transitions": 512,
             "seconds": 10.0, "seconds_per_transition": 0.0195, "parity_ok": False},
            {"microbatch": 4, "rollout_scoring_microbatch": 8, "transitions": 512,
             "seconds": 40.0, "seconds_per_transition": 0.0781, "parity_ok": True}]
    assert pick_learner_setting(rows)["microbatch"] == 4
    assert pick_learner_setting([rows[0]]) is None


def test_learner_state_round_trips_every_field_the_stages_overwrite():
    transition = SimpleNamespace(old_logprob=-1.0, old_value=0.5, advantage=None,
                                 returns=None, next_value=None)
    chain = SimpleNamespace(transitions=[transition], end_value=0.25)
    snapshot = _snapshot_learner_state([chain])
    transition.old_logprob, transition.old_value = -9.0, 9.0
    transition.advantage, transition.returns, transition.next_value = 1.0, 2.0, 3.0
    chain.end_value = 99.0
    _restore_learner_state([chain], snapshot)
    assert (transition.old_logprob, transition.old_value) == (-1.0, 0.5)
    assert (transition.advantage, transition.returns, transition.next_value) == (None,) * 3
    assert chain.end_value == 0.25


def test_gpu_sampler_reports_an_idle_phase_as_idle():
    sampler = GpuUtilizationSampler(None)
    assert sampler.summary() == {"samples": 0}
    sampler.samples = [0.0, 0.0, 80.0, 100.0]
    summary = sampler.summary()
    assert summary["samples"] == 4 and summary["busy_fraction"] == 0.5
    assert summary["mean"] == 45.0
    assert summary["p90"] == 94.0

def test_batch_shape_report_exposes_the_length_ceiling_and_the_shape_bias():
    lengths = [(4, 10), (4, 10), (4, 11)]

    class FakePolicy:
        builder = SimpleNamespace(lengths=lambda histories: lengths[:len(histories)])

        def forward_histories(self, histories, group_chunk=8):
            # A larger group shifts every score by a fixed kernel-shaped offset.
            offset = 0.0 if group_chunk == 1 else 0.25
            return SimpleNamespace(log_probs=lambda: torch.full(
                (len(histories), 3), -1.1 + offset))

    transitions = [SimpleNamespace(history=("h",), action=0) for _ in lengths]
    report = batch_shape_report(FakePolicy(), transitions, caps=(1, 8))
    assert report["distinct_lengths"] == 2
    assert report["largest_equal_length_group"] == 2
    assert report["shape_bias_vs_chunk_1"] == [
        {"group_chunk": 1, "max_abs_dev": 0.0, "p99_abs_dev": 0.0},
        {"group_chunk": 8, "max_abs_dev": 0.25, "p99_abs_dev": 0.25}]


def test_full_run_projection_counts_updates_and_optimizer_steps():
    from vlm_miniworld_lora_ppo.throughput_probe import project_full_run
    rows = project_full_run(
        {"n_envs_per_rank": 64, "env_steps_per_second": 10.0},
        {"seconds_per_transition": 0.05}, sync_seconds=20.0,
        rollout_steps=64, local_minibatch=32, ppo_epochs=2,
        world_sizes=(8,), total_global_steps=1048576)
    row = rows[0]
    assert row["transitions_per_rank_update"] == 4096
    assert row["global_steps_per_update"] == 32768
    assert row["updates"] == 32
    assert row["optimizer_steps_per_update"] == 256
    # 4096 * (0.1 + 0.05) + 20 = 634.4 s per update
    assert row["seconds_per_update"] == 634.4
    assert row["wall_hours_lower_bound"] == round(32 * 634.4 / 3600, 2)


def test_every_real_policy_accepts_the_group_chunk_the_learner_passes():
    # The trainer scores through PpoPolicy, not ActionPolicy; a kwarg added to only
    # one of them passes every fake-based test and then dies on the GPU node.
    import inspect
    from vlm_miniworld_lora_ppo.policy import ActionPolicy
    from vlm_miniworld_lora_ppo.ppo_vllm import PpoPolicy
    for cls in (ActionPolicy, PpoPolicy):
        params = inspect.signature(cls.forward_histories).parameters
        assert "group_chunk" in params, cls.__name__
        assert params["group_chunk"].default == 8
