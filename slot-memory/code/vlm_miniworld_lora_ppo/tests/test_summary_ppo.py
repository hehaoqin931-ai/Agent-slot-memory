"""No-weight tests for the frozen-summary PPO state machine (vLLM served)."""
from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vlm_miniworld_lora_ppo.config import EnvConfig, PpoConfig
from vlm_miniworld_lora_ppo.nav_history import History
from vlm_miniworld_lora_ppo.nav_summary import SummaryConfig, SummaryStore
from vlm_miniworld_lora_ppo.serving import JsonLinePromptBuilder
from vlm_miniworld_lora_ppo.summary_ppo import (
    EpisodeMemory, FrameArchive, FrozenSummaryWriter, MemoryRunner,
    PPOTransition, RolloutChain, SummaryPPOConfig, collect_rollout,
    compute_gae, global_advantage_stats, timeline_context)
import vlm_miniworld_lora_ppo.summary_ppo as summary_ppo


@pytest.fixture(autouse=True)
def _fresh_gpu_pin(monkeypatch):
    monkeypatch.setattr(summary_ppo, "_PINNED_DEVICE_INDEX", None)


def _frame(i=0):
    return np.full((8, 8, 3), i % 256, dtype=np.uint8)


GOOD = "goal: find red; map: corridor; tried: none; next: east"


class FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"
    padding_side = "right"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.seen = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt,
                            enable_thinking=False):
        self.seen.append(messages)
        return " ".join(item.get("text", "") for item in messages[-1]["content"]
                        if isinstance(item, dict))

    def __call__(self, text=None, images=None, **kwargs):
        texts = text if isinstance(text, list) else [text]
        lengths = [len(value.split()) + (len(images[0]) if images else 0)
                   for value in texts]
        ids = torch.tensor([[1] * length for length in lengths])
        return {"input_ids": ids, "attention_mask": ids}


class FakePolicy:
    def __init__(self):
        from vlm_miniworld_lora_ppo.policy import PolicyOutput
        self._output = PolicyOutput
        self.processor = FakeProcessor()
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def forward_histories(self, histories, group_chunk: int = 8):
        n = len(histories)
        return self._output(logits=torch.zeros((n, 3)),
                            value=torch.full((n,), 0.25),
                            hidden=torch.zeros((n, 2)))


class FakeActor:
    """Scripted stand-in for VllmActorSampler (uniform served distribution)."""

    def __init__(self, actions=(2, 2, 2, 0)):
        self.builder = JsonLinePromptBuilder(FakeProcessor())
        self.candidates = {"LEFT": {"token_id": 1}, "RIGHT": {"token_id": 2},
                           "FORWARD": {"token_id": 3}}
        self.actions = list(actions)
        self.last_prompt_tokens = []

    def decide(self, histories, candidates, temperature, seed=None):
        logp = -np.log(3.0)
        self.last_prompt_tokens = [[7, 8, 9] for _ in histories]
        rows = []
        for _ in histories:
            action = int(self.actions.pop(0)) if self.actions else 2
            rows.append({"action": action, "probs": [1 / 3] * 3,
                         "logprobs": [logp] * 3, "prompt_tokens": 3,
                         "seconds": 0.0})
        return rows


class FakeWriterSampler:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def generate(self, requests):
        self.requests.extend(requests)
        return [self.replies.pop(0) for _ in requests]


class FakeRunner:
    """Minimal runner surface used by collect_rollout without a real env."""

    def __init__(self, state):
        self.memory = state
        self.episode = 0
        self.step_index = 0
        self.episode_start = {"task_id": state.task_id}
        self.episode_discovered = False
        self.next_task_id = state.task_id
        self.base = SimpleNamespace(cfg=SimpleNamespace())

    def context(self):
        return self.memory.context(4)

    def act(self, action):
        self.step_index += 1
        self.memory.append(_frame(self.step_index), action,
                           {"result": "turned", "degrees": 15})
        return {"reward_explore": 0.0, "reward_goal": 0.0, "penalty": 0.0,
                "reward_step": 0.0, "terminated": False, "truncated": False,
                "success": False, "state": "turned", "moved": 0.0,
                "discovered": False, "coverage": 0.0}


def _state(t=0, cursor=0, summary=""):
    state = EpisodeMemory(task_id=7)
    history = History()
    history.start(_frame(0))
    for i in range(t):
        history.append("LEFT", _frame(i + 1),
                       feedback={"result": "turned", "degrees": 15})
    state.history = history
    state.summary = SummaryStore(SummaryConfig(), text=summary,
                                 version=int(bool(summary)))
    state.cursor = cursor
    return state


@pytest.mark.parametrize("t,cursor,due,frames", [
    (0, 0, None, 1), (3, 0, None, 4), (10, 0, None, 4),
    (11, 0, (0, 8), 4), (18, 8, None, 4), (19, 8, (8, 16), 4),
])
def test_actor_window_and_writer_cadence_match_evaluation(t, cursor, due, frames):
    state = _state(t, cursor)
    result = timeline_context(state, t)
    assert result["due"] == due
    assert result["actor_frame_count_after_write"] == frames
    context = state.context()
    assert len(context[0]) == frames
    assert len(context[0]) == len(context[1]) + 1 == len(context[2]) + 1
    assert context[4] == max(0, t - 3)
    assert state.due_range() == due


def test_episode_append_records_env_feedback_like_evaluation():
    state = _state(0, 0)
    state.append(_frame(1), "FORWARD", {"result": "blocked"})
    assert state.t == 1
    assert state.history.feedbacks == [{"result": "blocked"}]
    assert state.context()[2] == [{"result": "blocked"}]


def test_summary_prompt_changes_and_cache_key_includes_summary():
    builder = JsonLinePromptBuilder(FakeProcessor())
    base = ([_frame(0)], [], [], None, 0)
    with_summary = ([_frame(0)], [], [], GOOD, 0)
    first = builder.template(base)
    second = builder.template(with_summary)
    assert first != second
    assert builder.lengths([base]) != builder.lengths([with_summary])


def test_lengths_accepts_dict_feedbacks_and_separates_them():
    builder = JsonLinePromptBuilder(FakeProcessor())
    frames = [_frame(0), _frame(1)]
    turned = ([*frames], ["LEFT"], [{"result": "turned", "degrees": 45}], GOOD, 0)
    blocked = ([*frames], ["LEFT"], [{"result": "blocked"}], GOOD, 0)
    repeated = ([*frames], ["LEFT"], [{"result": "turned", "degrees": 45}], GOOD, 0)
    lengths = builder.lengths([turned, blocked, repeated])
    assert lengths[0] == lengths[2]
    assert lengths[0] != lengths[1]
    assert len(builder._len_cache) == 2


def test_immutable_transition_keeps_sampled_summary_snapshot():
    state = _state(3, 0, "goal: old")
    history = tuple(state.context())
    transition = PPOTransition(history=history, action=0, episode=1, task_id=7,
                               step=3, summary_snapshot=history[3],
                               summary_version=1, cursor=0, old_logprob=-1.0,
                               behavior_probs=[0.5, 0.3, 0.2], old_value=0.0)
    state.summary.text = "goal: new"
    assert transition.history[3] == "goal: old"
    assert transition.summary_snapshot == "goal: old"


def test_episode_reset_clears_cursor_and_summary_without_cross_talk():
    first = _state(10, 8, "goal: room A")
    second = _state(2, 0, "goal: room B")
    first.reset(8, _frame(99), True, SummaryConfig())
    assert first.cursor == 0 and first.t == 0 and first.summary.text == ""
    assert second.cursor == 0 and second.t == 2 and second.summary.text == "goal: room B"


def _writer(state, replies, memory_mode="frozen_summary"):
    sampler = FakeWriterSampler(replies)
    writer = FrozenSummaryWriter(sampler, memory_mode=memory_mode,
                                 core_frames=4, writer_transitions=8)
    return writer, sampler


def test_writer_failed_after_repair_keeps_old_text_and_advances_like_eval(monkeypatch):
    state = _state(11, 0, "goal: old; map: old; tried: old; next: old")
    runner = SimpleNamespace(memory=state)
    writer, sampler = _writer(state, ["invalid", "still invalid"])
    monkeypatch.setattr(summary_ppo, "_candidate_summary",
                        lambda request, raw: (_ for _ in ()).throw(ValueError("bad schema")))
    log = StringIO()
    with pytest.raises(RuntimeError, match="failed after one repair"):
        writer.update_due([runner], log)
    assert state.cursor == 0
    assert state.summary.text == "goal: old; map: old; tried: old; next: old"
    assert state.writer_failures == 1 and state.writer_commits == 0
    assert '"ok": false' in log.getvalue()
    assert len(sampler.requests) == 2


def test_writer_repairs_once_then_commits_snapshot_and_cursor_atomically():
    state = _state(11, 0)
    runner = SimpleNamespace(memory=state)
    writer, sampler = _writer(state, ["invalid", GOOD])
    log = StringIO()
    assert writer.update_due([runner], log) == (1, 1)
    assert state.cursor == 8 and state.summary.version == 1
    assert state.summary.text.startswith("goal: find red")
    assert '"end_transition_exclusive": 8' in log.getvalue()
    assert len(sampler.requests) == 2


def test_writer_request_carries_evaluation_feedback_and_revision_window():
    state = _state(11, 0)
    runner = SimpleNamespace(memory=state)
    writer, sampler = _writer(state, [GOOD])
    writer.update_due([runner])
    messages, images = sampler.requests[0]
    text = " ".join(item.get("text", "") for item in messages[1]["content"]
                    if isinstance(item, dict))
    assert "T0..T7" in text and "pending: transitions" in text
    assert 'env_feedback={"degrees": 15, "result": "turned"}' in text
    assert len(images) == 9


def test_rollout_bootstrap_is_used_only_for_nonterminal_tail():
    cfg = SimpleNamespace(gamma=1.0, lam=1.0)
    continuing = PPOTransition(history=([], [], [], "none"), action=0, episode=0,
                               task_id=0, step=0, summary_snapshot="none",
                               summary_version=0, cursor=0, old_logprob=0,
                               behavior_probs=[1 / 3] * 3, old_value=2.0,
                               reward=1.0)
    terminal = PPOTransition(history=([], [], [], "none"), action=0, episode=0,
                             task_id=0, step=1, summary_snapshot="none",
                             summary_version=0, cursor=0, old_logprob=0,
                             behavior_probs=[1 / 3] * 3, old_value=2.0,
                             reward=1.0, terminated=True)
    c1 = RolloutChain([continuing], end_history=([], [], [], "none"),
                      terminal=False, end_value=5.0)
    c2 = RolloutChain([terminal], end_history=None, terminal=True, end_value=99.0)
    compute_gae([c1, c2], cfg)
    assert continuing.next_value == 5.0
    assert continuing.advantage == 4.0
    assert terminal.next_value == 0.0
    assert terminal.advantage == -1.0


def test_global_advantage_statistics_are_stable_for_unequal_local_count():
    mean, std, count = global_advantage_stats([1.0, 3.0, 5.0], "cpu", world_size=1)
    assert count == 3
    assert mean == pytest.approx(3.0)
    assert std == pytest.approx((8.0 / 3.0) ** 0.5)


def test_content_addressed_frame_archive_is_lossless_and_deduplicates(tmp_path):
    archive = FrameArchive(tmp_path)
    frame = np.random.default_rng(9).integers(0, 256, (12, 13, 3), dtype=np.uint8)
    first = archive.add(frame)
    second = archive.add(frame.copy())
    path = tmp_path / first[:2] / f"{first}.png"
    from PIL import Image
    recovered = np.asarray(Image.open(path))
    assert first == second
    assert recovered.shape == frame.shape
    assert np.array_equal(recovered, frame)


def test_scripted_rollout_collects_immutable_samples_and_bootstraps(tmp_path):
    policy = FakePolicy()
    actor = FakeActor()
    state = _state(0, 0)
    runner = FakeRunner(state)
    cfg = SummaryPPOConfig(memory_mode="nomem", n_envs_per_rank=1,
                           rollout_steps=4, total_global_steps=4)
    ppo = PpoConfig(k=4, episode_cap=1024, penalty_window=8,
                    penalty_same=6, penalty_cooldown=16)
    pairs = [((0, 0), (7, 7))]
    writer, sampler = _writer(state, [], memory_mode="nomem")
    archive = FrameArchive(tmp_path / "frames")
    rollout_log = StringIO()
    chains, metrics = collect_rollout(
        policy, actor, writer, [runner], cfg, ppo, pairs, seed=1,
        global_task_stride=1, summary_log=StringIO(), episode_log=StringIO(),
        rank_dir=tmp_path, rollout_log=rollout_log, frame_archive=archive,
        prompt_root=tmp_path / "prompts")
    assert metrics["steps"] == 4
    assert metrics["writer_calls"] == 0
    assert metrics["torch_seconds"] == 0 and metrics["served_torch_logp_dev"] is None
    assert chains[0].end_value is None
    scored = summary_ppo.score_rollout_values(policy, chains, cfg)
    assert scored["served_torch_logp_dev"] < 1e-6
    assert len(chains) == 1 and len(chains[0].transitions) == 4
    assert chains[0].end_value == pytest.approx(0.25)
    assert [t.action for t in chains[0].transitions] == [2, 2, 2, 0]
    assert all(t.summary_snapshot == "none" for t in chains[0].transitions)
    assert all(sum(t.behavior_probs) == pytest.approx(1.0)
               for t in chains[0].transitions)
    assert all(len(t.history) == 5 for t in chains[0].transitions)
    compute_gae(chains, cfg)
    assert all(np.isfinite(t.advantage) for t in chains[0].transitions)
    assert len(list((tmp_path / "frames").rglob("*.png"))) >= 1
    assert len(list((tmp_path / "prompts").rglob("*.json"))) == 4
    assert len(rollout_log.getvalue().splitlines()) == 4


def test_served_torch_mismatch_fails_the_ratio_guard():
    from vlm_miniworld_lora_ppo.policy import PolicyOutput
    cfg = SummaryPPOConfig(memory_mode="nomem", rollout_steps=1,
                           total_global_steps=1)
    # A different prompt/image/weight set, not kernel noise: the served engine
    # concentrates 0.999 of the mass on token 0, torch on token 1.
    served = [{"action": 0, "probs": [0.999, 0.0005, 0.0005],
               "logprobs": [np.log(0.999), np.log(0.0005), np.log(0.0005)],
               "prompt_tokens": 3, "seconds": 0.0}]
    logits = torch.tensor([[0.0, 12.0, 0.0]])
    out = PolicyOutput(logits=logits, value=torch.zeros(1),
                       hidden=torch.zeros((1, 2)))
    with pytest.raises(RuntimeError, match="served distribution differs"):
        summary_ppo._served_parity(cfg, served, out)


def test_tail_logp_spike_alone_is_not_a_catastrophic_gap():
    """B-r5: max |Δlogp| 4.15 on a token whose probability moved only 0.194."""
    from vlm_miniworld_lora_ppo.policy import PolicyOutput
    cfg = SummaryPPOConfig(memory_mode="nomem", rollout_steps=1,
                           total_global_steps=1)
    served = [{"action": 0, "probs": [0.2, 0.2, 0.2],
               "logprobs": [np.log(0.2), np.log(0.2), np.log(0.2)],
               "prompt_tokens": 3, "seconds": 0.0}]
    logits = torch.tensor([[0.0, 0.0, -5.0]])  # one far-tail token
    out = PolicyOutput(logits=logits, value=torch.zeros(1),
                       hidden=torch.zeros((1, 2)))
    stats = summary_ppo._served_parity(cfg, served, out)
    assert stats["served_torch_logp_dev"] > cfg.ratio_logp_tol
    assert stats["served_torch_prob_dev"] < cfg.ratio_prob_tol


def test_ratio_guard_tolerates_the_measured_backend_gap():
    """r6 peaked at 0.3477 nat on identical weights; ratios are torch/torch now."""
    from vlm_miniworld_lora_ppo.policy import PolicyOutput
    cfg = SummaryPPOConfig(memory_mode="nomem")
    lp = (torch.full((3,), float(-np.log(3.0)))
          + torch.tensor([.3477, -.17385, -.17385])).tolist()
    served = [{"logprobs": lp}]
    out = PolicyOutput(logits=torch.zeros((1, 3)), value=torch.zeros(1),
                       hidden=torch.zeros((1, 2)))
    stats = summary_ppo._served_parity(cfg, served, out)
    assert stats["served_torch_logp_dev"] == pytest.approx(.3477, abs=1e-4)


def test_pin_local_gpu_narrows_visibility_per_rank(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert summary_ppo._pin_local_gpu(1, 2) == 0
    assert summary_ppo.os.environ["CUDA_VISIBLE_DEVICES"] == "5"


def test_pin_local_gpu_keeps_index_when_list_too_short(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    assert summary_ppo._pin_local_gpu(2, 4) == 2
    assert summary_ppo.os.environ["CUDA_VISIBLE_DEVICES"] == "7"


def test_pin_local_gpu_uses_the_node_rank_count_not_the_global_one(monkeypatch):
    # 2 nodes x 8 cards: WORLD_SIZE is 16 but only 8 cards are visible. Comparing
    # against 16 skipped pinning, and vLLM's in-process worker forces cuda:0, so
    # all 8 ranks on a node piled onto one card (measured: 0.02 GiB free).
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "5")
    assert summary_ppo._pin_local_gpu(5, 8) == 0
    assert summary_ppo.os.environ["CUDA_VISIBLE_DEVICES"] == "5"


def test_distributed_setup_pins_by_local_world_size(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(summary_ppo.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires CUDA/NCCL"):
        summary_ppo._distributed_setup()
    assert summary_ppo.os.environ["CUDA_VISIBLE_DEVICES"] == "3"


def test_pin_from_env_reads_the_node_rank_count(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("WORLD_SIZE", "2")  # platform injects the node count here
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "6")
    assert summary_ppo.pin_local_gpu_from_env() == 0
    assert summary_ppo.os.environ["CUDA_VISIBLE_DEVICES"] == "6"


def test_second_pin_keeps_the_first_decision(monkeypatch):
    # After narrowing, the visible list has one entry, so recomputing from the
    # environment would fall into the short-list branch and return ordinal 6 on a
    # one-card view.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "6")
    assert summary_ppo.pin_local_gpu_from_env() == 0
    assert summary_ppo._pin_local_gpu(6, 8) == 0
    assert summary_ppo.os.environ["CUDA_VISIBLE_DEVICES"] == "6"


def test_single_process_without_torchrun_keeps_the_whole_list(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert summary_ppo.pin_local_gpu_from_env() == 0
    assert summary_ppo.os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"


class _GatePolicy:
    """Torch side of the reload gate: a uniform three-way distribution."""

    def __init__(self, rows=5):
        from vlm_miniworld_lora_ppo.policy import PolicyOutput
        self._output = PolicyOutput
        self.rows = rows
        self.calls = 0
        self.lora_audit = {"targets": ["model.layers.0.mlp.down_proj"]}
        self.param = torch.nn.Parameter(torch.zeros(2))

    def forward_histories(self, histories, output_hidden: bool = True):
        self.calls += 1
        n = len(histories)
        return self._output(logits=torch.zeros((n, 3)), value=torch.zeros(n),
                            hidden=torch.zeros((n, 2)))

    def trainable_parameters(self):
        return [self.param]


class _GateActor:
    """Served side of the gate: one scripted log-prob tensor per decide() call."""

    def __init__(self, served):
        self.served = list(served)
        self.llm = object()
        self.candidates = {"LEFT": {"token_id": 1}, "RIGHT": {"token_id": 2},
                           "FORWARD": {"token_id": 3}}
        self.reloads = []
        self.reloaded_from = []
        self.raise_on_reload = None

    def decide(self, histories, candidates, temperature, seed=None):
        values = self.served.pop(0)
        return [{"action": 0, "probs": [1 / 3] * 3, "logprobs": row,
                 "prompt_tokens": 3, "seconds": 0.0}
                for row in values.tolist()]

    def reload(self, weights_dir, policy_version):
        if self.raise_on_reload is not None:
            raise self.raise_on_reload
        self.reloaded_from.append((str(weights_dir), int(policy_version)))
        record = {"policy_version": int(policy_version),
                  "weights_dir": str(weights_dir), "seconds": 0.1,
                  "engine_unchanged": True, "allocated_delta_gib": 0.0,
                  "memory_after": {"allocated_gib": 1.0 + 0.1 * len(self.reloads)}}
        self.reloads.append(record)
        return record


UNIFORM = float(-np.log(3.0))


def _sync(monkeypatch, tmp_path, actor, previous, cfg=None, version=1, require_change=False,
          previous_torch=None, exact_pass=True, content_changed=True):
    """Run one hand-off with scripted exact weights and distribution scores."""
    calls = []

    def verify(*args):
        calls.append(None)
        after = len(calls) == 2
        return {"pass": exact_pass if after else False, "matched": int(exact_pass),
                "targets": 1, "expected_sha256": "new",
                "served_sha256": "new" if after and content_changed else "old"}

    monkeypatch.setattr(summary_ppo, "verify_served_lora_weights", verify)
    monkeypatch.setattr(summary_ppo, "export_merged_weights_staged",
                        lambda policy, source, stage_root, tag, shards=4: {
                            "dir": str(Path(stage_root) / tag), "tag": tag,
                            "verification": {"shards": 1, "tensors": 1,
                                             "bytes_on_disk": 8}})
    cfg = cfg or SummaryPPOConfig(memory_mode="nomem")
    policy = _GatePolicy()
    stage_log = summary_ppo.StageLog(tmp_path / "stages.jsonl", 0, 60.0)
    reload_log = (tmp_path / "reload_log.jsonl").open("w", encoding="utf-8")
    batch = [(tuple(), tuple(), tuple(), None, 0)] * 5
    try:
        result = summary_ppo.sync_actor_weights(
            policy, actor, tmp_path / "source", tmp_path / "versions", version,
            cfg, torch.device("cpu"), batch, previous, stage_log, reload_log,
            logger=lambda message: None, require_change=require_change,
            previous_torch=previous_torch)
    finally:
        reload_log.close()
        stage_log.close()
    return result


def test_weight_sync_publishes_then_hot_swaps_the_resident_engine(monkeypatch, tmp_path):
    torch_lp = torch.full((5, 3), UNIFORM)
    actor = _GateActor([torch_lp])
    result = _sync(monkeypatch, tmp_path, actor, torch.full((5, 3), UNIFORM - 0.5))
    assert result["ok"] is True and result["parity"]["spec_pass"] is True
    assert result["parity"]["served_logp_shift"] == pytest.approx(0.5)
    assert actor.reloaded_from == [(result["export"]["dir"], 1)]
    assert result["export"]["dir"].endswith("/v00001")
    stages = [json.loads(line)["stage"] for line in
              (tmp_path / "stages.jsonl").read_text().splitlines()]
    assert "export_start" in stages and "reload_end" in stages
    assert "reload_parity_pass" in stages


def test_weight_sync_rejects_a_no_op_reload(monkeypatch, tmp_path):
    previous = torch.full((5, 3), UNIFORM)
    actor = _GateActor([previous])
    with pytest.raises(RuntimeError, match="reload was a no-op"):
        _sync(monkeypatch, tmp_path, actor, previous, require_change=True,
              content_changed=False)
    assert '"passed": false' in (tmp_path / "reload_log.jsonl").read_text()


def test_weight_sync_rejects_a_served_distribution_off_the_parity_gate(monkeypatch, tmp_path):
    actor = _GateActor([torch.full((5, 3), UNIFORM + 4.0)])
    with pytest.raises(RuntimeError, match="served/torch parity after reload"):
        _sync(monkeypatch, tmp_path, actor, torch.full((5, 3), UNIFORM - 0.5))


def test_weight_sync_reports_a_raising_reload_as_one_verdict(monkeypatch, tmp_path):
    actor = _GateActor([torch.full((5, 3), UNIFORM)])
    actor.raise_on_reload = OSError(28, "No space left on device")
    with pytest.raises(RuntimeError, match="weight sync to policy v1 failed"):
        _sync(monkeypatch, tmp_path, actor, torch.full((5, 3), UNIFORM - 0.5))
    row = json.loads((tmp_path / "reload_log.jsonl").read_text().splitlines()[0])
    assert row["ok"] is False and "No space left on device" in row["reason"]


def test_perturbation_is_deterministic_nonzero_and_cumulative():
    first, second = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(3))
    norm = summary_ppo._perturb_trainable(
        SimpleNamespace(trainable_parameters=lambda: [first]), 7, 0.01)
    replay = summary_ppo._perturb_trainable(
        SimpleNamespace(trainable_parameters=lambda: [second]), 7, 0.01)
    other = torch.nn.Parameter(torch.zeros(3))
    summary_ppo._perturb_trainable(
        SimpleNamespace(trainable_parameters=lambda: [other]), 8, 0.01)
    assert norm == pytest.approx(replay) and norm > 0
    assert torch.equal(first, second) and not torch.equal(first, other)
    before = first.detach().clone()
    summary_ppo._perturb_trainable(
        SimpleNamespace(trainable_parameters=lambda: [first]), 9, 0.01)
    assert not torch.equal(first, before)


def test_reload_memory_summary_fits_the_leak_curve():
    reloads = [{"policy_version": version,
                "memory_after": {"allocated_gib": 1.0 + 0.1 * version}}
               for version in (1, 2, 3)]
    summary = summary_ppo._reload_memory_summary(reloads)
    assert summary["reload_rows"] == 3
    assert summary["allocated_drift_gib"] == pytest.approx(0.2)
    assert summary["allocated_slope_gib_per_reload"] == pytest.approx(0.1)
    assert summary_ppo._reload_memory_summary(reloads[:1]) == {"reload_rows": 1}


def test_reload_spec_verdict_reads_every_logged_parity(tmp_path):
    path = tmp_path / "reload_log.jsonl"
    path.write_text("")
    assert summary_ppo._reload_spec_pass_all(path) is None
    path.write_text(json.dumps({"parity": {"spec_pass": True}}) + "\n")
    assert summary_ppo._reload_spec_pass_all(path) is True
    path.write_text(json.dumps({"parity": {"spec_pass": True}}) + "\n"
                    + json.dumps({"parity": {"spec_pass": False}}) + "\n")
    assert summary_ppo._reload_spec_pass_all(path) is False


def test_reload_spec_verdict_survives_a_truncated_row(tmp_path):
    """A truncated diagnostic row once aborted a run after its last update."""
    path = tmp_path / "reloads.jsonl"
    good = json.dumps({"parity": {"spec_pass": False}})
    truncated = json.dumps({"parity": {"spec_pass": True, "served_logprobs": [0.5, 0.25]}})
    path.write_text(good + "\n" + truncated[:truncated.index("0.25")] + "\n")
    logged = []
    assert summary_ppo._reload_spec_pass_all(path, logger=logged.append) is False
    assert len(logged) == 1 and "line 2" in logged[0] and "unparseable" in logged[0]
    path.write_text(truncated[:truncated.index("0.25")] + "\n")
    assert summary_ppo._reload_spec_pass_all(path, logger=logged.append) is None


def test_fixed_parity_batch_is_a_function_of_the_seed_only():
    cfg = SummaryPPOConfig(memory_mode="nomem")
    env_cfg = EnvConfig()

    def digest(batch):
        return [(len(frames), [frame.tobytes() for frame in frames], list(actions),
                 [json.dumps(item, sort_keys=True) for item in feedbacks],
                 summary, start)
                for frames, actions, feedbacks, summary, start in batch]

    first = summary_ppo.fixed_parity_batch(env_cfg, cfg, 11)
    assert digest(first) == digest(summary_ppo.fixed_parity_batch(env_cfg, cfg, 11))
    assert digest(first) != digest(summary_ppo.fixed_parity_batch(env_cfg, cfg, 12))
    assert len(first) == 5
    assert {len(row[0]) for row in first} == {1, 2, 4}
    assert any(row[3] for row in first) and any(row[3] is None for row in first)
    assert all(len(row[0]) == len(row[1]) + 1 == len(row[2]) + 1 for row in first)



def test_weight_sync_allows_legitimate_unchanged_distribution(monkeypatch, tmp_path):
    previous = torch.full((5, 3), UNIFORM)
    result = _sync(monkeypatch, tmp_path, _GateActor([previous]), previous)
    assert result["ok"] and result["parity"]["served_logp_shift"] == 0


def test_loose_tolerances_cannot_rescue_a_real_mismatch(monkeypatch, tmp_path):
    cfg = SummaryPPOConfig(memory_mode="nomem", ratio_logp_tol=.5, ratio_prob_tol=.2)
    served = (UNIFORM + torch.tensor([.70, -.3, -.3])).repeat(5, 1)
    with pytest.raises(RuntimeError, match="served/torch parity after reload"):
        _sync(monkeypatch, tmp_path, _GateActor([served]), torch.full((5,3), UNIFORM-.5), cfg=cfg)


def test_backend_gate_accepts_the_measured_bf16_noise_floor(monkeypatch, tmp_path):
    """A800 measured 0.154 nat / 0.025 prob and H20 0.143 / 0.030 on identical weights."""
    served = (UNIFORM + torch.tensor([.09, .09, -.154])).repeat(5, 1)
    result = _sync(monkeypatch, tmp_path, _GateActor([served]),
                   torch.full((5, 3), UNIFORM - .5))
    assert result["ok"] is True
    assert result["parity"]["logp_max"] == pytest.approx(.154, abs=1e-6)
    assert result["parity"]["spec_pass"] is False


def test_backend_gate_still_rejects_a_stale_weight_set(monkeypatch, tmp_path):
    """Exact served weights, rather than a noisy backend delta, catch stale loads."""
    served = torch.full((5, 3), UNIFORM)
    with pytest.raises(RuntimeError, match="actor served weights differ from export"):
        _sync(monkeypatch, tmp_path, _GateActor([served]), served,
              previous_torch=torch.full((5, 3), UNIFORM - .5), exact_pass=False)


def test_change_gate_accepts_the_measured_kernel_noise(monkeypatch, tmp_path):
    """r6 norm ratios spanned 0.63-1.24 with cosine >= 0.75 on honest swaps."""
    torch_now = torch.full((5, 3), UNIFORM)
    torch_before = torch.full((5, 3), UNIFORM - .5)
    served_now = torch_now + torch.tensor([.09, .09, -.154]).repeat(5, 1)
    served_before = torch_before + torch.tensor([.05, .05, -.09]).repeat(5, 1)
    result = _sync(monkeypatch, tmp_path, _GateActor([served_now]), served_before,
                   previous_torch=torch_before)
    assert result["ok"] is True
    change = result["parity"]["change"]
    assert change["checked"] and change["pass"]
    assert .4 <= change["norm_ratio"] <= 2.5 and change["cosine"] >= .5


def test_actor_accepts_backend_gap_drift_only_with_exact_weight_match(monkeypatch, tmp_path):
    torch_now = torch.full((5, 3), UNIFORM)
    torch_before = torch.full((5, 3), UNIFORM - .5)
    served_before = torch.full((5, 3), UNIFORM)
    served_now = served_before - .5  # torch went up, served went down
    result = _sync(monkeypatch, tmp_path, _GateActor([served_now]), served_before,
                   previous_torch=torch_before)
    assert result["weights"]["pass"]
    assert not result["parity"]["change"]["pass"]
    assert result["parity"]["change_gate"] == "diagnostic_only_exact_weights_required"


def test_rollout_never_calls_hf_and_learner_rebases_logprobs(tmp_path):
    policy = FakePolicy()
    actor = FakeActor()
    state = _state(0)
    runner = FakeRunner(state)
    cfg = SummaryPPOConfig(memory_mode="nomem", rollout_steps=4)
    writer, _ = _writer(state, [], memory_mode="nomem")
    forward = policy.forward_histories
    policy.forward_histories = lambda *_: (_ for _ in ()).throw(AssertionError("HF during rollout"))
    chains, metrics = collect_rollout(policy, actor, writer, [runner], cfg,
        PpoConfig(), [((0,0),(7,7))], 1, 1, StringIO(), StringIO(), tmp_path)
    assert metrics["steps"] == 4
    served = [t.served_logprob for c in chains for t in c.transitions]
    with pytest.raises(RuntimeError, match="value scoring first"):
        compute_gae(chains, cfg)
    policy.forward_histories = forward
    summary_ppo.score_rollout_values(policy, chains, cfg)
    compute_gae(chains, cfg)
    # PPO ratios are torch/torch: the learner rebases old_logprob onto its own
    # forward, and the served value survives verbatim as evidence.
    assert served == [t.served_logprob for c in chains for t in c.transitions]
    assert all(t.old_logprob == pytest.approx(float(np.log(1 / 3)), abs=1e-6)
               for c in chains for t in c.transitions)
    assert all(t.old_value == .25 for c in chains for t in c.transitions)


def test_learner_p99_is_measured_over_the_whole_rollout():
    cfg = SummaryPPOConfig(memory_mode="nomem", rollout_scoring_microbatch=1)
    items = []
    for i in range(100):
        lp = torch.log_softmax(torch.tensor([.045 if i == 0 else 0., 0., 0.]), 0).tolist()
        items.append(PPOTransition(history=([], [], [], None, 0), action=0, episode=0,
            task_id=0, step=i, summary_snapshot="none", summary_version=0, cursor=0,
            old_logprob=lp[0], behavior_probs=np.exp(lp).tolist(), behavior_logprobs=lp,
            old_value=None))
    stats = summary_ppo.score_rollout_values(FakePolicy(), [RolloutChain(items, None, True)], cfg)
    assert .02 < stats["served_torch_logp_dev"] < .05
    assert stats["served_torch_logp_p99"] < .02
    assert all(t.old_value == .25 for t in items)


def test_step_only_budget_needs_no_episode_cap():
    cfg = SummaryPPOConfig(memory_mode="nomem", total_global_episodes=0,
                           total_global_steps=1_048_576)
    cfg.validate(8)
    cfg.validate(16)
    with pytest.raises(ValueError, match="uncapped episode budget"):
        SummaryPPOConfig(memory_mode="nomem", total_global_episodes=0,
                         total_global_steps=0).validate(1)
    with pytest.raises(ValueError, match="nonnegative"):
        SummaryPPOConfig(memory_mode="nomem", total_global_episodes=-1).validate(1)


def test_zero_episode_cap_survives_the_train_entrypoint(monkeypatch):
    """``total_episodes or default`` used to turn an explicit 0 back into 65536."""
    seen = {}

    def fake_setup():
        return 1, 0, torch.device("cpu")

    monkeypatch.setattr(summary_ppo, "_distributed_setup", fake_setup)
    monkeypatch.setattr(summary_ppo, "_load_cfg", lambda *a: None, raising=False)
    cfg = SummaryPPOConfig(memory_mode="nomem", total_global_episodes=0,
                           total_global_steps=4096)
    try:
        summary_ppo.train_summary_ppo("m", "w", "/tmp/unused-summary-ppo", cfg,
                                      total_episodes=0)
    except Exception as exc:
        seen["error"] = str(exc)
    # It must get past the budget check and fail on the CUDA requirement instead.
    assert "CUDA" in seen.get("error", ""), seen


def test_artifacts_publish_media_then_prune_and_keep_whole_logs(tmp_path):
    local = tmp_path / "local"
    (local / "frames" / "ab").mkdir(parents=True)
    (local / "frames" / "ab" / "deadbeef.png").write_bytes(b"\x89PNG fake")
    (local / "prompts" / "cd").mkdir(parents=True)
    (local / "prompts" / "cd" / "cafe.json").write_text('{"prompt_hash": "cafe"}')
    (local / "rollouts.jsonl").write_text('{"step": 0}\n{"step": 1}\n')
    rank_dir = tmp_path / "rank-00"
    rank_dir.mkdir()
    record = summary_ppo._upload_artifacts(local, rank_dir, 2560, logger=lambda m: None)
    assert record["media_files"] == 2 and record["media_tar"] == "media-000002560.tar"
    import tarfile
    with tarfile.open(rank_dir / "artifacts" / record["media_tar"]) as archive:
        assert sorted(archive.getnames()) == ["frames/ab/deadbeef.png",
                                              "prompts/cd/cafe.json"]
    assert not (local / "frames").exists() and not (local / "prompts").exists()
    assert (rank_dir / "artifacts" / "rollouts.jsonl").read_text() == \
        '{"step": 0}\n{"step": 1}\n'
    # A later shard carries only new media; the log snapshot stays complete.
    (local / "frames" / "ef").mkdir(parents=True)
    (local / "frames" / "ef" / "0011.png").write_bytes(b"\x89PNG second")
    (local / "rollouts.jsonl").write_text('{"step": 0}\n{"step": 1}\n{"step": 2}\n')
    second = summary_ppo._upload_artifacts(local, rank_dir, 5120, logger=lambda m: None)
    assert second["media_files"] == 1
    assert (rank_dir / "artifacts" / "rollouts.jsonl").read_text().count("\n") == 3
    assert (rank_dir / "artifacts" / "media-000002560.tar").is_file()
