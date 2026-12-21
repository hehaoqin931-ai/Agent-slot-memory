"""No-weight tests for the trainable-summary variants (A: actor+writer, B: writer only)."""
from __future__ import annotations

import json
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

import vlm_miniworld_lora_ppo.writer_ppo as writer_ppo
from vlm_miniworld_lora_ppo.config import LoraConfig
from vlm_miniworld_lora_ppo.nav_history import History
from vlm_miniworld_lora_ppo.nav_summary import SummaryConfig, SummaryStore
from vlm_miniworld_lora_ppo.policy import LoRALinear, PolicyOutput
from vlm_miniworld_lora_ppo.summary_ppo import (
    EpisodeMemory, PPOTransition, SummaryPPOConfig, TrainableSummaryWriter,
    WriterSample, _ppo_update, freeze_actor_policy)
from vlm_miniworld_lora_ppo.writer_ppo import (
    WriterPolicy, _enable_checkpointing, assign_writer_credit,
    score_writer_samples, sync_writer_weights, writer_ppo_update)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
GOOD = "goal: find red; map: corridor; tried: none; next: east"


def _frame(i=0):
    return np.full((8, 8, 3), i % 256, dtype=np.uint8)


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


def _transition(episode=0, task_id=7, cursor=8, advantage=1.0):
    return PPOTransition(history=([], [], [], "none"), action=0, episode=episode,
                         task_id=task_id, step=cursor, summary_snapshot="none",
                         summary_version=1, cursor=cursor, old_logprob=-1.0,
                         behavior_probs=[1 / 3] * 3, old_value=0.0,
                         advantage=advantage)


def _sample(episode=0, task_id=7, cursor=8, tokens=(1, 2), logprobs=(-0.5, -0.7),
            prompt_tokens=11):
    return WriterSample(
        episode=episode, task_id=task_id, start=cursor - 8, end=cursor, cursor=cursor,
        messages=[{"role": "user", "content": "write"}], images=[_frame(0)],
        token_ids=list(tokens), served_logprobs=list(logprobs),
        served_prompt_tokens=prompt_tokens, summary_sha256="x", summary_version=1,
        changed=True, repaired=False, writer_policy_version=0)


class StubWriterPolicy:
    """Trainable one-parameter stand-in: uniform logits over a small vocabulary."""

    def __init__(self, vocab=5, prompt_len=11):
        self.device = torch.device("cpu")
        self.weight = nn.Parameter(torch.zeros(vocab))
        self.prompt_len = prompt_len
        self.grad_calls = 0
        self.lora_audit = {"targets": ["model.layers.0.mlp.down_proj"]}

    def trainable_parameters(self):
        return [self.weight]

    def score(self, messages, images, token_ids, grad=False):
        context = torch.enable_grad() if grad else torch.no_grad()
        with context:
            logits = self.weight[None, :].expand(len(token_ids), -1)
            logp = torch.log_softmax(logits, dim=-1)
            ids = torch.tensor(token_ids, dtype=torch.long)
            token_lp = logp.gather(-1, ids[:, None]).squeeze(-1)
            entropy = -(logp.exp() * logp).sum(-1)
        self.grad_calls += int(grad)
        return token_lp, entropy, self.prompt_len


class FakeScoredSampler:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.policy_version = 0

    def generate_scored(self, requests, temperature, seed=None,
                        validation_request=False):
        self.calls.append((len(requests), temperature, seed, validation_request))
        rows = []
        for _ in requests:
            text, ids, logprobs, prompt_tokens = self.replies.pop(0)
            rows.append({"text": text, "token_ids": list(ids),
                         "logprobs": list(logprobs), "prompt_tokens": prompt_tokens,
                         "finish_reason": "stop"})
        return rows


def _trainable_writer(replies, state):
    sampler = FakeScoredSampler(replies)
    writer = TrainableSummaryWriter(sampler, temperature=1.0,
                                    memory_mode="frozen_summary", core_frames=4,
                                    writer_transitions=8)
    writer.begin_rollout(123)
    return writer, sampler, SimpleNamespace(memory=state, episode=3)


def test_variant_configs_keep_the_finished_text_budget_and_only_flip_trainability():
    from vlm_miniworld_lora_ppo.run_summary_ppo import _load_cfg
    full, full_env, full_data = _load_cfg(str(CONFIGS / "miniworld_summary_actor_ppo_full.json"))
    assert (full.train_actor, full.train_writer) == (True, False)
    variants = {}
    for name in ("a", "b"):
        cfg, env, data = _load_cfg(str(CONFIGS / f"miniworld_summary_actor_ppo_variant_{name}.json"))
        cfg.validate(16)
        variants[name] = cfg
        assert env == full_env and data == full_data
        shared = {f for f in cfg.__dataclass_fields__ if not f.startswith("writer_")
                  and f not in ("train_actor", "train_writer", "enable_writer_prefix_caching")}
        assert {f: getattr(cfg, f) for f in shared} == {f: getattr(full, f) for f in shared}
    assert (variants["a"].train_actor, variants["a"].train_writer) == (True, True)
    assert (variants["b"].train_actor, variants["b"].train_writer) == (False, True)
    assert variants["a"].total_global_steps == full.total_global_steps == 1048576
    assert variants["b"].writer_temperature == 1.0


@pytest.mark.parametrize("override", [
    {"train_actor": False, "train_writer": False},
    {"train_writer": True, "memory_mode": "nomem"},
    {"train_writer": True, "writer_temperature": 0.0},
    {"train_writer": True, "writer_microbatch": 4},
    {"train_writer": True, "writer_lr": 0.0},
    {"train_writer": True, "writer_lora_rank": 0},
    {"train_writer": True, "writer_ppo_epochs": 0},
    {"train_writer": True, "writer_target_kl": 0.0},
])
def test_invalid_variant_settings_are_rejected(override):
    cfg = SummaryPPOConfig(total_global_steps=1024, **override)
    with pytest.raises(ValueError):
        cfg.validate(1)


def test_freeze_actor_policy_keeps_the_critic_trainable_and_the_logits_unchanged():
    torch.manual_seed(0)
    base = nn.Linear(4, 4)
    adapter = LoRALinear(base, rank=2, alpha=4.0, dropout=0.0)
    value = nn.Parameter(torch.zeros(1))
    policy = SimpleNamespace(model=adapter, lora_parameters=lambda: list(adapter.parameters()),
                             trainable_parameters=lambda: [p for p in adapter.parameters()
                                                           if p.requires_grad] + [value])
    inputs = torch.randn(3, 4)
    before = adapter(inputs).detach().clone()
    freeze_actor_policy(policy)
    assert all(not p.requires_grad for p in adapter.parameters())
    assert all(not m.lora_enabled for m in adapter.modules() if isinstance(m, LoRALinear))
    assert value.requires_grad
    assert torch.equal(adapter(inputs).detach(), before)
    assert policy.trainable_parameters() == [value]


def test_writer_credit_is_the_mean_advantage_of_the_transitions_that_read_it():
    consumed = _sample(cursor=8)
    orphan = _sample(cursor=16)
    other_episode = _sample(episode=1, cursor=8)
    transitions = [_transition(cursor=8, advantage=1.0),
                   _transition(cursor=8, advantage=3.0),
                   _transition(episode=1, cursor=8, advantage=-4.0),
                   _transition(cursor=0, advantage=9.0)]
    credited = assign_writer_credit([consumed, orphan, other_episode], transitions)
    assert credited == [consumed, other_episode]
    assert consumed.consuming_steps == 2 and consumed.credit == pytest.approx(2.0)
    assert other_episode.credit == pytest.approx(-4.0)
    assert orphan.consuming_steps == 0 and orphan.credit == 0.0


def test_trainable_writer_commits_the_scored_sequence_and_the_cursor_together():
    state = _state(11, 0)
    writer, sampler, runner = _trainable_writer([(GOOD, (5, 6, 7), (-0.2, -0.3, -0.4), 11)], state)
    log = StringIO()
    assert writer.update_due([runner], log) == (1, 1)
    assert state.cursor == 8 and state.summary.version == 1
    samples = writer.take_samples()
    assert len(samples) == 1
    sample = samples[0]
    assert (sample.episode, sample.task_id, sample.cursor) == (3, 7, 8)
    assert (sample.start, sample.end) == (0, 8)
    assert sample.token_ids == [5, 6, 7] and sample.served_logprobs == [-0.2, -0.3, -0.4]
    assert sample.served_prompt_tokens == 11 and not sample.repaired
    assert sample.writer_policy_version == 0
    assert writer.take_samples() == []
    assert sampler.calls[0][1] == 1.0


def test_trainable_writer_credits_the_repair_continuation_not_the_failed_sample():
    state = _state(11, 0)
    writer, sampler, runner = _trainable_writer(
        [("nonsense", (1,), (-0.1,), 11), (GOOD, (8, 9), (-0.5, -0.6), 12)], state)
    assert writer.update_due([runner], StringIO()) == (1, 1)
    sample = writer.take_samples()[0]
    assert sample.repaired and sample.token_ids == [8, 9]
    assert sample.served_prompt_tokens == 12
    assert writer.repair_commits == 1 and writer.format_failures == 0


def test_trainable_writer_retains_memory_and_counts_a_double_format_failure():
    # No previous summary and no sections in either reply: the format gate raises.
    state = _state(11, 0)
    writer, sampler, runner = _trainable_writer(
        [("bad", (1,), (-0.1,), 11), ("still bad", (2,), (-0.2,), 11)], state)
    log = StringIO()
    assert writer.update_due([runner], log) == (1, 0)
    assert state.cursor == 0 and state.summary.text == "" and state.summary.version == 0
    assert state.writer_failures == 1 and state.writer_commits == 0
    assert writer.format_failures == 1 and writer.take_samples() == []
    assert '"ok": false' in log.getvalue()


def test_writer_ppo_update_reports_token_weighted_stats_and_steps_the_optimizer():
    policy = StubWriterPolicy()
    samples = [_sample(tokens=(1, 2), logprobs=(-float(np.log(5)),) * 2) for _ in range(3)]
    for sample in samples:
        sample.old_logprobs = list(sample.served_logprobs)
        sample.credit, sample.consuming_steps = 0.5, 4
    optimizer = torch.optim.AdamW([{"params": policy.trainable_parameters(), "lr": 1e-2}])
    cfg = SummaryPPOConfig(total_global_steps=1024, train_writer=True,
                           writer_local_minibatch=2, writer_ppo_epochs=2)
    stats = writer_ppo_update(policy, samples, cfg, optimizer, np.random.default_rng(0))
    assert stats["writer_optimizer_steps"] == 4  # 2 epochs x ceil(3/2) minibatches
    assert stats["writer_samples_local"] == 3 and stats["writer_samples_global"] == 3
    assert stats["writer_tokens"] == 2 * 2 * 3
    # The first minibatch starts at ratio 1; later ones drift only by the steps taken.
    assert 0.0 <= stats["writer_approx_kl"] < 1e-2
    assert stats["writer_clip_fraction"] == 0.0
    assert stats["writer_credit_mean"] == pytest.approx(0.5)
    assert stats["writer_consuming_steps_mean"] == pytest.approx(4.0)
    assert stats["writer_stop"] == "epochs"
    assert policy.grad_calls == 6  # 3 continuations x 2 epochs, one forward each
    assert not torch.equal(policy.weight.detach(), torch.zeros(5))


def test_writer_ppo_update_stops_at_the_global_kl_gate():
    policy = StubWriterPolicy()
    sample = _sample(tokens=(1, 2), logprobs=(-0.5, -0.5))
    sample.old_logprobs = [-9.0, -9.0]  # far from the current uniform policy
    sample.credit = 1.0
    optimizer = torch.optim.AdamW([{"params": policy.trainable_parameters(), "lr": 1e-3}])
    cfg = SummaryPPOConfig(total_global_steps=1024, train_writer=True)
    stats = writer_ppo_update(policy, [sample], cfg, optimizer, np.random.default_rng(0))
    assert stats["writer_stop"] == "global_kl_gate(epoch=0)"
    assert stats["writer_optimizer_steps"] == 1


def test_writer_ppo_update_without_samples_is_a_no_op_and_needs_the_rescore():
    policy = StubWriterPolicy()
    optimizer = torch.optim.AdamW([{"params": policy.trainable_parameters(), "lr": 1e-3}])
    cfg = SummaryPPOConfig(total_global_steps=1024, train_writer=True)
    empty = writer_ppo_update(policy, [], cfg, optimizer, np.random.default_rng(0))
    assert empty["writer_stop"] == "no_samples" and empty["writer_optimizer_steps"] == 0
    unscored = _sample()
    with pytest.raises(RuntimeError, match="torch rescore"):
        writer_ppo_update(policy, [unscored], cfg, optimizer, np.random.default_rng(0))


def test_score_writer_samples_gates_the_prompt_length_and_the_serving_gap():
    policy = StubWriterPolicy(prompt_len=11)
    sample = _sample(tokens=(1, 2), logprobs=(-float(np.log(5)),) * 2, prompt_tokens=11)
    cfg = SummaryPPOConfig(total_global_steps=1024, train_writer=True)
    log = StringIO()
    stats = score_writer_samples(policy, [sample], cfg, log, version=2)
    assert sample.old_logprobs == pytest.approx([-float(np.log(5))] * 2)
    assert sample.torch_prompt_tokens == 11
    assert stats["writer_scored_samples"] == 1
    assert stats["writer_served_torch_logp_dev"] < 1e-6
    assert json.loads(log.getvalue())["ratio_convention"] == "torch/torch"
    mismatched = _sample(prompt_tokens=99)
    with pytest.raises(RuntimeError, match="prompt length differs"):
        score_writer_samples(policy, [mismatched], cfg)
    # B-r5: a far-tail token moved 4.15 nats while its probability moved 0.194.
    # That is a diagnostic, not a catastrophic distribution change.
    tail = _sample(logprobs=(-9.0, -9.0))
    stats = score_writer_samples(policy, [tail], cfg)
    assert stats["writer_served_torch_logp_dev"] > cfg.ratio_logp_tol
    assert stats["writer_served_torch_prob_dev"] < cfg.ratio_prob_tol
    # A real mass shift still fails at the probability gate.
    tight = SummaryPPOConfig(total_global_steps=1024, train_writer=True,
                             ratio_prob_tol=0.05)
    drifted = _sample(logprobs=(-9.0, -9.0))
    with pytest.raises(RuntimeError, match="differs from the torch writer copy"):
        score_writer_samples(policy, [drifted], tight)


class TinyBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(width, width)
        self.drop = nn.Dropout(0.3)


class TinyWriter(nn.Module):
    def __init__(self, vocab=6, width=4):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList([TinyBlock(width)])
        self.lm_head = nn.Linear(width, vocab)
        self.config = SimpleNamespace(tie_word_embeddings=False)

    def forward(self, input_ids=None, attention_mask=None, use_cache=False, **kwargs):
        hidden = self.embed_tokens(input_ids)
        for block in self.layers:
            hidden = hidden + block.drop(block.self_attn.q_proj(hidden))
        return SimpleNamespace(logits=self.lm_head(hidden))


class StubProcessor:
    def __init__(self, prompt_len=5, mm_types=False):
        self.prompt_len = prompt_len
        self.mm_types = mm_types

    def __call__(self, text=None, images=None, return_tensors=None, padding=None):
        ids = torch.arange(1, self.prompt_len + 1, dtype=torch.long)[None]
        batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if self.mm_types:
            batch["mm_token_type_ids"] = torch.ones_like(ids)
        return batch


class RopeIndexWriter(TinyWriter):
    """Reproduces Qwen3.5 get_rope_index masking the modality ids by the mask."""

    def forward(self, input_ids=None, attention_mask=None, mm_token_type_ids=None,
                use_cache=False, **kwargs):
        if mm_token_type_ids is not None:
            mm_token_type_ids[0][attention_mask[0].bool()]
        return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                               use_cache=use_cache, **kwargs)


def _tiny_writer_policy(monkeypatch, prompt_len=5):
    torch.manual_seed(0)
    model = TinyWriter()
    monkeypatch.setattr(writer_ppo, "apply_template", lambda processor, messages, flag: "prompt")
    policy = WriterPolicy(model, StubProcessor(prompt_len),
                          LoraConfig(rank=2, alpha=4.0, dropout=0.0),
                          torch.float32, torch.device("cpu"))
    policy.model.eval()
    return policy


def test_writer_policy_scores_exactly_the_continuation_positions(monkeypatch):
    policy = _tiny_writer_policy(monkeypatch)
    tokens = [2, 3, 4]
    logprobs, entropy, prompt_len = policy.score([], [_frame(0)], tokens)
    assert prompt_len == 5 and logprobs.shape == (3,) and entropy.shape == (3,)
    inputs, _, ids = policy.inputs([], [_frame(0)], tokens)
    with torch.no_grad():
        full = policy.model(**inputs, use_cache=False).logits[0].float()
    expected = torch.log_softmax(full[4:7], dim=-1).gather(-1, ids[:, None]).squeeze(-1)
    assert torch.allclose(logprobs, expected, atol=1e-6)
    assert all(p.grad is None for p in policy.trainable_parameters())


def test_writer_policy_backward_reaches_only_the_lora_tensors(monkeypatch):
    policy = _tiny_writer_policy(monkeypatch)
    logprobs, entropy, _ = policy.score([], [_frame(0)], [2, 3], grad=True)
    (logprobs.mean() - 0.01 * entropy.mean()).backward()
    trainable = policy.trainable_parameters()
    assert trainable and all(p.grad is not None for p in trainable)
    assert all(torch.isfinite(p.grad).all() for p in trainable)
    frozen = [p for p in policy.model.parameters() if not p.requires_grad]
    assert frozen and all(p.grad is None for p in frozen)
    audit = policy.audit()
    assert audit["unexpected_trainable"] == []
    assert audit["lora_tensors"] == len(trainable)


def test_bf16_writer_scores_match_serialized_merged_weights_after_updates(monkeypatch, tmp_path):
    """Regression for r3: additive scoring is not the checkpoint's BF16 policy."""
    from safetensors import safe_open
    from vlm_miniworld_lora_ppo.ppo_vllm import export_merged_weights

    torch.manual_seed(19)
    model = TinyWriter().to(torch.bfloat16).eval()
    # Qwen's LoRA target projections have no bias.
    model.layers[0].self_attn.q_proj = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    policy = WriterPolicy(model, StubProcessor(5), LoraConfig(rank=2, alpha=4),
                          torch.bfloat16, torch.device("cpu"))
    monkeypatch.setattr(writer_ppo, "apply_template", lambda *args: "prompt")
    with torch.no_grad():
        model.layers[0].self_attn.q_proj.lora_B.normal_(std=0.1)
    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=0.01)
    for update in range(2):
        optimizer.zero_grad()
        lp, entropy, _ = policy.score([], [_frame()], [2, 3, 4], grad=True)
        (-lp.mean() - 0.01 * entropy.mean()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in policy.trainable_parameters())
        optimizer.step()
        destination = tmp_path / f"v{update}"
        export_merged_weights(policy, tmp_path, destination, shards=1)
        weights = {}
        for shard in destination.glob("*.safetensors"):
            with safe_open(shard, framework="pt", device="cpu") as archive:
                weights.update({key: archive.get_tensor(key) for key in archive.keys()})
        reference = TinyWriter().to(torch.bfloat16).eval()
        reference.layers[0].self_attn.q_proj = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
        reference.load_state_dict(weights, strict=True)
        inputs, prompt_len, ids = policy.inputs([], [_frame()], [2, 3, 4])
        with torch.no_grad():
            logits = reference(**inputs).logits[0, prompt_len - 1:prompt_len + 2].float()
            expected = logits.log_softmax(-1).gather(-1, ids[:, None]).squeeze(-1)
        current, _, _ = policy.score([], [_frame()], [2, 3, 4])
        assert torch.equal(current, expected)
        module = model.layers[0].self_attn.q_proj
        module.forward_mode = "additive"
        additive, _, _ = policy.score([], [_frame()], [2, 3, 4])
        assert not torch.equal(additive, expected)
        module.forward_mode = "merged"
    assert policy.audit()["lora_forward_mode"] == "merged"


def test_checkpointing_audit_reads_hf_wrapper_property():
    model = TinyWriter()
    model.gradient_checkpointing_enable = lambda **kwargs: setattr(
        model, "is_gradient_checkpointing", True)
    record = _enable_checkpointing(model)
    assert record["gradient_checkpointing"] is True


def test_checkpointing_helper_zeroes_dropout_and_enables_training_mode():
    model = TinyWriter()
    model.eval()
    record = _enable_checkpointing(model)
    assert record["training_mode"] is True
    assert record["dropout_modules_zeroed"] == 1
    assert all(m.p == 0.0 for m in model.modules() if isinstance(m, nn.Dropout))


class FakeReloadSampler:
    def __init__(self, rows):
        self.rows = list(rows)
        self.reloads = []
        self.llm = object()
        self.committed = []
        self.rejected = []
        self.policy_version = 0

    def generate_scored(self, requests, temperature, seed=None,
                        validation_request=False):
        assert temperature == 0.0
        assert validation_request is True
        return [self.rows.pop(0)]

    def reload(self, weights_dir, version):
        self.reloads.append(version)
        return {"seconds": 0.1, "policy_version": version, "engine_unchanged": True,
                "allocated_delta_gib": 0.0, "free_delta_gib": 0.0,
                "memory_after": {"allocated_gib": 1.0}}

    def commit_reload(self, version):
        self.committed.append(version)
        self.policy_version = version

    def reject_reload(self, reason):
        self.rejected.append(reason)


class StubStageLog:
    def __init__(self):
        self.marks = []

    @contextmanager
    def stage(self, name, **kwargs):
        yield

    def mark(self, name, **kwargs):
        self.marks.append(name)


def _mock_exact_weights(monkeypatch):
    calls = []

    def verify(*args):
        calls.append(None)
        return {"pass": len(calls) % 2 == 0, "matched": int(len(calls) % 2 == 0),
                "targets": 1, "expected_sha256": "new",
                "served_sha256": "old" if len(calls) % 2 else "new"}

    monkeypatch.setattr(writer_ppo, "verify_served_lora_weights", verify)


def _reload_case(monkeypatch, tmp_path, served, previous, require_change=True,
                 diag_group=None):
    _mock_exact_weights(monkeypatch)
    policy = StubWriterPolicy(prompt_len=11)
    row = {"text": GOOD, "token_ids": [1, 2], "logprobs": list(served),
           "prompt_tokens": 11, "finish_reason": "stop"}
    sampler = FakeReloadSampler([row])
    monkeypatch.setattr(writer_ppo, "_publish_weights",
                        lambda *a, **k: {"dir": str(tmp_path), "tag": "v1",
                                         "verification": {"shards": 1, "tensors": 1,
                                                          "bytes_on_disk": 1},
                                         "pruned": 0})
    fixed = {"messages": [], "images": [_frame(0)], "token_ids": [1, 2]}
    cfg = SummaryPPOConfig(total_global_steps=1024, train_writer=True)
    log = StringIO()
    result = sync_writer_weights(policy, sampler, tmp_path, tmp_path, 1, cfg,
                                 torch.device("cpu"), fixed, previous, StubStageLog(),
                                 log, logger=lambda message: None,
                                 require_change=require_change, diag_group=diag_group)
    return result, sampler, json.loads(log.getvalue())


def test_writer_reload_waits_on_cpu_before_short_learner_verdict(monkeypatch, tmp_path):
    calls = []
    group = object()
    monkeypatch.setattr(writer_ppo, "_diag_barrier",
                        lambda g, log, timeout: calls.append(("arrival", g)))
    monkeypatch.setattr(writer_ppo, "_allreduce",
                        lambda tensor: calls.append(("verdict", None)))
    current = -float(np.log(5))
    result, sampler, row = _reload_case(
        monkeypatch, tmp_path, [current] * 2, None, require_change=False,
        diag_group=group)
    assert calls == [("arrival", group), ("verdict", None)]
    assert row["passed"] and sampler.committed == [1]


def test_writer_reload_accepts_a_previous_parity_row_stored_as_lists(monkeypatch, tmp_path):
    torch.manual_seed(0)
    current = -float(np.log(5))
    previous = {"token_ids": [1, 2], "served_logprobs": [current - 0.01] * 2,
                "torch_logprobs": [current - 0.01] * 2}
    result, sampler, row = _reload_case(monkeypatch, tmp_path, [current] * 2, previous)
    assert sampler.committed == [1] and not sampler.rejected
    assert result["parity"]["ids_unchanged"] is True
    assert result["parity"]["change"]["checked"] is True
    assert row["passed"] is True


def test_writer_reload_treats_a_tail_logp_spike_as_diagnostic(monkeypatch, tmp_path):
    """B-r5 hit 4.15 nats on a token whose probability moved only 0.194."""
    previous = {"token_ids": [1, 2], "served_logprobs": [-1.6] * 2,
                "torch_logprobs": [-1.6] * 2}
    result, sampler, row = _reload_case(monkeypatch, tmp_path, [-9.0, -9.0], previous)
    assert row["passed"] and sampler.committed == [1]
    assert result["parity"]["logp_max"] > 3.0
    assert result["parity"]["prob_max"] < 0.8


def test_writer_reload_rejects_a_served_probability_mass_gap(monkeypatch, tmp_path):
    _mock_exact_weights(monkeypatch)
    policy = StubWriterPolicy(prompt_len=11)
    row = {"text": GOOD, "token_ids": [4, 3], "logprobs": [-9.0, -9.0],
           "prompt_tokens": 11, "finish_reason": "stop"}
    sampler = FakeReloadSampler([row])
    monkeypatch.setattr(writer_ppo, "_publish_weights",
                        lambda *a, **k: {"dir": str(tmp_path), "tag": "v1",
                                         "verification": {"shards": 1, "tensors": 1,
                                                          "bytes_on_disk": 1},
                                         "pruned": 0})
    previous = {"token_ids": [1, 2], "served_logprobs": [-1.6, -1.6],
                "torch_logprobs": [-1.6, -1.6]}
    cfg = SummaryPPOConfig(total_global_steps=1024, train_writer=True,
                           ratio_prob_tol=0.1)
    with pytest.raises(RuntimeError, match="writer weight sync"):
        sync_writer_weights(policy, sampler, tmp_path, tmp_path, 1, cfg,
                            torch.device("cpu"),
                            {"messages": [], "images": [_frame(0)], "token_ids": [1, 2]},
                            previous, StubStageLog(), StringIO(),
                            logger=lambda message: None, require_change=True)
    assert sampler.committed == []


def test_writer_reload_requires_exact_weights_even_when_greedy_ids_change(monkeypatch, tmp_path):
    _mock_exact_weights(monkeypatch)
    policy = StubWriterPolicy(prompt_len=11)
    row = {"text": GOOD, "token_ids": [4, 3], "logprobs": [-float(np.log(5))] * 2,
           "prompt_tokens": 11, "finish_reason": "stop"}
    sampler = FakeReloadSampler([row])
    monkeypatch.setattr(writer_ppo, "_publish_weights",
                        lambda *a, **k: {"dir": str(tmp_path), "tag": "v1",
                                         "verification": {"shards": 1, "tensors": 1,
                                                          "bytes_on_disk": 1},
                                         "pruned": 0})
    previous = {"token_ids": [1, 2], "served_logprobs": [-1.6, -1.6],
                "torch_logprobs": [-1.6, -1.6]}
    cfg = SummaryPPOConfig(total_global_steps=1024, train_writer=True)
    result = sync_writer_weights(policy, sampler, tmp_path, tmp_path, 1, cfg,
                                 torch.device("cpu"),
                                 {"messages": [], "images": [_frame(0)], "token_ids": [1, 2]},
                                 previous, StubStageLog(), StringIO(),
                                 logger=lambda message: None, require_change=True)
    assert result["parity"]["ids_unchanged"] is False
    assert result["parity"]["change"] == {"checked": False,
                                          "reason": "greedy continuation changed"}
    assert sampler.committed == [1]


def test_a_rank_without_credited_samples_still_joins_every_writer_collective(monkeypatch):
    """Unequal commit counts must not desynchronise the writer minibatch loop."""
    policy = StubWriterPolicy()
    seen = []

    def fake_allreduce(tensor, op=dist.ReduceOp.SUM):
        seen.append((tensor.numel(), op))
        if op == dist.ReduceOp.MAX:
            tensor.fill_(2)          # the busiest rank plans 2 minibatches
        elif tensor.numel() == 1:
            tensor += 2              # the other rank contributes 2 samples per batch
        return tensor

    def fake_sync(target):
        for param in target.trainable_parameters():
            if param.grad is None:
                param.grad = torch.zeros_like(param)

    monkeypatch.setattr(writer_ppo, "_world", lambda: 2)
    monkeypatch.setattr(writer_ppo, "_allreduce", fake_allreduce)
    monkeypatch.setattr(writer_ppo, "_sync_gradients", fake_sync)
    optimizer = torch.optim.AdamW([{"params": policy.trainable_parameters(), "lr": 1e-3}])
    cfg = SummaryPPOConfig(total_global_steps=1024, train_writer=True,
                           writer_local_minibatch=2, writer_ppo_epochs=2)
    stats = writer_ppo_update(policy, [], cfg, optimizer, np.random.default_rng(0))
    assert stats["writer_samples_local"] == 0 and stats["writer_samples_global"] == 2
    assert stats["writer_optimizer_steps"] == 4      # 2 epochs x the agreed 2 batches
    assert stats["writer_stop"] == "epochs"
    assert policy.grad_calls == 0
    # counted, planned, then (global_n, sums) per batch: 2 + 4 * 2 collectives.
    assert len(seen) == 10
    assert seen[1][1] == dist.ReduceOp.MAX


class StubActorModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = LoRALinear(nn.Linear(3, 3), rank=2, alpha=4.0, dropout=0.0)


class StubActorPolicy:
    """LoRA on one projection plus a value head, without loading any weights."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.model = StubActorModel()
        self.value_head = nn.Linear(3, 1)

    def lora_parameters(self):
        return [p for n, p in self.model.named_parameters()
                if p.requires_grad and (".lora_A" in n or ".lora_B" in n)]

    def trainable_parameters(self):
        return self.lora_parameters() + list(self.value_head.parameters())

    def forward_histories(self, histories, group_chunk=8):
        features = torch.ones(len(histories), 3)
        return PolicyOutput(logits=self.model.proj(features),
                            value=self.value_head(features).squeeze(-1),
                            hidden=features)


def test_variant_b_trains_only_the_critic_and_never_trips_the_kl_gate():
    torch.manual_seed(0)

    def batch():
        items = [_transition(cursor=i, advantage=float(i + 1)) for i in range(4)]
        for item in items:
            item.returns = 1.0
            item.old_logprob = -20.0   # a ratio this large trips the gate when trainable
        return items

    frozen = StubActorPolicy()
    freeze_actor_policy(frozen)
    adapters = [p for n, p in frozen.model.named_parameters()
                if ".lora_A" in n or ".lora_B" in n]
    assert [p.requires_grad for p in adapters] == [False, False]
    assert frozen.lora_parameters() == []      # so the optimizer holds the critic only
    assert frozen.model.proj.lora_enabled is False
    lora_before = frozen.model.proj.lora_B.detach().clone()
    value_before = frozen.value_head.weight.detach().clone()
    optimizer = torch.optim.AdamW([{"params": frozen.trainable_parameters(), "lr": 1e-2}])
    cfg = SummaryPPOConfig(total_global_steps=1024, train_actor=False, train_writer=True,
                           ppo_epochs=2, local_minibatch=4, microbatch=2)
    stats = _ppo_update(frozen, batch(), cfg, optimizer, np.random.default_rng(0),
                        train_actor=False)
    assert stats["actor_policy_trainable"] is False
    assert stats["stop"] == "epochs" and stats["optimizer_steps"] == 2
    assert not torch.equal(frozen.value_head.weight, value_before)
    assert torch.equal(frozen.model.proj.lora_B, lora_before)
    assert frozen.model.proj.lora_B.grad is None
    assert stats["value_loss"] > 0.0

    trainable = StubActorPolicy()
    gate_optimizer = torch.optim.AdamW(
        [{"params": trainable.trainable_parameters(), "lr": 1e-2}])
    gate_cfg = SummaryPPOConfig(total_global_steps=1024, ppo_epochs=2,
                                local_minibatch=4, microbatch=2)
    gated = _ppo_update(trainable, batch(), gate_cfg, gate_optimizer,
                        np.random.default_rng(0), train_actor=True)
    assert gated["actor_policy_trainable"] is True
    assert gated["stop"] == "global_kl_gate(epoch=0)" and gated["optimizer_steps"] == 1
    assert trainable.model.proj.lora_B.grad is not None

def test_writer_inputs_extend_modality_type_ids_with_the_continuation(monkeypatch):
    """The appended continuation must lengthen every per-token tensor."""
    torch.manual_seed(0)
    monkeypatch.setattr(writer_ppo, "apply_template",
                        lambda processor, messages, flag: "prompt")
    policy = WriterPolicy(RopeIndexWriter(), StubProcessor(5, mm_types=True),
                          LoraConfig(rank=2, alpha=4.0, dropout=0.0),
                          torch.float32, torch.device("cpu"))
    tokens = [2, 3, 4]
    inputs, prompt_len, ids = policy.inputs([], [_frame(0)], tokens)
    length = inputs["input_ids"].shape[1]
    assert prompt_len == 5 and length == 8
    for key in ("attention_mask", "mm_token_type_ids"):
        assert inputs[key].shape[1] == length, key
    assert torch.equal(inputs["mm_token_type_ids"][0, prompt_len:],
                       torch.zeros(len(tokens), dtype=inputs["mm_token_type_ids"].dtype))
    assert torch.equal(inputs["mm_token_type_ids"][0, :prompt_len],
                       torch.ones(prompt_len, dtype=inputs["mm_token_type_ids"].dtype))
    logprobs, entropy, _ = policy.score([], [_frame(0)], tokens, grad=True)
    (logprobs.mean() - 0.01 * entropy.mean()).backward()
    trainable = policy.trainable_parameters()
    assert trainable and all(p.grad is not None for p in trainable)


def test_writer_reload_accepts_gap_drift_only_with_exact_weight_match(monkeypatch, tmp_path):
    current = -float(np.log(5))
    previous = {"token_ids": [1, 2], "served_logprobs": [current - .1, current + .1],
                "torch_logprobs": [current + .1, current - .1]}
    result, sampler, row = _reload_case(monkeypatch, tmp_path, [current] * 2, previous)
    assert result["parity"]["change"]["cosine"] < .5
    assert result["weights"]["pass"] and sampler.committed == [1]
    assert result["parity"]["change_gate"] == "diagnostic_only_exact_weights_required"


@pytest.mark.parametrize("kind", ["stale", "noop", "missing"])
def test_writer_reload_rejects_unverified_weights(monkeypatch, tmp_path, kind):
    def install(mp):
        def verify(*args):
            if kind == "missing":
                raise ValueError("no served parameter")
            return {"pass": kind == "noop", "matched": int(kind == "noop"),
                    "targets": 1, "expected_sha256": "new", "served_sha256": "old"}
        mp.setattr(writer_ppo, "verify_served_lora_weights", verify)
    monkeypatch.setattr(__import__(__name__, fromlist=["x"]), "_mock_exact_weights", install)
    previous = {"token_ids": [1, 2], "served_logprobs": [-1.6, -1.6],
                "torch_logprobs": [-1.6, -1.6]}
    with pytest.raises(RuntimeError, match="writer weight sync"):
        _reload_case(monkeypatch, tmp_path, [-1.6, -1.6], previous)
