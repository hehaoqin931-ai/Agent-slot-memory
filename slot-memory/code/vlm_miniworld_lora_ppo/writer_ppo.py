"""Writer-side PPO for the trainable-summary variants.

Variant A trains the actor LoRA and the writer LoRA together; variant B freezes
the actor policy (its critic stays trainable) and trains the writer alone. The
writer's action is its whole sampled continuation, and its credit is the mean
normalised actor advantage of the transitions that consumed the committed
summary, matched on ``(episode, task_id, cursor)``. Importance ratios are
torch/torch: the torch writer copy rescores every sampled sequence before any
optimizer step, and the served log-probs are kept as evidence only. The value
head is shared with the actor and is updated by the actor/critic pass, never here.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from .policy import (LoRALinear, _to_device, freeze_all, inject_lora,
                     load_model_and_processor)
from .serving import TrainableVllmSummarySampler
from .served_weights import verify_served_lora_weights
from .summary_ppo import (SummaryPPOConfig, _allreduce, _change_consistency, _diag_barrier,
                          _fixed_writer_request, _publish_weights, _rank,
                          _sync_gradients, _world)
from .vlm_backend import apply_template, cuda_memory_state


class WriterPolicy(nn.Module):
    """HF copy of the summariser checkpoint with language-side LoRA.

    Scoring is one continuation per forward, never padded: Qwen3.5 mixes gated
    delta-net blocks with full attention, and a pad run shifts position ids and
    recurrent state, so the same sequence scored in different company drifts.
    """

    def __init__(self, model: nn.Module, processor, lora, dtype: torch.dtype,
                 device: torch.device):
        super().__init__()
        self.model = model
        self.processor = processor
        self.dtype = dtype
        self.device = device
        freeze_all(model)
        self.lora_audit = inject_lora(model, lora)
        # Score/train the exact BF16 effective weight exported to vLLM. The
        # additive path rounds base(x) and the LoRA output separately; exporting
        # rounds base.weight + B@A before matmul. They diverge after the first
        # nonzero writer update and invalidate the reload-direction parity gate.
        for module in self.model.modules():
            if isinstance(module, LoRALinear):
                module.forward_mode = "merged"

    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for name, p in self.model.named_parameters()
                if p.requires_grad and (".lora_A" in name or ".lora_B" in name)]

    def trainable_parameters(self) -> list[nn.Parameter]:
        return self.lora_parameters()

    def audit(self) -> dict:
        named = dict(self.model.named_parameters())
        lora = [n for n, p in named.items()
                if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
        return {**self.lora_audit, "lora_tensors": len(lora),
                "lora_params": int(sum(named[n].numel() for n in lora)),
                "lora_forward_mode": "merged",
                "unexpected_trainable": [n for n, p in named.items()
                                         if p.requires_grad and n not in set(lora)]}

    def inputs(self, messages, images, token_ids):
        from PIL import Image

        text = apply_template(self.processor, messages, False)
        pils = [Image.fromarray(np.ascontiguousarray(frame, np.uint8)) for frame in images]
        batch = self.processor(text=[text], images=[pils], return_tensors="pt",
                               padding=False)
        prompt_len = int(batch["input_ids"].shape[1])
        ids = torch.tensor([int(token) for token in token_ids], dtype=torch.long)
        if ids.numel() == 0:
            raise ValueError("writer continuation has no tokens to score")
        batch["input_ids"] = torch.cat([batch["input_ids"], ids[None]], dim=1)
        mask = batch.get("attention_mask")
        if mask is None:
            mask = torch.ones_like(batch["input_ids"])
        batch["attention_mask"] = torch.cat(
            [mask, torch.ones(1, ids.numel(), dtype=mask.dtype)], dim=1)
        # Qwen3.5 masks the per-token modality ids with the attention mask inside
        # get_rope_index, so a continuation appended only to input_ids raises
        # IndexError there. Continuation tokens are text (type 0).
        types = batch.get("mm_token_type_ids")
        if types is not None:
            batch["mm_token_type_ids"] = torch.cat(
                [types, torch.zeros(1, ids.numel(), dtype=types.dtype)], dim=1)
        return _to_device(batch, self.device, self.dtype), prompt_len, ids.to(self.device)

    def score(self, messages, images, token_ids, grad: bool = False):
        """Per-token log-probs and entropy of an already-sampled continuation."""
        inputs, prompt_len, ids = self.inputs(messages, images, token_ids)
        context = torch.enable_grad() if grad else torch.no_grad()
        with context:
            out = self.model(**inputs, use_cache=False)
            stop = prompt_len - 1 + ids.numel()
            logits = out.logits[0, prompt_len - 1:stop].float()
            logprobs = torch.log_softmax(logits, dim=-1)
            token_lp = logprobs.gather(-1, ids[:, None]).squeeze(-1)
            entropy = -(logprobs.exp() * logprobs).sum(-1)
        return token_lp, entropy, prompt_len


def _enable_checkpointing(model: nn.Module) -> dict:
    """Active gradient checkpointing without stochastic scoring.

    HF only checkpoints in ``training`` mode, so the model is switched to train;
    every dropout probability is zeroed first, otherwise the rescore and the
    PPO forward would see different masks and the ratio would carry that noise.
    """
    zeroed = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
            zeroed += 1
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    model.train()
    return {"gradient_checkpointing": bool(getattr(model, "is_gradient_checkpointing",
                                                    getattr(model, "gradient_checkpointing", False))),
            "training_mode": bool(model.training), "dropout_modules_zeroed": zeroed}


def build_writer_policy(cfg, device=None) -> tuple[WriterPolicy, dict]:
    device = torch.device(device or cfg.device)
    model, processor, used = load_model_and_processor(cfg)
    policy = WriterPolicy(model, processor, cfg.lora, getattr(torch, cfg.dtype), device)
    policy.to(device)
    policy.model.eval()
    checkpointing = {"gradient_checkpointing": False, "training_mode": False}
    if cfg.gradient_checkpointing:
        checkpointing = _enable_checkpointing(policy.model)
    return policy, {"model_class": used, "processor_class": type(processor).__name__,
                    "lora": policy.audit(), **checkpointing}


def assign_writer_credit(samples, transitions) -> list:
    """Credit = mean normalised advantage of the transitions that read this summary.

    Call after the actor update has normalised advantages in place. A sample with
    no consuming transition in this rollout (the bootstrap write at the rollout
    end, a failed write, or a summary still being read from a previous update)
    gets no credit and is excluded from the writer batch rather than trained on 0.
    """
    index: dict[tuple, list[float]] = {}
    for item in transitions:
        key = (int(item.episode), int(item.task_id), int(item.cursor))
        index.setdefault(key, []).append(float(item.advantage))
    credited = []
    for sample in samples:
        advantages = index.get(sample.key)
        if not advantages:
            sample.consuming_steps = 0
            sample.credit = 0.0
            continue
        sample.consuming_steps = len(advantages)
        sample.credit = float(np.mean(advantages))
        credited.append(sample)
    return credited


def score_writer_samples(policy: WriterPolicy, samples, cfg: SummaryPPOConfig,
                         log=None, version: int = 0) -> dict:
    """Torch rescore of every sampled continuation, before any optimizer step."""
    started = time.time()
    deviations, prob_deviations = [], []
    for sample in samples:
        logprobs, _entropy, prompt_len = policy.score(
            sample.messages, sample.images, sample.token_ids, grad=False)
        torch_lp = logprobs.detach().cpu().float()
        served_lp = torch.tensor(sample.served_logprobs, dtype=torch.float32)
        if prompt_len != int(sample.served_prompt_tokens):
            raise RuntimeError(
                "writer prompt length differs between vLLM "
                f"({sample.served_prompt_tokens}) and torch ({prompt_len}); the "
                "scored sequence is not the one that was served")
        if served_lp.shape != torch_lp.shape or not (
                torch.isfinite(served_lp).all() and torch.isfinite(torch_lp).all()):
            raise RuntimeError("invalid or non-finite writer serving/HF scores")
        sample.old_logprobs = torch_lp.tolist()
        sample.torch_prompt_tokens = prompt_len
        delta = (served_lp - torch_lp).abs()
        deviations.append(delta)
        prob_deviations.append(float((served_lp.exp() - torch_lp.exp()).abs().max()))
        if log is not None:
            log.write(json.dumps({
                "episode": sample.episode, "task_id": sample.task_id,
                "cursor": sample.cursor, "writer_policy_version": version,
                "tokens": len(sample.token_ids), "prompt_tokens": prompt_len,
                "served_prompt_tokens": sample.served_prompt_tokens,
                "served_logprobs": sample.served_logprobs,
                "old_logprobs": sample.old_logprobs,
                "ratio_convention": "torch/torch",
                "repaired": sample.repaired, "changed": sample.changed,
                "finish_reason": sample.finish_reason,
                "source": "HF writer learner before optimizer update"}) + "\n")
    if log is not None:
        log.flush()
    delta = torch.cat(deviations) if deviations else torch.zeros(1)
    stats = {"writer_scored_samples": len(samples),
             "writer_served_torch_logp_dev": float(delta.max()),
             "writer_served_torch_logp_p99": float(torch.quantile(delta, 0.99)),
             "writer_served_torch_logp_mean": float(delta.mean()),
             "writer_served_torch_prob_dev": max(prob_deviations) if prob_deviations else 0.0,
             "writer_score_seconds": round(time.time() - started, 3)}
    # Same catastrophic-only guard as the actor: ratios are torch/torch, so the
    # residual cross-backend gap is a diagnostic, not a correctness term. The
    # gate fires on probability mass: a far-tail token can move several nats
    # while its probability stays negligible (B-r5: 4.15 nats, 0.194 prob).
    if stats["writer_served_torch_prob_dev"] > cfg.ratio_prob_tol:
        raise RuntimeError(
            "vLLM writer distribution differs from the torch writer copy: max "
            f"|delta prob| = {stats['writer_served_torch_prob_dev']:.4f} "
            f"(limit {cfg.ratio_prob_tol}), max |delta log-prob| = "
            f"{stats['writer_served_torch_logp_dev']:.4f} (diagnostic only)")
    return stats


def writer_ppo_update(policy: WriterPolicy, samples, cfg: SummaryPPOConfig,
                      optimizer, rng: np.random.Generator) -> dict:
    """Token-level clipped PPO on the writer, with the actor's normalised credit."""
    empty = {"writer_samples_local": 0, "writer_samples_global": 0,
             "writer_optimizer_steps": 0, "writer_approx_kl": 0.0,
             "writer_clip_fraction": 0.0, "writer_entropy": 0.0,
             "writer_policy_loss": 0.0, "writer_tokens": 0,
             "writer_credit_mean": 0.0, "writer_credit_std": 0.0,
             "writer_consuming_steps_mean": 0.0, "writer_stop": "no_samples"}
    if any(sample.old_logprobs is None for sample in samples):
        raise RuntimeError("writer PPO needs the torch rescore before the optimizer")
    device = policy.device
    world = _world()
    credits = np.asarray([sample.credit for sample in samples], dtype=np.float64)
    stats = {**empty, "writer_samples_local": len(samples),
             "writer_credit_mean": float(credits.mean()) if credits.size else 0.0,
             "writer_credit_std": float(credits.std()) if credits.size else 0.0,
             "writer_consuming_steps_mean": float(np.mean(
                 [sample.consuming_steps for sample in samples])) if samples else 0.0,
             "writer_stop": "epochs"}
    counted = torch.tensor([len(samples)], device=device, dtype=torch.float64)
    _allreduce(counted)
    stats["writer_samples_global"] = int(counted.item())
    if stats["writer_samples_global"] == 0:
        return {**stats, "writer_stop": "no_samples"}
    # Ranks commit different numbers of summaries, so the minibatch count must be
    # agreed before the loop: a rank that runs out still joins every collective
    # with an empty group, and the synchronised gradient makes its step identical.
    local_batches = (len(samples) + cfg.writer_local_minibatch - 1) // cfg.writer_local_minibatch
    planned = torch.tensor([local_batches], device=device, dtype=torch.float64)
    _allreduce(planned, op=dist.ReduceOp.MAX)
    kl_rows, clip_rows, entropy_rows, loss_rows, token_rows = [], [], [], [], []
    total = len(samples)
    for epoch in range(cfg.writer_ppo_epochs):
        order = rng.permutation(total)
        for batch in range(int(planned.item())):
            begin = batch * cfg.writer_local_minibatch
            group = [samples[int(i)] for i in order[begin:begin + cfg.writer_local_minibatch]]
            local_n = len(group)
            global_n_tensor = torch.tensor([local_n], device=device, dtype=torch.float64)
            _allreduce(global_n_tensor)
            global_n = max(1.0, float(global_n_tensor.item()))
            optimizer.zero_grad(set_to_none=True)
            sums = torch.zeros(5, device=device, dtype=torch.float64)
            for sample in group:
                logprobs, entropy, _prompt = policy.score(
                    sample.messages, sample.images, sample.token_ids, grad=True)
                old_lp = torch.tensor(sample.old_logprobs, device=device,
                                      dtype=logprobs.dtype)
                advantage = float(sample.credit)
                ratio = torch.exp(logprobs - old_lp)
                p_loss = -torch.minimum(
                    ratio * advantage,
                    torch.clamp(ratio, 1 - cfg.writer_clip, 1 + cfg.writer_clip) * advantage)
                # One mean-over-tokens loss per continuation, scaled to the exact
                # global mean over continuations even when ranks hold unequal counts.
                loss = (p_loss.mean() - cfg.writer_entropy_coef * entropy.mean()) \
                    * (world / global_n)
                loss.backward()
                with torch.no_grad():
                    approx_kl = (ratio - 1.0) - torch.log(ratio.clamp_min(1e-12))
                    clipped = (ratio - 1.0).abs() > cfg.writer_clip
                    sums += torch.tensor([
                        approx_kl.sum().item(), clipped.sum().item(),
                        entropy.sum().item(), p_loss.sum().item(),
                        logprobs.numel()], device=device, dtype=torch.float64)
            _sync_gradients(policy)
            torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(),
                                           cfg.writer_max_grad_norm)
            optimizer.step()
            _allreduce(sums)
            tokens = max(1.0, float(sums[4]))
            global_kl = float(sums[0] / tokens)
            stats["writer_optimizer_steps"] += 1
            kl_rows.append(global_kl)
            clip_rows.append(float(sums[1] / tokens))
            entropy_rows.append(float(sums[2] / tokens))
            loss_rows.append(float(sums[3] / tokens))
            token_rows.append(int(sums[4]))
            if global_kl > 1.5 * cfg.writer_target_kl:
                stats["writer_stop"] = f"global_kl_gate(epoch={epoch})"
                break
        if stats["writer_stop"] != "epochs":
            break
    stats["writer_approx_kl"] = float(np.mean(kl_rows)) if kl_rows else 0.0
    stats["writer_clip_fraction"] = float(np.mean(clip_rows)) if clip_rows else 0.0
    stats["writer_entropy"] = float(np.mean(entropy_rows)) if entropy_rows else 0.0
    stats["writer_policy_loss"] = float(np.mean(loss_rows)) if loss_rows else 0.0
    stats["writer_tokens"] = int(sum(token_rows))
    return stats


def writer_parity_baseline(sampler: TrainableVllmSummarySampler, policy: WriterPolicy,
                           env_cfg, cfg: SummaryPPOConfig) -> dict:
    """One fixed writer request and its greedy continuation, replayed every swap.

    The continuation is re-generated greedily after each reload and the *served*
    ids are scored by torch, so the parity check never depends on a sampling flip.
    """
    messages, images = _fixed_writer_request(env_cfg, cfg)
    row = sampler.generate_scored([(messages, images)], temperature=0.0,
                                  seed=cfg.seed * 7919 + 13)[0]
    logprobs, _entropy, prompt_len = policy.score(messages, images, row["token_ids"])
    if prompt_len != int(row["prompt_tokens"]):
        raise RuntimeError(
            f"fixed writer prompt length differs: vLLM {row['prompt_tokens']} vs "
            f"torch {prompt_len}")
    return {"messages": messages, "images": images, "token_ids": row["token_ids"],
            "served_logprobs": torch.tensor(row["logprobs"], dtype=torch.float32),
            "torch_logprobs": logprobs.detach().cpu().float(),
            "prompt_tokens": prompt_len}


def sync_writer_weights(policy: WriterPolicy, sampler: TrainableVllmSummarySampler,
                        model_path, stage_root, version: int, cfg: SummaryPPOConfig,
                        device, fixed: dict, previous: dict | None, stage_log,
                        reload_log, logger=print, require_change: bool = False,
                        diag_group=None) -> dict:
    """Export, hot-swap, verify and commit the writer weights on every rank.

    Every LoRA target must match the actual export exactly before publication.
    Catastrophic probability gaps still fail. Cross-backend change cosine is
    diagnostic: backend-gap drift can dominate the small update being compared.
    A changed greedy continuation alone is not proof of a correct weight load.
    """
    local: dict = {"ok": True, "reason": None, "reload": None, "parity": None,
                   "export": None}
    if previous is not None:
        # The baseline carries tensors, a committed parity row carries lists.
        previous = {**previous,
                    "served_logprobs": torch.as_tensor(previous["served_logprobs"],
                                                       dtype=torch.float32),
                    "torch_logprobs": torch.as_tensor(previous["torch_logprobs"],
                                                      dtype=torch.float32)}
    try:
        export_started = time.time()
        export = _publish_weights(policy, model_path, stage_root, version, stage_log,
                                  cfg.keep_merged_versions, stage_name="writer_export")
        local["export"] = {"dir": export["dir"], "tag": export["tag"],
                           "shards": export["verification"]["shards"],
                           "tensors": export["verification"]["tensors"],
                           "bytes_on_disk": export["verification"]["bytes_on_disk"],
                           "pruned": export["pruned"],
                           "seconds": round(time.time() - export_started, 3)}
        targets = policy.lora_audit["targets"]
        with stage_log.stage("writer_weights_before", update=version):
            weights_before = verify_served_lora_weights(sampler.llm, export["dir"], targets)
        with stage_log.stage("writer_reload", update=version, weights_dir=export["dir"]):
            local["reload"] = sampler.reload(export["dir"], version)
        with stage_log.stage("writer_weights_after", update=version):
            weights_after = verify_served_lora_weights(sampler.llm, export["dir"], targets)
        local["weights"] = {**weights_after,
                            "served_sha256_before": weights_before["served_sha256"],
                            "content_changed": weights_before["served_sha256"] !=
                                               weights_after["served_sha256"]}
        if not weights_after["pass"]:
            raise RuntimeError("writer served weights differ from export: "
                               f"matched {weights_after['matched']}/{weights_after['targets']}")
        if require_change and not local["weights"]["content_changed"]:
            raise RuntimeError("writer reload was a content no-op; exported BF16 target "
                               "weights already equal the previous served weights")
        with stage_log.stage("writer_reload_parity", update=version):
            row = sampler.generate_scored(
                [(fixed["messages"], fixed["images"])],
                temperature=0.0, seed=cfg.seed * 7919 + 13,
                validation_request=True)[0]
            ids = row["token_ids"]
            logprobs, _entropy, prompt_len = policy.score(fixed["messages"],
                                                          fixed["images"], ids)
            served_lp = torch.tensor(row["logprobs"], dtype=torch.float32)
            torch_lp = logprobs.detach().cpu().float()
            if served_lp.shape != torch_lp.shape or not (
                    torch.isfinite(served_lp).all() and torch.isfinite(torch_lp).all()):
                raise RuntimeError("non-finite or malformed writer parity scores")
            if prompt_len != int(row["prompt_tokens"]):
                raise RuntimeError(
                    f"writer parity prompt length differs: vLLM {row['prompt_tokens']} "
                    f"vs torch {prompt_len}")
            same_ids = previous is not None and ids == list(previous["token_ids"])
            delta = (served_lp - torch_lp).abs()
            p99 = float(torch.quantile(delta.flatten(), 0.99))
            peak = float(delta.max())
            prob_dev = float((served_lp.exp() - torch_lp.exp()).abs().max())
            shift = (float((served_lp - previous["served_logprobs"]).abs().max())
                     if same_ids else None)
            change = (_change_consistency(served_lp, torch_lp,
                                          previous["served_logprobs"],
                                          previous["torch_logprobs"], cfg)
                      if same_ids else
                      {"checked": False, "reason": "greedy continuation changed"})
            local["parity"] = {
                "token_ids": ids, "prompt_tokens": prompt_len,
                "logp_p99": p99, "logp_max": peak, "prob_max": prob_dev,
                "served_logp_shift": shift, "ids_unchanged": bool(same_ids),
                "change": change,
                "change_gate": "diagnostic_only_exact_weights_required",
                "spec_pass": bool(p99 <= cfg.reload_logp_p99
                                  and peak <= cfg.reload_logp_max),
                "served_logprobs": served_lp.tolist(),
                "torch_logprobs": torch_lp.tolist()}
        parity = local["parity"]
        if prob_dev > cfg.ratio_prob_tol:
            local["ok"] = False
            local["reason"] = (
                f"writer served/torch parity after reload: p99={p99:.4f} "
                f"prob_max={prob_dev:.4f} (limit {cfg.ratio_prob_tol}) "
                f"max={peak:.4f} (diagnostic only)")
    except Exception as exc:  # noqa: BLE001 - one verdict per rank, then all ranks decide
        local["ok"] = False
        local["reason"] = f"{type(exc).__name__}: {exc}"
    verdict = torch.tensor([1.0 if local["ok"] else 0.0], dtype=torch.float64,
                           device=device)
    if diag_group is not None:
        with stage_log.stage("writer_reload_verdict_arrival", update=version):
            _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
    _allreduce(verdict)
    passed = int(verdict.item()) == _world()
    stage_log.mark("writer_reload_parity_pass" if passed else "writer_reload_parity_fail",
                   update=version, rank_ok=local["ok"], reason=local["reason"],
                   parity=local["parity"], memory=cuda_memory_state())
    reload_log.write(json.dumps({"update": version, "rank": _rank(),
                                 "passed": passed, **local}, default=str) + "\n")
    reload_log.flush()
    if not passed:
        sampler.reject_reload(local["reason"] or "another rank failed writer verification")
        raise RuntimeError(f"writer weight sync to v{version} failed: {local['reason']}")
    sampler.commit_reload(version)
    logger(f"[summary_ppo] writer policy v{version} live on all {_world()} rank(s); "
           f"exact_weights={local['weights']['matched']}/{local['weights']['targets']} "
           f"content_changed={local['weights']['content_changed']} "
           f"spec_pass={local['parity']['spec_pass']} "
           f"parity p99={local['parity']['logp_p99']:.4f} "
           f"max={local['parity']['logp_max']:.4f} "
           f"ids_unchanged={local['parity']['ids_unchanged']} "
           f"shift={local['parity']['served_logp_shift']}")
    return local
