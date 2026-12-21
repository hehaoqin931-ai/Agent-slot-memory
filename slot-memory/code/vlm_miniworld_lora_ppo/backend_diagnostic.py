"""One GPU diagnostic separates merge, serving and reload numerical errors.

This mode is read-only with respect to external models, uses local checkpoints,
and writes measurements even when a training parity gate would reject them.
"""
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from .config import ModelConfig
from .experiment_contract import environment_contract
from .policy import LoRALinear
from .ppo_vllm import build_ppo_policy, export_merged_weights_staged
from .serving import JsonLinePromptBuilder, VllmActorSampler, env_semantics
from .summary_ppo import (_fixed_batch_served, _local_merged_dir,
                          _perturb_trainable, rendered_parity_batch)


def difference(first, second):
    delta = (first - second).abs()
    return {"logp_max": float(delta.max()),
            "logp_p99": float(torch.quantile(delta.flatten(), .99)),
            "prob_max": float((first.exp() - second.exp()).abs().max())}


def run_backend_diagnostic(model_path, out_dir, cfg, env_cfg, perturbation=.001):
    if not torch.cuda.is_available():
        raise RuntimeError("backend diagnostic needs a local CUDA checkpoint")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.validate(1)
    env_cfg = replace(env_cfg, episode_cap=cfg.episode_cap)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(cfg.seed)
    policy, info = build_ppo_policy(ModelConfig(model_path=model_path, device=str(device),
                                               dtype="bfloat16"), env_cfg)
    policy.builder = JsonLinePromptBuilder(policy.processor, semantics=env_semantics(env_cfg))
    batch = rendered_parity_batch(env_cfg, cfg, cfg.seed)

    def hf_score(p, mode):
        for module in p.model.modules():
            if isinstance(module, LoRALinear):
                module.forward_mode = mode
        with torch.no_grad():
            return p.forward_histories(batch).log_probs().cpu().float()

    root = _local_merged_dir(out, "diagnostic_weights")
    a = export_merged_weights_staged(policy, model_path, root, "A")
    actor = VllmActorSampler(a["dir"], policy.builder,
        gpu_memory_utilization=cfg.actor_gpu_mem, max_model_len=cfg.max_model_len,
        max_images=cfg.core_frames + int(cfg.memory_mode == 'egocentric_map'),
        max_num_seqs=cfg.vllm_max_num_seqs,
        kv_cache_memory_bytes=int(cfg.actor_kv_gib * 2**30))
    actor.candidates = actor.action_candidates()
    ids = torch.tensor([v["token_id"] for v in actor.candidates.values()], device=device)
    policy.action_ids.copy_(ids)
    scores = {"hf_live_A": hf_score(policy, "additive"),
              "hf_effective_A": hf_score(policy, "merged"),
              "vllm_fresh_A": _fixed_batch_served(actor, batch)}
    # Re-loading A isolates reload/cache errors without changing any weights.
    actor.reload(a["dir"], 1)
    scores["vllm_reload_A"] = _fixed_batch_served(actor, batch)
    from types import SimpleNamespace
    lora_b = [m.lora_B for m in policy.model.modules() if isinstance(m, LoRALinear)]
    norm = _perturb_trainable(SimpleNamespace(trainable_parameters=lambda: lora_b),
                             cfg.seed + 1, perturbation)
    scores["hf_live_B"] = hf_score(policy, "additive")
    scores["hf_effective_B"] = hf_score(policy, "merged")
    b = export_merged_weights_staged(policy, model_path, root, "B")
    actor.reload(b["dir"], 2)
    scores["vllm_reload_B"] = _fixed_batch_served(actor, batch)
    reference, _ = build_ppo_policy(ModelConfig(model_path=b["dir"], device=str(device),
                                               dtype="bfloat16"), env_cfg)
    reference.builder = JsonLinePromptBuilder(reference.processor,
                                              semantics=env_semantics(env_cfg))
    reference.action_ids.copy_(ids)
    try:
        scores["hf_checkpoint_B"] = hf_score(reference, "merged")
    finally:
        reference.model.to("cpu")
        del reference
        torch.cuda.empty_cache()
    # One additional resident engine; never repeatedly destroy/rebuild engines.
    fresh = VllmActorSampler(b["dir"], policy.builder, **{
        k: v for k, v in actor.engine_kwargs.items() if k not in
        ("tensor_parallel_size", "max_logprobs")})
    fresh.candidates = fresh.action_candidates()
    scores["vllm_fresh_B"] = _fixed_batch_served(fresh, batch)
    comparisons = {name: difference(scores[x], scores[y]) for name, x, y in (
        ("unchanged_A_reload", "vllm_fresh_A", "vllm_reload_A"),
        ("initial_backend", "hf_effective_A", "vllm_fresh_A"),
        ("BF16_merge", "hf_live_B", "hf_effective_B"),
        ("export_equivalence", "hf_effective_B", "hf_checkpoint_B"),
        ("B_reload_equivalence", "vllm_reload_B", "vllm_fresh_B"),
        ("B_backend", "hf_checkpoint_B", "vllm_fresh_B"))}
    # Swapping weights must be exact against another served score; the torch/vLLM
    # pair only has to stay inside the calibrated cross-backend tolerance.
    train_ready = all(
        comparisons[name]["logp_max"] <= cfg.reload_logp_max
        and comparisons[name]["logp_p99"] <= cfg.reload_logp_p99
        for name in ("unchanged_A_reload", "export_equivalence",
                     "B_reload_equivalence")) and all(
        comparisons[name]["logp_max"] <= cfg.ratio_logp_tol
        and comparisons[name]["prob_max"] <= cfg.ratio_prob_tol
        for name in ("initial_backend", "B_backend"))
    report = {"status": "diagnostic_complete", "train_ready": train_ready,
        "comparisons": comparisons,
        "scores": {key: value.tolist() for key, value in scores.items()},
        "environment_contract": environment_contract(env_cfg),
        "model_info": info, "config": asdict(cfg), "perturbation_l2": norm,
        "engine_fingerprint": actor.fingerprint(),
        "actor_token_ids": actor.candidates,
        "vllm_prompt_token_ids": actor.last_prompt_tokens}
    (out / "backend_diagnostic.json").write_text(json.dumps(report, indent=2))
    return report
