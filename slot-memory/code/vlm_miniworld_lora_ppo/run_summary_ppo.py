"""CLI for the frozen-summary / actor-only MiniWorld PPO experiment."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

from .config import DataConfig, EnvConfig, LoraConfig, ModelConfig
from .nav_history import Frame
from .nav_prompts import ACTION_WORDS, DEFAULT_TARGET, build_summary_messages
from .nav_summary import SummaryConfig
from .ppo_vllm import build_ppo_policy
from .serving import JsonLinePromptBuilder, env_semantics
from .summary_ppo import (FrozenSummaryWriter, SummaryPPOConfig,
                          evaluate_summary_ppo, freeze_actor_policy,
                          pin_local_gpu_from_env,
                          run_engine_lifecycle, save_scripted_preflight,
                          train_summary_ppo)
from .vlm_backend import apply_template, resolve_action_candidates
from .policy import LoRALinear


DEFAULT_CONFIG = Path(__file__).parent / "configs" / "miniworld_summary_actor_ppo.json"
DEFAULT_EXCLUSIONS = Path(__file__).parent / "data" / "previous_eval_pairs.json"
DEFAULT_CONFIRMATION = Path(__file__).parent / "data" / "miniworld_junction_summary_ppo_confirmation.json"


def _model_path(explicit: str | None) -> Path:
    value = explicit or os.environ.get("PRIMUS_SOURCE_CHECKPOINT_DIR")
    if not value:
        raise RuntimeError("pass --model or set PRIMUS_SOURCE_CHECKPOINT_DIR")
    result = Path(value).expanduser().resolve()
    iteration = os.environ.get("PRIMUS_SOURCE_CHECKPOINT_ITERATION_DIRNAME")
    if iteration and (result / iteration / "config.json").is_file():
        result = (result / iteration).resolve()
    elif not (result / "config.json").is_file():
        candidates = sorted(path.parent for path in result.glob("*/config.json"))
        if len(candidates) == 1:
            result = candidates[0].resolve()
        elif len(candidates) > 1:
            raise RuntimeError(f"multiple checkpoint directories under {result}; set "
                               "PRIMUS_SOURCE_CHECKPOINT_ITERATION_DIRNAME or --model")
    if not (result / "config.json").is_file():
        raise FileNotFoundError(f"model path must be an existing HF checkpoint: {result}")
    return result


def _output_path(path: str | None, mode: str) -> Path:
    explicit = path or os.environ.get("PRIMUS_SAVE_CHECKPOINT_DIR")
    if not explicit:
        raise RuntimeError("pass --out as an absolute path")
    result = Path(explicit).expanduser()
    if not result.is_absolute():
        raise ValueError("--out must be an absolute path")
    result = result.resolve()
    persistent = os.environ.get("PRIMUS_SAVE_CHECKPOINT_DIR")
    if persistent:
        root = Path(persistent).resolve()
        if result != root and root not in result.parents:
            raise ValueError("Primus output must be inside PRIMUS_SAVE_CHECKPOINT_DIR")
    return result


def _load_cfg(path: str | None) -> tuple[SummaryPPOConfig, EnvConfig, DataConfig]:
    payload = json.loads(Path(path or DEFAULT_CONFIG).read_text())
    allowed = {field.name for field in fields(SummaryPPOConfig)}
    summary = SummaryPPOConfig(**{k: v for k, v in payload.get("summary_ppo", {}).items()
                                  if k in allowed})
    env = EnvConfig(**payload.get("env", {}))
    data = DataConfig(**payload.get("data", {}))
    return summary, env, data


def run_preflight(model_path: str, out_dir: str, cfg: SummaryPPOConfig,
                  env_cfg: EnvConfig, writer_model_path: str | None = None) -> dict:
    """Checkpoint-backed prompt/action/length/forward preflight.

    Lengths and the action boundary come from the ``json_line`` actor renderer
    shared with the ``json_summary`` evaluation; nothing here samples actions.
    """
    device = (torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
              if torch.cuda.is_available() else torch.device("cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dtype = "bfloat16" if device.type == "cuda" else "float32"
    policy, model_info = build_ppo_policy(ModelConfig(
        model_path=model_path, device=str(device), dtype=dtype,
        gradient_checkpointing=True), env_cfg)
    for module in policy.model.modules():
        if isinstance(module, LoRALinear):
            module.forward_mode = cfg.actor_lora_forward
    if not cfg.train_actor:
        freeze_actor_policy(policy)
    builder = JsonLinePromptBuilder(policy.processor,
                                    semantics=env_semantics(env_cfg))
    policy.builder = builder
    tokenizer = builder.tokenizer
    blank = np.zeros((env_cfg.obs_size, env_cfg.obs_size, 3), np.uint8)
    prompt = builder.template(([blank], [], [], None, 0), with_prefill=False)
    candidates = resolve_action_candidates(tokenizer, prompt, ACTION_WORDS,
                                           builder.prefill)
    if [candidates[name]["token_id"] for name in ACTION_WORDS] != policy.action_ids.tolist():
        raise RuntimeError("action token boundary differs from existing PPO policy")
    lengths = {}
    longest_summary = ("goal: " + "g" * cfg.section_chars + "; map: " + "m" * cfg.section_chars
                       + "\n" + "tried: " + "t" * cfg.section_chars
                       + "; next: " + "n" * cfg.section_chars)
    feedback = {"result": "turned", "degrees": env_cfg.turn_step_deg}
    from .map_memory import protocol_history
    for count in (1, cfg.core_frames):
        frames = [blank.copy() for _ in range(count)]
        history = (frames, ["LEFT"] * (count - 1), [feedback] * (count - 1),
                   longest_summary, 0)
        history = protocol_history(history, cfg)
        batch = builder.pack([history], policy.device, policy.dtype)
        length = int(batch["attention_mask"].sum(-1)[0])
        lengths[f"actor_{count}_frames"] = length
        if length > cfg.max_model_len:
            raise RuntimeError(f"actor {count}-frame input exceeds max_model_len: {length}")
        with torch.no_grad():
            output = policy.forward_inputs(batch)
        if not torch.isfinite(output.logits).all() or not torch.isfinite(output.value).all():
            raise RuntimeError(f"non-finite model output for actor_{count}_frames")
    if cfg.memory_mode != 'frozen_summary':
        report = {'status': 'preflight_pass', 'memory_mode': cfg.memory_mode,
                  'actor_prompt_lengths': lengths, 'action_candidates': candidates,
                  'actor_images_max': cfg.core_frames + int(cfg.memory_mode == 'egocentric_map'),
                  'writer_loaded': False, 'writer_trainable_params': 0,
                  'actor_trainable_params': sum(p.numel() for p in policy.trainable_parameters()),
                  'model_info': model_info, 'max_model_len': cfg.max_model_len,
                  'limitations': ['no vLLM engine in preflight', 'no optimizer step',
                                  'multi-rank CUDA requires GPU smoke']}
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'preflight.json').write_text(json.dumps(report, indent=2, default=str))
        return report
    writer_cfg = SummaryConfig(max_chars=cfg.max_summary_chars,
                               section_chars=cfg.section_chars,
                               max_new_tokens=cfg.writer_max_new_tokens)
    writer_frames = [Frame(index=i, image=blank.copy(), sha1="")
                     for i in range(cfg.writer_transitions + 1)]
    messages, images = build_summary_messages(
        "", writer_frames, ["LEFT"] * cfg.writer_transitions, 0,
        cfg.writer_transitions, writer_cfg, DEFAULT_TARGET, cfg.episode_cap,
        feedbacks=[feedback] * cfg.writer_transitions,
        semantics=env_semantics(env_cfg))
    writer_model_path = str(writer_model_path or model_path)
    import transformers
    try:
        writer_processor = transformers.AutoProcessor.from_pretrained(
            writer_model_path, local_files_only=True, trust_remote_code=False)
    except Exception:  # noqa: BLE001 - text-only checkpoints have no processor
        writer_processor = transformers.AutoTokenizer.from_pretrained(
            writer_model_path, local_files_only=True, trust_remote_code=False)
    writer_tokenizer = getattr(writer_processor, "tokenizer", writer_processor)
    writer_text = apply_template(writer_processor, messages, False)
    writer_tokens = int(len(writer_tokenizer(writer_text,
                                             add_special_tokens=False)["input_ids"]))
    from PIL import Image
    writer_batch = writer_processor(text=[writer_text],
                                    images=[[Image.fromarray(frame) for frame in images]],
                                    return_tensors="pt", padding=False)
    writer_length = int(writer_batch["attention_mask"].sum(-1)[0])
    if writer_length > cfg.max_model_len:
        raise RuntimeError(f"writer {len(writer_frames)}-frame input exceeds max_model_len: {writer_length}")
    writer_trainable = 0
    writer_backward = None
    writer_info = None
    if cfg.train_writer:
        # The variant's real risk is the 4B writer backward next to the actor's
        # optimizer state, so preflight pays for one gradient pass here.
        from .writer_ppo import build_writer_policy
        writer_policy, writer_info = build_writer_policy(ModelConfig(
            model_path=writer_model_path, device=str(device), dtype=dtype,
            gradient_checkpointing=cfg.writer_gradient_checkpointing,
            lora=LoraConfig(rank=cfg.writer_lora_rank, alpha=cfg.writer_lora_alpha,
                            dropout=cfg.writer_lora_dropout)), device)
        writer_trainable = sum(p.numel() for p in writer_policy.trainable_parameters())
        continuation = writer_tokenizer(longest_summary,
                                        add_special_tokens=False)["input_ids"]
        continuation = continuation[:cfg.writer_max_new_tokens]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.time()
        logprobs, entropy, prompt_len = writer_policy.score(
            messages, images, continuation, grad=True)
        (logprobs.mean() - cfg.writer_entropy_coef * entropy.mean()).backward()
        grads = [p.grad for p in writer_policy.trainable_parameters()]
        if any(g is None or not torch.isfinite(g).all() for g in grads):
            raise RuntimeError("writer backward produced missing or non-finite gradients")
        writer_backward = {
            "synthetic_continuation_tokens": len(continuation),
            "prompt_tokens": prompt_len,
            "seconds": round(time.time() - started, 2),
            "lora_tensors_with_grad": sum(1 for g in grads if g is not None),
            "peak_allocated_gib": (round(torch.cuda.max_memory_allocated() / 2**30, 3)
                                   if torch.cuda.is_available() else None),
            "note": "synthetic maximal-length continuation, not a sampled rewrite"}
        del writer_policy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    report = {"status": "preflight_pass", "model_info": model_info,
              "model_path": str(Path(model_path).resolve()),
              "writer_model_path": str(Path(writer_model_path).resolve()),
              "writer_processor_class": type(writer_processor).__name__,
              "action_candidates": candidates,
              "actor_contract": ("json_line actor window (last 4 frames, actions, "
                                 "env feedback, summary) + ACTOR_JSON_PREFILL"),
              "actor_prompt_lengths": lengths,
              "writer_frames": len(writer_frames),
              "writer_tokens": writer_length,
              "writer_text_tokens": writer_tokens,
              "device": str(device), "max_model_len": cfg.max_model_len,
              "actor_policy_trainable": cfg.train_actor,
              "writer_policy_trainable": cfg.train_writer,
              "actor_trainable_params": sum(p.numel() for p in policy.trainable_parameters()),
              "writer_trainable_params": writer_trainable,
              "writer_info": writer_info,
              "writer_backward": writer_backward,
              "limitations": ["no vLLM engine in preflight (GPU smoke covers it)",
                              "no optimizer step in preflight",
                              "multi-rank NCCL requires the Primus GPU run"]}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "preflight.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def _build_fingerprint(out_dir: Path) -> dict:
    """The versions and entry points actually present, recorded before they are trusted."""
    import importlib
    import platform

    from . import vlm_backend

    record = {"python": platform.python_version(), "platform": platform.platform(),
              "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "cuda_available": torch.cuda.is_available(),
              "device_count": torch.cuda.device_count(),
              "gpu": (torch.cuda.get_device_name(0)
                      if torch.cuda.is_available() else None),
              "world_size": int(os.environ.get("WORLD_SIZE", "1")),
              "rank": int(os.environ.get("RANK", "0")),
              "vllm_enable_v1_multiprocessing":
                  os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"),
              "engine_uses_external_launcher":
                  bool(os.environ.get("ENGINE_USES_EXTERNAL_LAUNCHER")),
              "lifecycle_entry_points": sorted(
                  name for name in ("reload_engine_weights", "require_reload_support",
                                    "reset_engine_prefix_cache", "engine_is_idle",
                                    "served_param_digest")
                  if callable(getattr(vlm_backend, name, None)))}
    for name in ("vllm", "transformers", "peft", "trl", "flashinfer"):
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - an absent extra is a fact, not a failure
            record[name] = f"unavailable: {type(exc).__name__}"
        else:
            record[name] = getattr(module, "__version__", "unknown")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "build_fingerprint.json").write_text(
        json.dumps(record, indent=2, default=str))
    return record


def run_lifecycle(model_path: str, writer_model_path: str | None, out_dir: str,
                  cfg: SummaryPPOConfig, env_cfg: EnvConfig, cycles: int,
                  perturbation: float, writer_check: bool) -> dict:
    """A/B/A hot-swap acceptance test; a failed gate fails the job."""
    try:
        report = run_engine_lifecycle(model_path, writer_model_path, out_dir, cfg, env_cfg,
                                      cycles=cycles, perturbation=perturbation,
                                      writer_check=writer_check)
    except Exception as exc:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        Path(out_dir, "lifecycle_failure.json").write_text(json.dumps({
            "status": "lifecycle_fail", "train_ready": False,
            "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        raise
    if report["status"] != "lifecycle_pass":
        raise RuntimeError("engine lifecycle gates failed: "
                           + "; ".join(report["failures"]))
    return report


def main(argv=None):
    # Must precede every CUDA query, including the build fingerprint below.
    pin_local_gpu_from_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scripted-test", "preflight", "lifecycle", "diagnose",
                                         "throughput", "smoke", "train", "eval"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--model", default=None,
                        help="actor checkpoint (0.8B); env PRIMUS_SOURCE_CHECKPOINT_DIR")
    parser.add_argument("--writer-model", default=None,
                        help="frozen summary checkpoint (4B); defaults to --model")
    parser.add_argument("--out", default=None)
    parser.add_argument("--exclude-manifest", default=str(DEFAULT_EXCLUSIONS))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--eval-manifest", default=str(DEFAULT_CONFIRMATION))
    parser.add_argument("--greedy", action="store_true",
                        help="use argmax instead of T=1 categorical sampling during eval")
    parser.add_argument("--memory-mode", choices=("frozen_summary", "nomem", "egocentric_map"), default=None)
    parser.add_argument("--total-episodes", type=int, default=None)
    parser.add_argument("--total-global-steps", type=int, default=None,
                        help="optional global transition cap; 0 disables it")
    parser.add_argument("--n-envs-per-rank", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lifecycle-cycles", type=int, default=24,
                        help="reload/generate cycles of the single-card A/B/A check")
    parser.add_argument("--lifecycle-perturbation", type=float, default=0.001,
                        help="std of one bounded LoRA-B perturbation; alternate A/B")
    parser.add_argument("--no-writer-check", action="store_true",
                        help="skip the frozen-writer invariance probes in lifecycle mode")
    parser.add_argument("--probe-env-counts", default="8,16,32,64",
                        help="throughput mode: n_envs_per_rank values swept under one engine")
    parser.add_argument("--probe-rollout-steps", type=int, default=16,
                        help="throughput mode: steps per environment at each rollout point")
    parser.add_argument("--probe-learner-envs", type=int, default=32)
    parser.add_argument("--probe-learner-rollout-steps", type=int, default=16)
    parser.add_argument("--probe-microbatches", default="1,4,16")
    parser.add_argument("--probe-scoring", default="1,8,32")
    args = parser.parse_args(argv)
    cfg, env_cfg, data_cfg = _load_cfg(args.config)
    overrides = {}
    for name in ("memory_mode", "total_global_episodes", "total_global_steps",
                 "n_envs_per_rank", "rollout_steps", "seed"):
        arg_name = "total_episodes" if name == "total_global_episodes" else name
        value = getattr(args, arg_name)
        if value is not None:
            overrides[name] = value
    if args.mode == "smoke":
        # Explicit flags win: a smoke is a debug knob, not a fixed recipe.
        for name, value in (("n_envs_per_rank", 4), ("rollout_steps", 32),
                            ("total_global_steps", 2560)):
            overrides.setdefault(name, value)
    cfg = replace(cfg, **overrides)
    cfg.validate(1)
    env_cfg.validate()
    if args.mode == "scripted-test":
        output = Path(args.out or "/tmp/miniworld-summary-ppo-scripted")
        report = save_scripted_preflight(str(output), cfg)
    else:
        output = _output_path(args.out, args.mode)
        model = _model_path(args.model)
        writer_model = (_model_path(args.writer_model)
                        if cfg.memory_mode == 'frozen_summary' and args.writer_model else model)
        print(json.dumps(_build_fingerprint(output), indent=2, default=str), flush=True)
        if args.mode == "preflight":
            report = run_preflight(str(model), str(output), cfg, env_cfg,
                                   writer_model_path=str(writer_model))
        elif args.mode == "diagnose":
            from .backend_diagnostic import run_backend_diagnostic
            report = run_backend_diagnostic(str(model), str(output), cfg, env_cfg,
                                             perturbation=args.lifecycle_perturbation)
        elif args.mode == "lifecycle":
            report = run_lifecycle(str(model), str(writer_model), str(output), cfg,
                                   env_cfg, cycles=args.lifecycle_cycles,
                                   perturbation=args.lifecycle_perturbation,
                                   writer_check=not args.no_writer_check)
        elif args.mode == "throughput":
            from .throughput_probe import run_throughput_probe
            counts = tuple(int(x) for x in args.probe_env_counts.split(",") if x.strip())
            report = run_throughput_probe(
                str(model), str(writer_model), str(output), cfg,
                env_cfg=env_cfg, data_cfg=data_cfg,
                exclude_manifest=(args.exclude_manifest
                                  if Path(args.exclude_manifest).is_file() else None),
                env_counts=counts, rollout_steps=args.probe_rollout_steps,
                learner_envs=args.probe_learner_envs,
                learner_rollout_steps=args.probe_learner_rollout_steps,
                microbatches=tuple(int(x) for x in args.probe_microbatches.split(",")
                                   if x.strip()),
                scoring=tuple(int(x) for x in args.probe_scoring.split(",") if x.strip()),
                logger=lambda message: print(message, flush=True))
        elif args.mode == "eval":
            if not args.checkpoint or not args.eval_manifest:
                raise ValueError("eval requires --checkpoint and --eval-manifest")
            report = evaluate_summary_ppo(
                str(model), args.checkpoint, args.eval_manifest, str(output), cfg,
                env_cfg=env_cfg, greedy=args.greedy, memory_mode=args.memory_mode,
                writer_model_path=str(writer_model))
        else:
            report = train_summary_ppo(
                str(model), str(writer_model), str(output), cfg,
                env_cfg=env_cfg, data_cfg=data_cfg,
                exclude_manifest=(args.exclude_manifest if Path(args.exclude_manifest).is_file()
                                  else None),
                total_episodes=cfg.total_global_episodes,
                logger=lambda message: print(message, flush=True))
    print(json.dumps(report, indent=2, default=str), flush=True)
    return report


if __name__ == "__main__":
    main()
