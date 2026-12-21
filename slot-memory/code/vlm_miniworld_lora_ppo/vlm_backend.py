"""Frozen VLM generation backends for the long-horizon agent.

``HFVLM`` loads one checkpoint with the same loader the LoRA policy uses and
serves greedy batch generation through ``transformers.generate``. ``VLLMVLM``
serves the same interface through vLLM's offline engine, which is the default
for the navigation baseline. No adapters, no optimiser, no gradients: neither
backend may change a weight.
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import math
import os
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .config import ModelConfig
from .nav_prompts import ACTION_PREFILL, ACTION_WORDS
from .policy import load_model_and_processor


@dataclass
class GenerateResult:
    text: str
    prompt_tokens: int
    output_tokens: int
    seconds: float


@dataclass
class ScoreResult:
    """One forced-choice decision over the legal action tokens."""

    choice: str
    probs: dict
    logprobs: dict
    prompt_tokens: int
    output_tokens: int
    seconds: float
    candidate_tokens: dict
    sampled_text: str = ""


def _softmax(values: dict) -> dict:
    peak = max(values.values())
    weights = {name: math.exp(value - peak) for name, value in values.items()}
    total = sum(weights.values())
    return {name: weight / total for name, weight in weights.items()}


def resolve_action_candidates(tokenizer, sample_prompt: str,
                              actions: Sequence[str] = ACTION_WORDS,
                              prefill: str = ACTION_PREFILL) -> dict:
    """Map each action word to the single token the model would emit next.

    The prompt passed to the engine is ``sample_prompt + prefill``; each
    candidate is accepted only when appending it adds exactly one token whose
    decoded text is the action word. Raises instead of silently scoring a
    multi-token word by its first fragment.
    """
    base = tokenizer(sample_prompt + prefill, add_special_tokens=False)["input_ids"]
    resolved: dict = {}
    for action in actions:
        for variant in (f" {action}", action, f"\n{action}", f" {action.lower()}"):
            ids = tokenizer(sample_prompt + prefill + variant,
                            add_special_tokens=False)["input_ids"]
            if len(ids) != len(base) + 1:
                continue
            token_id = int(ids[-1])
            if tokenizer.decode([token_id]).strip().upper() != action:
                continue
            resolved[action] = {"text": variant, "token_id": token_id}
            break
        else:
            raise ValueError(
                f"action {action!r} is not a single token after prefill "
                f"{prefill!r}; adjust the candidate spelling or the prefill")
    ids = [spec["token_id"] for spec in resolved.values()]
    if len(set(ids)) != len(ids):
        raise ValueError(f"action candidates share a token id: {resolved}")
    return resolved


class HFVLM:
    """Greedy batched generation on one frozen checkpoint."""

    def __init__(self, cfg: ModelConfig):
        from PIL import Image  # noqa: F401 - validated as a dependency here
        self.device = torch.device(cfg.device)
        self.dtype = getattr(torch, cfg.dtype)
        self.model, self.processor, self.model_class = load_model_and_processor(cfg)
        self.model.to(self.device)
        self.model.eval()
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.tokenizer.padding_side = "left"
        if getattr(self.tokenizer, "pad_token", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def render(self, messages: list[dict], enable_thinking: bool = False) -> str:
        return apply_template(self.processor, messages, enable_thinking)

    @torch.no_grad()
    def generate_batch(self, batch: Sequence[tuple[list[dict], list[np.ndarray]]],
                       max_new_tokens: int,
                       enable_thinking: bool = False) -> list[GenerateResult]:
        from PIL import Image

        if not batch:
            return []
        texts = [self.render(messages, enable_thinking) for messages, _ in batch]
        images = [[Image.fromarray(np.ascontiguousarray(frame, np.uint8)) for frame in frames]
                  for _, frames in batch]
        inputs = self.processor(text=texts, images=images, return_tensors="pt",
                                padding=len(texts) > 1)
        moved = {}
        for key, value in inputs.items():
            if not torch.is_tensor(value):
                moved[key] = value
            elif value.is_floating_point():
                moved[key] = value.to(device=self.device, dtype=self.dtype)
            else:
                moved[key] = value.to(device=self.device)
        prompt_tokens = moved["attention_mask"].sum(-1).tolist()
        prompt_len = moved["input_ids"].shape[1]
        started = time.time()
        generated = self.model.generate(**moved, max_new_tokens=max_new_tokens,
                                        do_sample=False, use_cache=True)
        elapsed = time.time() - started
        new_tokens = generated[:, prompt_len:]
        # keep specials when thinking is on so the end-of-thinking marker survives
        decoded = self.processor.batch_decode(
            new_tokens, skip_special_tokens=not enable_thinking)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        output_tokens = [(row != pad).sum().item() for row in new_tokens]
        share = elapsed / len(batch)
        return [GenerateResult(text=text, prompt_tokens=int(prompt),
                               output_tokens=int(out), seconds=share)
                for text, prompt, out in zip(decoded, prompt_tokens, output_tokens)]

    def action_candidates(self, actions: Sequence[str] = ACTION_WORDS,
                          prefill: str = ACTION_PREFILL) -> dict:
        sample = self.render([{"role": "system", "content": "You navigate a maze."},
                              {"role": "user", "content": "Choose the next action."}])
        return resolve_action_candidates(self.tokenizer, sample, actions, prefill)

    @torch.no_grad()
    def score_batch(self, batch: Sequence[tuple[list[dict], list[np.ndarray]]],
                    candidates: dict, prefill: str = ACTION_PREFILL) -> list[ScoreResult]:
        """Score the next-token logits of the legal action tokens."""
        from PIL import Image

        if not batch:
            return []
        names = list(candidates)
        ids = [candidates[name]["token_id"] for name in names]
        texts = [self.render(messages) + prefill for messages, _ in batch]
        images = [[Image.fromarray(np.ascontiguousarray(frame, np.uint8))
                   for frame in frames] for _, frames in batch]
        inputs = self.processor(text=texts, images=images, return_tensors="pt",
                                padding=len(texts) > 1)
        moved = {}
        for key, value in inputs.items():
            if not torch.is_tensor(value):
                moved[key] = value
            elif value.is_floating_point():
                moved[key] = value.to(device=self.device, dtype=self.dtype)
            else:
                moved[key] = value.to(device=self.device)
        prompt_tokens = moved["attention_mask"].sum(-1).tolist()
        started = time.time()
        logits = self.model(**moved).logits[:, -1, :].float()
        elapsed = time.time() - started
        log_norm = torch.log_softmax(logits, dim=-1)
        results = []
        for row, prompt in zip(log_norm, prompt_tokens):
            scores = {name: float(row[tid]) for name, tid in zip(names, ids)}
            probs = _softmax(scores)
            choice = max(probs, key=probs.get)
            results.append(ScoreResult(
                choice=choice, probs=probs, logprobs=scores,
                prompt_tokens=int(prompt), output_tokens=1,
                seconds=elapsed / len(batch),
                candidate_tokens={n: int(i) for n, i in zip(names, ids)}))
        return results


def _pil_frames(frames) -> list:
    from PIL import Image
    return [Image.fromarray(np.ascontiguousarray(frame, np.uint8)) for frame in frames]


def apply_template(processor, messages: list[dict], enable_thinking: bool) -> str:
    """Render one chat; ``enable_thinking`` must be honoured, not silently dropped."""
    try:
        return processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking)
    except TypeError as exc:
        if enable_thinking:
            raise ValueError("chat template does not support enable_thinking") from exc
        return processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)


def build_vllm_engine(model_path: str, dtype: str = "bfloat16",
                      tensor_parallel_size: int = 1,
                      gpu_memory_utilization: float = 0.85,
                      max_model_len: int = 8192, max_images: int = 8,
                      max_logprobs: int = 1024, enforce_eager: bool = False,
                      max_num_seqs: int = 0,
                      kv_cache_memory_bytes: int | None = None,
                      enable_prefix_caching: bool | None = None):
    """One offline vLLM engine with the GDN Triton prefill backend.

    FlashInfer's GDN prefill JIT builds ~67 CUDA kernels on first call and
    OOM-kills the pod; the in-tree Triton kernel is numerically equivalent and
    skips the build.

    ``enable_prefix_caching`` defaults to upstream's choice (on) when ``None``;
    an engine whose weights are hot-swapped must pass ``False`` explicitly,
    because cached blocks and GDN recurrent state would otherwise survive the
    reload and serve the previous policy.
    """
    if tensor_parallel_size == 1:
        # vLLM takes its internal TCPStore host from the hostname, which on
        # Primus pods resolves to an address the pod cannot bind, so the
        # EngineCore client waits out the 600 s store timeout. A single-card
        # engine only talks to itself, so pin loopback.
        os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
        # Under torchrun the spawned EngineCore creates its own rendezvous
        # store, which never accepts connections (pod IP and loopback both
        # time out). Running V1 in-process uses the trainer's already
        # initialized process group instead of a fresh store.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    from vllm import LLM

    # GDN models need one Mamba cache block per decode sequence during CUDA
    # graph capture; the default max_num_seqs (1024) then fails on cards where
    # the KV budget yields fewer blocks. Only override when asked.
    extra = {"max_num_seqs": max_num_seqs} if max_num_seqs > 0 else {}
    extra["logprobs_mode"] = "raw_logprobs"
    if enable_prefix_caching is not None:
        extra["enable_prefix_caching"] = bool(enable_prefix_caching)
    if kv_cache_memory_bytes:
        # Explicit KV size instead of a utilization cap: two engines share one
        # GPU in the trainer, and the utilization profile counts the resident
        # engine as "already used", so the second engine fails whenever the
        # first one filled its budget. vLLM skips profiling for this mode but
        # still refuses to start below gpu_memory_utilization of free memory,
        # so the cap is still forwarded.
        extra["kv_cache_memory_bytes"] = int(kv_cache_memory_bytes)
    # torchrun exports TORCHELASTIC_USE_AGENT_STORE=1, which makes torch build a
    # TCPStore *client* for every tcp:// rendezvous. vLLM rendezvouses on its own
    # ephemeral port, not the agent's, so that client waits out the 600 s store
    # timeout against a server nobody started. Let the engine host its own store
    # and hand the elastic setting back to the trainer afterwards.
    agent_store = os.environ.pop("TORCHELASTIC_USE_AGENT_STORE", None)
    try:
        return LLM(model=model_path, trust_remote_code=True, dtype=dtype,
                   tensor_parallel_size=tensor_parallel_size,
                   gpu_memory_utilization=gpu_memory_utilization,
                   max_model_len=max_model_len,
                   limit_mm_per_prompt={"image": max_images},
                   gdn_prefill_backend="triton",
                   max_logprobs=max_logprobs,
                   enforce_eager=enforce_eager, disable_log_stats=True, **extra)
    finally:
        if agent_store is not None:
            os.environ["TORCHELASTIC_USE_AGENT_STORE"] = agent_store


def release_vllm_engine(engine) -> None:
    """Terminal cleanup only: drop the reference and reclaim allocator blocks.

    Weight updates must never come through here. Rebuilding the engine leaked one
    whole copy per update (4.59 GiB of *allocated*, i.e. live tensors, not just
    cached blocks) and no release sequence recovered it, so the trainer keeps one
    resident engine and hot-swaps its weights instead (``reload_engine_weights``).
    vLLM's own ``shutdown()`` is likewise not an option between updates: it tears
    down the process group this trainer shares with the in-process engine.

    ``torch._dynamo.reset()`` is deliberately absent: it is process-global, so
    calling it between updates also invalidated the *other*, still-serving engine's
    compiled artifacts. By the time this runs, every training collective is done
    and the process itself reclaims the rest.
    """
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def cuda_memory_state() -> dict:
    """Allocator plus driver state, so a leak is attributable to one stage."""
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    gib = 2**30
    free, total = torch.cuda.mem_get_info()
    return {"device": f"cuda:{torch.cuda.current_device()}",
            "free_gib": round(free / gib, 3),
            "allocated_gib": round(torch.cuda.memory_allocated() / gib, 3),
            "reserved_gib": round(torch.cuda.memory_reserved() / gib, 3),
            "total_gib": round(total / gib, 3),
            "max_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 3)}


def _llm_engine(engine):
    return getattr(engine, "llm_engine", engine)


def resolve_model_runner(engine):
    """Best-effort introspection path to the worker's model runner."""
    holder = _llm_engine(engine)
    executor = getattr(holder, "model_executor", None) or getattr(holder, "engine_executor", None)
    worker = getattr(executor, "driver_worker", None)
    inner = getattr(worker, "worker", worker)
    runner = getattr(inner, "model_runner", None)
    return runner if runner is not None else inner


def _engine_config(engine):
    holder = _llm_engine(engine)
    for name in ("vllm_config", "engine_config", "config"):
        config = getattr(holder, name, None)
        if config is not None:
            return config
    return getattr(engine, "vllm_config", None)


def _file_digest(path, limit: int = 4 * 1024 * 1024) -> str | None:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            digest.update(stream.read(limit))
        return digest.hexdigest()
    except OSError:
        return None


def _signature(method) -> str | None:
    try:
        return str(inspect.signature(method))
    except (TypeError, ValueError):
        return None


def engine_fingerprint(engine) -> dict:
    """What the deployed vLLM actually exposes, recorded before it is trusted.

    The image may carry a custom build, so the reload entry point, the runner
    type, its source digest and the cache config are all read off the live
    objects rather than assumed from the upstream release.
    """
    info: dict = {"engine_type": type(engine).__name__, "engine_id": id(engine)}
    try:
        import vllm
        info["vllm_version"] = getattr(vllm, "__version__", "unknown")
        info["vllm_file"] = inspect.getsourcefile(vllm)
        info["vllm_file_sha256"] = _file_digest(info["vllm_file"]) if info["vllm_file"] else None
    except Exception as exc:  # noqa: BLE001 - fingerprinting must never kill a run
        info["vllm_version"] = f"unavailable: {type(exc).__name__}: {exc}"
    rpc = getattr(engine, "collective_rpc", None)
    info["has_collective_rpc"] = callable(rpc)
    info["collective_rpc_signature"] = _signature(rpc) if callable(rpc) else None
    reset = getattr(engine, "reset_prefix_cache", None)
    info["has_reset_prefix_cache"] = callable(reset)
    runner = resolve_model_runner(engine)
    info["model_runner"] = type(runner).__name__ if runner is not None else None
    if runner is not None:
        info["model_runner_has_reload_weights"] = callable(getattr(runner, "reload_weights", None))
        info["model_runner_reload_signature"] = _signature(getattr(runner, "reload_weights", None))
        source = inspect.getsourcefile(type(runner))
        info["model_runner_file"] = source
        info["model_runner_file_sha256"] = _file_digest(source) if source else None
        info["served_param_ptrs"] = served_param_digest(runner)
    config = _engine_config(engine)
    cache = getattr(config, "cache_config", None)
    info["logprobs_mode"] = getattr(getattr(config, "model_config", None), "logprobs_mode", None)
    info["enable_prefix_caching"] = getattr(cache, "enable_prefix_caching", None)
    info["cuda_graph_mode"] = str(getattr(config, "compilation_config", None))[:200]
    info["enforce_eager"] = getattr(getattr(config, "model_config", None),
                                    "enforce_eager", None)
    manager = resolve_encoder_cache_manager(engine)
    info["encoder_cache_manager"] = (None if manager is None
                                     else _encoder_cache_state(manager))
    info["encoder_cache_manager_attrs"] = (None if manager is None
                                           else sorted(_manager_attrs(manager)))
    return info


def served_param_digest(runner) -> dict | None:
    """Storage addresses of the served parameters: proof of what a reload reused.

    A hot swap that replaces storages instead of writing into them silently
    invalidates captured CUDA graphs, so the addresses are hashed per reload.
    """
    model = getattr(runner, "model", None)
    if model is None or not hasattr(model, "named_parameters"):
        return None
    try:
        pointers = sorted({p.data_ptr() for _, p in model.named_parameters()})
    except Exception:  # noqa: BLE001 - introspection only
        return None
    return {"params": len(pointers),
            "ptr_sha256": hashlib.sha256(",".join(map(str, pointers)).encode()).hexdigest()}


def reload_weights_support(engine) -> dict:
    """Whether the official in-place weight sync is callable on this build."""
    support = {"has_collective_rpc": callable(getattr(engine, "collective_rpc", None))}
    runner = resolve_model_runner(engine)
    support["model_runner"] = type(runner).__name__ if runner is not None else None
    support["runner_has_reload_weights"] = (
        callable(getattr(runner, "reload_weights", None)) if runner is not None else False)
    support["usable"] = bool(support["has_collective_rpc"] and
                             support["runner_has_reload_weights"])
    return support


def require_reload_support(engine) -> dict:
    """Fail loudly when the build cannot hot-swap weights; never fall back to a rebuild."""
    support = reload_weights_support(engine)
    if not support["usable"]:
        raise RuntimeError(
            "this vLLM build cannot hot-swap weights through "
            f"collective_rpc('reload_weights'): {support}; fingerprint="
            f"{engine_fingerprint(engine)}")
    return support


def reload_engine_weights(engine, weights_path, is_checkpoint_format: bool = True):
    """Official in-place reload: model loader, layerwise copy and cache cleanup.

    Calling ``model.load_weights()`` directly would skip the runner's own
    post-processing (including the encoder-cache reset a merged export needs when
    it carries vision-tower tensors).
    """
    rpc = getattr(engine, "collective_rpc", None)
    if not callable(rpc):
        raise RuntimeError("engine exposes no collective_rpc; cannot reload weights")
    return rpc("reload_weights", kwargs={"weights_path": str(weights_path),
                                         "is_checkpoint_format": bool(is_checkpoint_format)})


def engine_is_idle(engine) -> dict:
    """Whether every request has drained, so no in-flight decode spans a reload."""
    holder = _llm_engine(engine)
    probe = getattr(holder, "has_unfinished_requests", None)
    if callable(probe):
        return {"checked": "has_unfinished_requests", "idle": not bool(probe())}
    return {"checked": None, "idle": True}


def reset_engine_prefix_cache(engine, prefix_caching_disabled: bool = False) -> dict:
    """Invalidate served caches around a weight swap.

    Prefix caching is off for a hot-swapped actor, so a build without the reset
    entry point is tolerable there; with caching on (or unknown) a missing reset
    would let the previous policy answer from cache, which must fail instead.
    """
    reset = getattr(engine, "reset_prefix_cache", None)
    if not callable(reset):
        if prefix_caching_disabled:
            return {"method": None, "skipped": "prefix caching disabled"}
        raise RuntimeError("engine exposes no reset_prefix_cache and prefix caching "
                           "is not confirmed disabled; refusing to reload weights")
    result = reset()
    return {"method": "reset_prefix_cache",
            "result": None if result is None else bool(result)}


def resolve_encoder_cache_manager(engine):
    """In-process path to the scheduler's encoder-cache index.

    ``reload_weights`` clears the worker's encoder tensors, but the scheduler
    keeps its own index of which mm hashes are already encoded. Left intact it
    schedules a re-served image as cached, the runner finds nothing to encode and
    raises ``Encoder cache miss``. Reachable only with V1 multiprocessing off.
    """
    holder = _llm_engine(engine)
    client = getattr(holder, "engine_core", None)
    for candidate in (getattr(client, "engine_core", None), client, holder):
        scheduler = getattr(candidate, "scheduler", None)
        manager = getattr(scheduler, "encoder_cache_manager", None)
        if manager is not None:
            return manager
    return None


def _manager_attrs(manager) -> dict:
    try:
        return vars(manager)
    except TypeError:
        return {}


def _is_mm_hash(key) -> bool:
    return (isinstance(key, str) and len(key) >= 32
            and all(c in "0123456789abcdef" for c in key))


def _encoder_cache_state(manager) -> dict:
    state = {"manager": type(manager).__name__}
    for name in ("cache_size", "num_free_slots"):
        value = getattr(manager, name, None)
        if isinstance(value, int):
            state[name] = value
    state["hash_keyed_entries"] = {
        name: len(value) for name, value in _manager_attrs(manager).items()
        if isinstance(value, (dict, set)) and value
        and all(_is_mm_hash(key) for key in value)}
    return state


def reset_engine_encoder_cache(engine) -> dict:
    """Drop the scheduler's encoder-cache index so a reload re-encodes images.

    The engine is drained before this runs, so every entry is pure cache
    bookkeeping: clearing the hash-keyed containers and restoring the free-slot
    budget leaves the scheduler and the worker empty and consistent.
    """
    manager = resolve_encoder_cache_manager(engine)
    if manager is None:
        holder = _llm_engine(engine)
        client = getattr(holder, "engine_core", None)
        probe = {}
        for label, obj in (("llm_engine", holder), ("engine_core_client", client),
                           ("engine_core", getattr(client, "engine_core", None))):
            if obj is not None:
                probe[label] = {"type": type(obj).__name__,
                                "attrs": sorted(_manager_attrs(obj))[:40]}
        return {"manager": None,
                "skipped": "scheduler encoder-cache index not reachable in-process",
                "probe": probe}
    before = _encoder_cache_state(manager)
    for name in ("reset", "clear", "reset_cache", "clear_cache"):
        method = getattr(manager, name, None)
        if callable(method):
            method()
            return {"method": name, "before": before,
                    "after": _encoder_cache_state(manager)}
    pending = [(name, value) for name, value in _manager_attrs(manager).items()
               if isinstance(value, (dict, set)) and value
               and all(_is_mm_hash(key) for key in value)]
    freed = sum(v for _, value in pending if isinstance(value, dict)
                for v in value.values() if isinstance(v, int))
    for _, value in pending:
        value.clear()
    size = getattr(manager, "cache_size", None)
    if isinstance(size, int) and isinstance(getattr(manager, "num_free_slots", None), int):
        manager.num_free_slots = size
    else:
        for name, value in _manager_attrs(manager).items():
            if isinstance(value, int) and "free" in name:
                setattr(manager, name, value + freed)
    return {"method": "clear_hash_keyed", "cleared": [name for name, _ in pending],
            "freed_tokens": freed, "before": before,
            "after": _encoder_cache_state(manager)}


def build_vllm_request(render, messages: list[dict], frames, max_images: int) -> dict:
    """One offline-API request: rendered chat prompt plus its RGB frames."""
    if len(frames) > max_images:
        raise ValueError(f"request has {len(frames)} images but max_images={max_images}")
    request = {"prompt": render(messages)}
    if frames:
        request["multi_modal_data"] = {"image": _pil_frames(frames)}
    return request


def vllm_results(outputs, elapsed: float, batch_size: int) -> list[GenerateResult]:
    share = elapsed / batch_size
    results = []
    for output in outputs:
        completion = output.outputs[0]
        results.append(GenerateResult(text=completion.text.strip(),
                                      prompt_tokens=len(output.prompt_token_ids),
                                      output_tokens=len(completion.token_ids),
                                      seconds=share))
    return results


class VLLMVLM:
    """Greedy batched generation through one frozen vLLM offline engine.

    The actor and the summariser share the engine and the weights; only their
    prompts differ. ``processor``/``engine`` are injectable for model-free tests.
    """

    # vLLM's V1 sampler builds ``logprobs`` from the *original* logits, before
    # ``allowed_token_ids`` masks sampling, so a small top-k can omit legal
    # action tokens that rank low. Start wide enough to usually hold them and
    # widen once per run when it does not.
    SCORE_TOP_K_START = 64
    SCORE_TOP_K_MAX = 1024

    def __init__(self, cfg: ModelConfig, tensor_parallel_size: int = 1,
                 gpu_memory_utilization: float = 0.85, max_model_len: int = 8192,
                 max_images: int = 8, enforce_eager: bool = False,
                 max_num_seqs: int = 0, processor=None, engine=None):
        self.max_images = max_images
        self._score_top_k = self.SCORE_TOP_K_START
        if processor is None:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(cfg.model_path,
                                                      trust_remote_code=True)
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        if engine is None:
            engine = build_vllm_engine(
                cfg.model_path, dtype=cfg.dtype,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len, max_images=max_images,
                max_logprobs=self.SCORE_TOP_K_MAX, enforce_eager=enforce_eager,
                max_num_seqs=max_num_seqs)
        self.llm = engine

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def render(self, messages: list[dict], enable_thinking: bool = False) -> str:
        return apply_template(self.processor, messages, enable_thinking)

    def generate_batch(self, batch: Sequence[tuple[list[dict], list[np.ndarray]]],
                       max_new_tokens: int,
                       enable_thinking: bool = False) -> list[GenerateResult]:
        if not batch:
            return []
        requests = [build_vllm_request(
            lambda messages: self.render(messages, enable_thinking),
            messages, frames, self.max_images)
            for messages, frames in batch]
        from vllm import SamplingParams
        # keep specials when thinking is on so the end-of-thinking marker survives
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens,
                                skip_special_tokens=not enable_thinking)
        started = time.time()
        outputs = self.llm.generate(requests, params, use_tqdm=False)
        elapsed = time.time() - started
        if len(outputs) != len(batch):
            raise RuntimeError(f"vLLM returned {len(outputs)} results for "
                               f"{len(batch)} requests")
        return vllm_results(outputs, elapsed, len(batch))

    def action_candidates(self, actions: Sequence[str] = ACTION_WORDS,
                          prefill: str = ACTION_PREFILL) -> dict:
        sample = self.render([{"role": "system", "content": "You navigate a maze."},
                              {"role": "user", "content": "Choose the next action."}])
        return resolve_action_candidates(self.tokenizer, sample, actions, prefill)

    def score_batch(self, batch: Sequence[tuple[list[dict], list[np.ndarray]]],
                    candidates: dict, prefill: str = ACTION_PREFILL) -> list[ScoreResult]:
        """One forced choice per request over the legal action tokens.

        ``allowed_token_ids`` restricts the sampled token to the candidate ids,
        but this vLLM build reports ``logprobs`` from the unconstrained logits,
        so the candidate scores are read out of the reported top-k and
        renormalised over the legal set here.
        """
        if not batch:
            return []
        names = list(candidates)
        ids = [candidates[name]["token_id"] for name in names]
        requests = [build_vllm_request(self.render, messages, frames, self.max_images)
                    for messages, frames in batch]
        for request in requests:
            request["prompt"] = request["prompt"] + prefill
        started = time.time()
        outputs = self._score_requests(requests, ids, self._score_top_k)
        elapsed = time.time() - started
        if len(outputs) != len(batch):
            raise RuntimeError(f"vLLM returned {len(outputs)} score results for "
                               f"{len(batch)} requests")
        found = [_collect_candidates(self._first_entry(output), names, ids)
                 for output in outputs]
        missing = [i for i, scores in enumerate(found) if len(scores) < len(names)]
        if missing and self._score_top_k < self.SCORE_TOP_K_MAX:
            self._score_top_k = self.SCORE_TOP_K_MAX
            wide = self._score_requests([requests[i] for i in missing], ids,
                                        self.SCORE_TOP_K_MAX)
            for slot, output in zip(missing, wide):
                found[slot] = _collect_candidates(self._first_entry(output),
                                                  names, ids)
        for scores in found:
            absent = [name for name in names if name not in scores]
            if absent:
                raise RuntimeError(
                    f"vLLM logprobs (top {self._score_top_k}) are missing "
                    f"candidate(s) {absent}; these action tokens rank below the "
                    "reported window, so their probabilities cannot be scored")
        share = elapsed / len(batch)
        results = []
        for output, scores in zip(outputs, found):
            probs = _softmax(scores)
            choice = max(probs, key=probs.get)
            results.append(ScoreResult(
                choice=choice, probs=probs, logprobs=scores,
                prompt_tokens=len(output.prompt_token_ids), output_tokens=1,
                seconds=share,
                candidate_tokens={n: int(i) for n, i in zip(names, ids)},
                sampled_text=output.outputs[0].text.strip()))
        return results

    def _score_requests(self, requests, ids, top_k):
        from vllm import SamplingParams
        params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=top_k,
                                allowed_token_ids=ids, skip_special_tokens=True)
        return self.llm.generate(requests, params, use_tqdm=False)

    @staticmethod
    def _first_entry(output):
        completion = output.outputs[0]
        if not completion.logprobs:
            raise RuntimeError("vLLM returned no logprobs for the scored token")
        return completion.logprobs[0]


def _collect_candidates(entry: dict, names: list[str], ids: list[int]) -> dict:
    scores = {}
    for name, tid in zip(names, ids):
        item = entry.get(tid)
        if item is not None:
            scores[name] = float(getattr(item, "logprob", item))
    return scores
