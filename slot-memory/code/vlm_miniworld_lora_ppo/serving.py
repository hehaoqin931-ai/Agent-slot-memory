"""vLLM serving for the frozen-summary PPO rollout.

Both requests reuse ``nav_prompts`` verbatim, so the trainer feeds the actor and
the summariser exactly what the ``json_summary`` zero-shot evaluation feeds:

* actor: ``build_actor_messages(window, summary, actor_mode="json_line")`` —
  four frames, executed actions, env feedback and the committed summary text.
  The rendered chat gets the fixed ``{"action": "`` prefix and only the action
  word is sampled, from the three token ids verified after that prefix.
* writer: ``build_summary_messages(previous, frames, actions, ...)`` — nine
  frames and eight transitions per batch, frozen checkpoint, greedy.

The torch policy copy is used only for values, gradients and the sameness check
against the served distribution; it never picks an action.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .nav_history import Frame, Window
from .nav_prompts import (ACTOR_JSON_PREFILL, ACTION_SEMANTICS, ACTION_WORDS,
                          DEFAULT_TARGET, action_semantics, build_actor_messages)
from .vlm_backend import (apply_template, build_vllm_engine, cuda_memory_state,
                          engine_fingerprint, engine_is_idle,
                          release_vllm_engine, reload_engine_weights,
                          reload_weights_support, require_reload_support,
                          reset_engine_encoder_cache, reset_engine_prefix_cache,
                          resolve_action_candidates, resolve_model_runner,
                          served_param_digest)

SCORE_TOP_K = 64


def _pil(frames):
    from PIL import Image
    return [Image.fromarray(np.ascontiguousarray(frame, np.uint8)) for frame in frames]


def _freeze(value):
    """Hashable, order-stable form of a history field for the length cache."""
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def split_history(history):
    """Unpack ``(frames, actions, feedbacks, summary, first_index)``."""
    frames, actions, feedbacks = history[:3]
    summary = history[3] if len(history) > 3 else None
    first_index = int(history[4]) if len(history) > 4 else 0
    return list(frames), list(actions), list(feedbacks), summary, first_index


class JsonLinePromptBuilder:
    """``json_line`` actor renderer shared by vLLM serving and the torch copy."""

    def __init__(self, processor, target: str = DEFAULT_TARGET,
                 semantics: str | None = None):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.target = target
        self.semantics = semantics or ACTION_SEMANTICS
        self.prefill = ACTOR_JSON_PREFILL
        if getattr(self.tokenizer, "pad_token", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self._len_cache: dict = {}

    def messages(self, history) -> tuple[list[dict], list]:
        from .map_memory import is_map_memory, metadata, pixels
        frames, actions, feedbacks, summary, first_index = split_history(history)
        window = Window(first_index,
                        tuple(Frame(first_index + i, frame, "")
                              for i, frame in enumerate(frames)),
                        tuple(actions), tuple(feedbacks))
        messages, images = build_actor_messages(window, None if is_map_memory(summary) else summary, self.target,
                                    actor_mode="json_line",
                                    semantics=self.semantics)
        if is_map_memory(summary):
            if summary['through_step'] != first_index + len(frames) - 1:
                raise ValueError('map memory is stale for the decision frame')
            from langgraph_agent.egocentric_summary import attach_map
            messages, images = attach_map(messages, images, metadata(summary), pixels(summary))
        return messages, images

    def template(self, history, with_prefill: bool = True) -> str:
        return self.render(history, with_prefill)[0]

    def render(self, history, with_prefill: bool = True):
        messages, images = self.messages(history)
        text = apply_template(self.processor, messages, False)
        return (text + self.prefill if with_prefill else text), images

    def lengths(self, histories) -> list[tuple]:
        from .map_memory import is_map_memory, metadata
        out = []
        for history in histories:
            frames, actions, feedbacks, summary, first_index = split_history(history)
            map_mode = is_map_memory(summary)
            summary_key = metadata(summary) if map_mode else summary
            key = (tuple(frame.shape for frame in frames), tuple(actions),
                   _freeze(feedbacks), _freeze(summary_key), first_index)
            if key not in self._len_cache:
                text, frames = self.render(history)
                batch = self.processor(text=[text], images=[_pil(frames)],
                                       return_tensors="pt", padding=False)
                tokens = int(batch["attention_mask"].sum().item())
                value = (len(frames), tokens)
                if map_mode:
                    # Visual token counts also depend on the map dimensions.
                    value += (summary['width_pixels'], summary['height_pixels'])
                if len(self._len_cache) >= 4096:
                    self._len_cache.clear()
                self._len_cache[key] = value
            out.append(self._len_cache[key])
        return out

    def pack(self, histories, device, dtype) -> dict:
        from .policy import _to_device
        texts, images = [], []
        for history in histories:
            text, frames = self.render(history)
            texts.append(text)
            images.append(_pil(frames))
        batch = self.processor(text=texts, images=images, return_tensors="pt",
                               padding=False)
        lengths = batch["input_ids"].shape[1]
        if int(batch["attention_mask"][0].sum()) != lengths or any(
                int(mask.sum()) != lengths for mask in batch["attention_mask"][1:]):
            raise RuntimeError("prompt length grouping did not produce equal unpadded rows")
        return _to_device(batch, device, dtype)

    __call__ = pack


class VllmActorSampler:
    """Samples the constrained action slot and reads back its three-way scores.

    Each rank builds exactly one engine and keeps it for the whole run. Weight
    updates go through :meth:`reload`, which hot-swaps the served tensors in
    place; the engine is never torn down between PPO updates, because every
    rebuild leaked a full engine copy (4.59 GiB of live tensors per update).
    """

    def __init__(self, model_dir, builder: JsonLinePromptBuilder,
                 gpu_memory_utilization: float = 0.32, max_model_len: int = 8192,
                 max_images: int = 4, max_num_seqs: int = 0,
                 dtype: str = "bfloat16", engine=None, logger=print,
                 kv_cache_memory_bytes: int | None = None,
                 enable_prefix_caching: bool = False):
        self.builder = builder
        self.logger = logger
        self.model_dir = str(model_dir)
        self.engine_kwargs = {"dtype": dtype, "tensor_parallel_size": 1,
                              "gpu_memory_utilization": gpu_memory_utilization,
                              "max_model_len": max_model_len,
                              "max_images": max_images,
                              "max_logprobs": SCORE_TOP_K,
                              "max_num_seqs": max_num_seqs,
                              "kv_cache_memory_bytes": kv_cache_memory_bytes,
                              "enable_prefix_caching": enable_prefix_caching}
        if engine is None:
            engine = build_vllm_engine(self.model_dir, **self.engine_kwargs)
        self.llm = engine
        self.engine_identity = id(engine)
        self.policy_version = 0
        self.pending_policy_version = None
        self.failed_reload = None
        self.reloads: list[dict] = []
        self.absent_action_probes = 0
        self.last_prompt_tokens: list[list[int]] = []
        self._prefix_off: bool | None = None

    def fingerprint(self) -> dict:
        """The deployed build's reload surface and its actual cache config."""
        info = engine_fingerprint(self.llm)
        info["policy_version"] = self.policy_version
        info["engine_identity"] = self.engine_identity
        info["model_dir"] = self.model_dir
        info["reload_support"] = reload_weights_support(self.llm)
        return info

    def require_reload_support(self) -> dict:
        """Prove the hot-swap entry point exists before the first update."""
        support = require_reload_support(self.llm)
        self.logger(f"[serving] in-place weight reload available: {support}")
        return support

    def _prefix_caching_off(self) -> bool:
        if self._prefix_off is None:
            self._prefix_off = engine_fingerprint(self.llm).get(
                "enable_prefix_caching") is False
        return bool(self._prefix_off)

    def _served_params(self) -> dict | None:
        runner = resolve_model_runner(self.llm)
        if runner is None:
            return None
        digest = served_param_digest(runner)
        return None if digest is None else {"runner": type(runner).__name__, **digest}

    def reload(self, weights_dir, policy_version: int) -> dict:
        """Swap the served weights in place, bracketed by cache invalidation.

        Order matters: drain, sync, invalidate, reload, sync, invalidate again.
        The prefix reset only covers KV blocks, so the scheduler's encoder-cache
        index is dropped too — otherwise a re-served image is scheduled as
        already encoded while the worker's encoder tensors were just cleared.
        Any failure propagates — a partially replaced policy must never keep
        sampling — and the caller turns per-rank outcomes into one verdict.
        """
        if self.llm is None:
            raise RuntimeError("actor engine is closed; reload needs the resident engine")
        if id(self.llm) != self.engine_identity:
            raise RuntimeError("the actor engine object changed outside reload(); "
                               "the lifecycle contract is one resident engine per rank")
        idle = engine_is_idle(self.llm)
        if not idle["idle"]:
            raise RuntimeError(f"actor engine still has unfinished requests: {idle}")
        before = cuda_memory_state()
        params_before = self._served_params()
        started = time.time()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pre = reset_engine_prefix_cache(self.llm, self._prefix_caching_off())
        result = reload_engine_weights(self.llm, weights_dir)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        post = reset_engine_prefix_cache(self.llm, self._prefix_caching_off())
        encoder = reset_engine_encoder_cache(self.llm)
        seconds = time.time() - started
        after = cuda_memory_state()
        params_after = self._served_params()
        record = {
            "policy_version": int(policy_version),
            "weights_dir": str(weights_dir),
            "engine_identity": self.engine_identity,
            "engine_unchanged": id(self.llm) == self.engine_identity,
            "seconds": round(seconds, 3),
            "idle_check": idle,
            "prefix_cache_before": pre,
            "prefix_cache_after": post,
            "encoder_cache": encoder,
            "rpc_result": None if result is None else str(result)[:200],
            "memory_before": before,
            "memory_after": after,
            "allocated_delta_gib": (round(after["allocated_gib"] - before["allocated_gib"], 4)
                                    if "allocated_gib" in after else None),
            "free_delta_gib": (round(after["free_gib"] - before["free_gib"], 4)
                               if "free_gib" in after else None),
            "served_params_before": params_before,
            "served_params_after": params_after,
        }
        self.pending_policy_version = int(policy_version)
        self.model_dir = str(weights_dir)
        self.reloads.append(record)
        self.logger(f"[serving] loaded pending policy v{policy_version} from "
                    f"{weights_dir} in {seconds:.1f}s; allocated "
                    f"{before.get('allocated_gib')} -> {after.get('allocated_gib')} GiB; "
                    f"free {after.get('free_gib')} GiB")
        return record

    def commit_reload(self, version: int) -> None:
        if self.failed_reload or self.pending_policy_version != version:
            raise RuntimeError("cannot commit an unverified actor weight version")
        self.policy_version = version
        self.pending_policy_version = None

    def reject_reload(self, reason: str) -> None:
        self.failed_reload = reason

    def action_candidates(self) -> dict:
        sample = ([np.zeros((8, 8, 3), np.uint8)], [], [], None, 0)
        prompt = self.builder.template(sample, with_prefill=False)
        return resolve_action_candidates(self.builder.tokenizer, prompt,
                                         ACTION_WORDS, self.builder.prefill)

    def decide(self, histories, candidates: dict, temperature: float,
               seed: int | None = None, validation_request: bool = False) -> list[dict]:
        """One generate call per microbatch: sample the action, score all three."""
        if not histories:
            return []
        if self.failed_reload or (self.pending_policy_version is not None
                                  and not validation_request):
            raise RuntimeError("actor weight version is not committed for rollout")
        names = list(candidates)
        ids = [candidates[name]["token_id"] for name in names]
        requests = []
        for history in histories:
            text, frames = self.builder.render(history)
            request = {"prompt": text}
            if frames:
                request["multi_modal_data"] = {"image": _pil(frames)}
            requests.append(request)
        started = time.time()
        outputs = self._requests(requests, ids, temperature, seed, len(ids))
        elapsed = time.time() - started
        if len(outputs) != len(histories):
            raise RuntimeError(f"vLLM returned {len(outputs)} results for "
                               f"{len(histories)} requests")
        scores = [_collect(output, names, ids) for output in outputs]
        for row in scores:
            absent = [name for name in names if name not in row]
            if absent:
                raise RuntimeError(f"vLLM logprobs are missing action(s) {absent} "
                                   "from logprob_token_ids; verify the installed "
                                   "vLLM sampler supports explicit token scoring")
        self.last_prompt_tokens = [list(output.prompt_token_ids) for output in outputs]
        results = []
        for output, row in zip(outputs, scores):
            tokens = output.outputs[0].token_ids
            if len(tokens) != 1 or int(tokens[0]) not in ids:
                raise RuntimeError(f"vLLM did not sample one legal action token: {tokens}")
            values = torch.tensor([row[name] for name in names], dtype=torch.float64)
            if not torch.isfinite(values).all():
                raise RuntimeError("vLLM returned non-finite action scores")
            log_probs = values - torch.logsumexp(values, dim=0)
            results.append({
                "action": ids.index(int(tokens[0])),
                "probs": torch.exp(log_probs).tolist(),
                "logprobs": log_probs.tolist(),
                "prompt_tokens": len(output.prompt_token_ids),
                "seconds": elapsed / max(1, len(histories))})
        return results

    def _requests(self, requests, ids, temperature, seed, top_k):
        params = (_sampling_params(ids, top_k, temperature, None) if seed is None else
                  [_sampling_params(ids, top_k, temperature, seed + i * 104729)
                   for i in range(len(requests))])
        return self.llm.generate(requests, params, use_tqdm=False)

    def close(self) -> None:
        engine, self.llm = self.llm, None
        release_vllm_engine(engine)


class VllmSummarySampler:
    """Greedy four-line summary rewrites on one frozen vLLM engine."""

    def __init__(self, model_dir, processor, max_new_tokens: int = 320,
                 gpu_memory_utilization: float = 0.26, max_model_len: int = 8192,
                 max_images: int = 16, max_num_seqs: int = 0,
                 dtype: str = "bfloat16", engine=None,
                 kv_cache_memory_bytes: int | None = None):
        self.processor = processor
        self.max_new_tokens = int(max_new_tokens)
        if engine is None:
            engine = build_vllm_engine(
                str(model_dir), dtype=dtype, tensor_parallel_size=1,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len, max_images=max_images,
                max_num_seqs=max_num_seqs,
                kv_cache_memory_bytes=kv_cache_memory_bytes)
        self.llm = engine

    def generate(self, requests) -> list[str]:
        """``requests``: rendered chat messages plus their RGB frames."""
        if not requests:
            return []
        payload = []
        for messages, frames in requests:
            request = {"prompt": apply_template(self.processor, messages, False)}
            if frames:
                request["multi_modal_data"] = {"image": _pil(frames)}
            payload.append(request)
        from vllm import SamplingParams
        params = SamplingParams(temperature=0.0, max_tokens=self.max_new_tokens,
                                skip_special_tokens=True)
        outputs = self.llm.generate(payload, params, use_tqdm=False)
        if len(outputs) != len(requests):
            raise RuntimeError(f"vLLM returned {len(outputs)} summaries for "
                               f"{len(requests)} requests")
        return [output.outputs[0].text.strip() for output in outputs]

    def close(self) -> None:
        engine, self.llm = self.llm, None
        release_vllm_engine(engine)


class TrainableVllmSummarySampler(VllmSummarySampler):
    """Scored, hot-swappable writer engine for the trainable-summary variants.

    Prompts are identical to the frozen writer's. Two things differ: every
    continuation comes back with its sampled token ids and their served
    log-probs, so the torch writer copy can rescore the exact sequence and PPO
    ratios stay torch/torch; and the resident engine accepts in-place weight
    reloads, with the same drain/invalidate/verify/commit lifecycle as the actor.
    """

    def __init__(self, model_dir, processor, max_new_tokens: int = 320,
                 gpu_memory_utilization: float = 0.26, max_model_len: int = 8192,
                 max_images: int = 16, max_num_seqs: int = 0,
                 dtype: str = "bfloat16", engine=None,
                 kv_cache_memory_bytes: int | None = None, logger=print,
                 enable_prefix_caching: bool = False):
        self.logger = logger
        self.model_dir = str(model_dir)
        self.engine_kwargs = {"dtype": dtype, "tensor_parallel_size": 1,
                              "gpu_memory_utilization": gpu_memory_utilization,
                              "max_model_len": max_model_len,
                              "max_images": max_images,
                              "max_logprobs": SCORE_TOP_K,
                              "max_num_seqs": max_num_seqs,
                              "kv_cache_memory_bytes": kv_cache_memory_bytes,
                              "enable_prefix_caching": enable_prefix_caching}
        if engine is None:
            engine = build_vllm_engine(self.model_dir, **self.engine_kwargs)
        super().__init__(model_dir, processor, max_new_tokens=max_new_tokens,
                         engine=engine)
        self.engine_identity = id(engine)
        self.policy_version = 0
        self.pending_policy_version = None
        self.failed_reload = None
        self.reloads: list[dict] = []
        self._prefix_off: bool | None = None

    def _payload(self, requests):
        payload = []
        for messages, frames in requests:
            request = {"prompt": apply_template(self.processor, messages, False)}
            if frames:
                request["multi_modal_data"] = {"image": _pil(frames)}
            payload.append(request)
        return payload

    def generate_scored(self, requests, temperature: float,
                        seed: int | None = None,
                        validation_request: bool = False) -> list[dict]:
        """Sample continuations and return ids + per-token served log-probs."""
        if not requests:
            return []
        if self.failed_reload or (self.pending_policy_version is not None
                                  and not validation_request):
            raise RuntimeError("writer weight version is not committed for rollout")
        from vllm import SamplingParams
        params = []
        for index in range(len(requests)):
            kwargs = {"temperature": float(temperature),
                      "max_tokens": self.max_new_tokens, "logprobs": 1,
                      "skip_special_tokens": True, "top_p": 1.0, "top_k": -1,
                      "repetition_penalty": 1.0}
            if seed is not None:
                kwargs["seed"] = int(seed + index * 104729)
            params.append(SamplingParams(**kwargs))
        outputs = self.llm.generate(self._payload(requests), params, use_tqdm=False)
        if len(outputs) != len(requests):
            raise RuntimeError(f"vLLM returned {len(outputs)} summaries for "
                               f"{len(requests)} requests")
        rows = []
        for output in outputs:
            completion = output.outputs[0]
            ids = [int(token) for token in completion.token_ids]
            if not ids:
                raise RuntimeError("vLLM returned an empty writer continuation")
            if completion.logprobs is None or len(completion.logprobs) != len(ids):
                raise RuntimeError("vLLM returned no per-token logprobs for the "
                                   "writer continuation; PPO needs the sampled ids")
            logprobs = []
            for token_id, entry in zip(ids, completion.logprobs):
                item = entry.get(token_id)
                if item is None:
                    raise RuntimeError("served logprob is missing for a sampled "
                                       f"writer token: {token_id}")
                logprobs.append(float(getattr(item, "logprob", item)))
            rows.append({"text": completion.text.strip(), "token_ids": ids,
                         "logprobs": logprobs,
                         "prompt_tokens": len(output.prompt_token_ids),
                         "finish_reason": str(completion.finish_reason)})
        return rows

    def fingerprint(self) -> dict:
        info = engine_fingerprint(self.llm)
        info["policy_version"] = self.policy_version
        info["engine_identity"] = self.engine_identity
        info["model_dir"] = self.model_dir
        info["reload_support"] = reload_weights_support(self.llm)
        return info

    def require_reload_support(self) -> dict:
        support = require_reload_support(self.llm)
        self.logger(f"[serving] writer in-place weight reload available: {support}")
        return support

    def _prefix_caching_off(self) -> bool:
        if self._prefix_off is None:
            self._prefix_off = engine_fingerprint(self.llm).get(
                "enable_prefix_caching") is False
        return bool(self._prefix_off)

    def _served_params(self) -> dict | None:
        runner = resolve_model_runner(self.llm)
        if runner is None:
            return None
        digest = served_param_digest(runner)
        return None if digest is None else {"runner": type(runner).__name__, **digest}

    def reload(self, weights_dir, policy_version: int) -> dict:
        if self.llm is None:
            raise RuntimeError("writer engine is closed; reload needs the resident engine")
        if id(self.llm) != self.engine_identity:
            raise RuntimeError("the writer engine object changed outside reload(); "
                               "the lifecycle contract is one resident engine per rank")
        idle = engine_is_idle(self.llm)
        if not idle["idle"]:
            raise RuntimeError(f"writer engine still has unfinished requests: {idle}")
        before = cuda_memory_state()
        params_before = self._served_params()
        started = time.time()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pre = reset_engine_prefix_cache(self.llm, self._prefix_caching_off())
        result = reload_engine_weights(self.llm, weights_dir)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        post = reset_engine_prefix_cache(self.llm, self._prefix_caching_off())
        encoder = reset_engine_encoder_cache(self.llm)
        seconds = time.time() - started
        after = cuda_memory_state()
        record = {
            "policy_version": int(policy_version),
            "weights_dir": str(weights_dir),
            "engine_identity": self.engine_identity,
            "engine_unchanged": id(self.llm) == self.engine_identity,
            "seconds": round(seconds, 3),
            "idle_check": idle,
            "prefix_cache_before": pre,
            "prefix_cache_after": post,
            "encoder_cache": encoder,
            "rpc_result": None if result is None else str(result)[:200],
            "memory_before": before,
            "memory_after": after,
            "allocated_delta_gib": (round(after["allocated_gib"] - before["allocated_gib"], 4)
                                    if "allocated_gib" in after else None),
            "free_delta_gib": (round(after["free_gib"] - before["free_gib"], 4)
                               if "free_gib" in after else None),
            "served_params_before": params_before,
            "served_params_after": self._served_params(),
        }
        self.pending_policy_version = int(policy_version)
        self.model_dir = str(weights_dir)
        self.reloads.append(record)
        self.logger(f"[serving] writer loaded pending policy v{policy_version} from "
                    f"{weights_dir} in {seconds:.1f}s; allocated "
                    f"{before.get('allocated_gib')} -> {after.get('allocated_gib')} GiB")
        return record

    def commit_reload(self, version: int) -> None:
        if self.failed_reload or self.pending_policy_version != version:
            raise RuntimeError("cannot commit an unverified writer weight version")
        self.policy_version = version
        self.pending_policy_version = None

    def reject_reload(self, reason: str) -> None:
        self.failed_reload = reason


def _sampling_params(ids, top_k, temperature, seed):
    from vllm import SamplingParams
    kwargs = {"temperature": float(temperature), "max_tokens": 1,
              "allowed_token_ids": [int(i) for i in ids],
              "logprob_token_ids": [int(i) for i in ids],
              "logprobs": len(ids), "skip_special_tokens": True,
              "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}
    if seed is not None:
        kwargs["seed"] = int(seed)
    try:
        return SamplingParams(**kwargs)
    except TypeError as exc:
        raise RuntimeError("vLLM must support SamplingParams.logprob_token_ids; "
                           "top-k or forced-token score fallback is unsafe") from exc


def _collect(output, names: list[str], ids: list[int]) -> dict:
    completion = output.outputs[0]
    if not completion.logprobs:
        raise RuntimeError("vLLM returned no logprobs for the sampled token")
    entry = completion.logprobs[0]
    scores = {}
    for name, token_id in zip(names, ids):
        item = entry.get(token_id)
        if item is not None:
            scores[name] = float(getattr(item, "logprob", item))
    return scores


def env_semantics(env_cfg) -> str:
    return action_semantics(env_cfg.turn_step_deg, env_cfg.forward_step,
                            env_cfg.action_mode, room_step=env_cfg.room_step)
