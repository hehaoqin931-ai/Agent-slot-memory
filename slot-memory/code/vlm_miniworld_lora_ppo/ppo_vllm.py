"""Online PPO whose rollouts and evaluations are served by vLLM.

Every generated action and every evaluation episode goes through vLLM. vLLM has
no autograd, so one PyTorch copy of the same checkpoint keeps the LoRA adapter
and the value head, recomputes the behaviour log-probs and values from the
stored histories, and applies the PPO gradients. Between updates the adapter is
merged into the frozen base weights and a fresh vLLM engine is built from that
merged directory, which keeps the sampling weights identical to the training
weights without depending on multi-LoRA hot swapping.

The policy prompt carries the compact symbolic return of the previous step
(``action=FORWARD state=blocked``) next to the recent RGB frames. Rewards are
the first-visit exploration area, the terminal goal reward and a short-horizon
repeat-without-progress penalty; no privileged position, goal cell or coverage
value ever reaches the prompt.
"""
from __future__ import annotations

import gc
import json
import math
import shutil
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import EnvConfig, ModelConfig, PpoConfig
from .env import make_env
from .nav_prompts import (ACTION_PREFILL, ACTION_SEMANTICS, ACTION_WORDS,
                          DEFAULT_TARGET, SEMANTICS_SLOT, action_semantics)
from .policy import (ActionPolicy, LoRALinear, PolicyOutput, _to_device,
                     grouped_forward, load_model_and_processor)
from .vlm_backend import apply_template, release_vllm_engine, resolve_action_candidates

ACTION_STEP = {"LEFT": 0, "RIGHT": 1, "FORWARD": 2}
STATE_MOVED, STATE_BLOCKED, STATE_TURNED = "moved", "blocked", "turned"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".h5", ".ckpt")

PPO_SYSTEM = """You are navigating a first-person maze to find and reach the red box.
Choose exactly one primitive action. %%SEMANTICS%%

You see the most recent RGB frames. Between two frames one line reports the
executed action and its result: action=<NAME> state=<RESULT>. RESULT is moved
(the forward step advanced), blocked (the step hit a wall and did not advance)
or turned (the turn completed). The last frame is the current view. Trust the
state lines for contact and displacement; use the frames to decide what is
visible and where the opening or the red box lies.

If a forward attempt was blocked, or one action keeps producing no progress,
change the choice instead of repeating it.

Reply with exactly one action word: LEFT, RIGHT or FORWARD. Write nothing else."""


def _pil_frames(frames):
    from PIL import Image

    return [Image.fromarray(np.ascontiguousarray(frame, np.uint8)) for frame in frames]


def _state_line(action: str, state: str) -> str:
    return f"action={action} state={state}"


class PpoPromptBuilder:
    """Frames with ``action=NAME state=RESULT`` between them, then one prefill."""

    def __init__(self, processor, system_prompt: str = PPO_SYSTEM,
                 prefill: str = ACTION_PREFILL,
                 semantics: str = ACTION_SEMANTICS):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.system_prompt = system_prompt
        self.semantics = semantics
        self.prefill = prefill
        if getattr(self.tokenizer, "pad_token", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self._len_cache: dict = {}

    def messages(self, frames, actions, feedbacks, summary=None) -> list[dict]:
        if len(actions) != len(feedbacks) or len(frames) != len(actions) + 1:
            raise ValueError(
                f"malformed history: {len(frames)} frames, {len(actions)} actions, "
                f"{len(feedbacks)} feedbacks")
        content = [{"type": "text", "text": f"Target: {DEFAULT_TARGET}"}]
        if summary is not None:
            content.append({"type": "text",
                            "text": "Earlier memory:\n" + (summary.strip() or "none")})
        for position in range(len(frames)):
            if position:
                content.append({"type": "text",
                                "text": _state_line(actions[position - 1],
                                                    feedbacks[position - 1])})
            content.append({"type": "text", "text": f"frame {position}"})
            content.append({"type": "image"})
        return [{"role": "system",
                 "content": self.system_prompt.replace(SEMANTICS_SLOT,
                                                       self.semantics)},
                {"role": "user", "content": content}]

    def template(self, frames, actions, feedbacks, with_prefill: bool = True,
                 summary=None) -> str:
        text = apply_template(self.processor,
                              self.messages(frames, actions, feedbacks, summary),
                              False)
        return text + self.prefill if with_prefill else text

    def lengths(self, histories) -> list[tuple]:
        """Sort key per history: frame count plus rendered-text token count.

        Two histories may share a forward only when both numbers match, because
        the image placeholders expand to a fixed count per frame. Qwen3.5 mixes
        gated-delta-net (recurrent) blocks with full attention, so a row scored
        next to a longer, padded row sees different position ids and recurrent
        chunk boundaries; the same history then drifts by a large fraction of a
        nat between forwards. Equal key means pad-free, batch-invariant scoring.
        """
        out = []
        for history in histories:
            frames, actions, feedbacks = history[:3]
            summary = history[3] if len(history) > 3 else None
            key = (len(frames), tuple(actions), tuple(feedbacks), summary)
            if key not in self._len_cache:
                text = self.template(frames, actions, feedbacks, summary=summary)
                try:
                    tokens = len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
                except (TypeError, KeyError, AttributeError):
                    tokens = len(text)
                self._len_cache[key] = (len(frames), tokens)
            out.append(self._len_cache[key])
        return out

    def pack(self, histories, device, dtype) -> dict:
        texts, images = [], []
        for history in histories:
            frames, actions, feedbacks = history[:3]
            summary = history[3] if len(history) > 3 else None
            texts.append(self.template(frames, actions, feedbacks, summary=summary))
            images.append(_pil_frames(frames))
        batch = self.processor(text=texts, images=images, return_tensors="pt",
                               padding=False)
        return _to_device(batch, device, dtype)

    __call__ = pack


class PpoPolicy(ActionPolicy):
    """Frozen backbone + LoRA actor + value head, scored through the PPO prompt."""

    def __init__(self, model, processor, ids, lora, dtype, device,
                 semantics: str = ACTION_SEMANTICS):
        super().__init__(model, processor, ids, lora, dtype, device)
        self.builder = PpoPromptBuilder(processor, semantics=semantics)
        self.candidate_specs: dict = {}

    def forward_histories(self, histories, output_hidden: bool = True,
                          group_chunk: int = 8) -> PolicyOutput:
        return grouped_forward(self, histories, output_hidden=output_hidden,
                               chunk=group_chunk)


def build_ppo_policy(cfg: ModelConfig,
                     env: EnvConfig | None = None) -> tuple[PpoPolicy, dict]:
    """Load the checkpoint, resolve the three action-word tokens, freeze the rest."""
    semantics = (action_semantics(env.turn_step_deg, env.forward_step,
                                  env.action_mode, room_step=env.room_step)
                 if env is not None else ACTION_SEMANTICS)
    device = torch.device(cfg.device)
    model, processor, used = load_model_and_processor(cfg)
    builder = PpoPromptBuilder(processor, semantics=semantics)
    sample = builder.template([np.zeros((8, 8, 3), np.uint8)], [], [])
    specs = resolve_action_candidates(builder.tokenizer, sample, ACTION_WORDS,
                                      ACTION_PREFILL)
    ids = [specs[word]["token_id"] for word in ACTION_WORDS]
    policy = PpoPolicy(model, processor, ids, cfg.lora, getattr(torch, cfg.dtype),
                       device, semantics=semantics)
    policy.candidate_specs = specs
    policy.to(device)
    policy.model.eval()
    return policy, {"model_class": used, "action_token_ids": ids,
                    "action_candidates": specs, "action_semantics": semantics,
                    "tokenizer_class": type(builder.tokenizer).__name__}


@dataclass
class Transition:
    frames: list
    actions: list
    feedbacks: list
    action: int
    episode: int
    step: int
    reward: float = 0.0
    reward_explore: float = 0.0
    reward_goal: float = 0.0
    reward_penalty: float = 0.0
    terminated: bool = False
    truncated: bool = False
    old_logprob: float = 0.0
    old_value: float = 0.0
    next_value: float = 0.0
    advantage: float = 0.0
    returns: float = 0.0


@dataclass
class Chain:
    transitions: list
    end_history: tuple | None
    terminal: bool
    end_value: float = 0.0


class Runner:
    """One environment with the k-frame window and the repeat penalty."""

    def __init__(self, env, cfg_env: EnvConfig, cfg: PpoConfig,
                 rng: np.random.Generator, pairs, seed: int, worker: int = 0):
        self.env = env
        self.cfg = cfg_env
        self.ppo = cfg
        self.rng = rng
        self.pairs = pairs
        self.seed = int(seed)
        self.worker = int(worker)
        self.k = int(cfg.k)
        self.episodes = 0
        self.episode = 0
        self.frames: deque = deque(maxlen=self.k)
        self.transitions: deque = deque(maxlen=max(0, self.k - 1))
        self.recent: deque = deque(maxlen=cfg.penalty_window)
        self.cooldown = 0
        self.prev_xy = np.zeros(2, np.float64)
        self.last_explore = 0.0
        self.last_goal = 0.0
        self.last_step_cost = 0.0
        self.step_index = 0
        self.pair = None
        self.path: list[tuple[float, float]] = []

    def start(self, pair=None, heading: float | None = None,
              reset_seed: int | None = None) -> None:
        while True:
            if pair is not None:
                start, goal = tuple(pair[0]), tuple(pair[1])
            else:
                start, goal = self.pairs[int(self.rng.integers(len(self.pairs)))]
            chosen_heading = (math.radians(self.cfg.turn_step_deg) * int(
                self.rng.integers(self.cfg.scan_turns)) if heading is None
                              else float(heading))
            if reset_seed is None:
                self.seed += 1
                chosen_seed = self.seed
            else:
                chosen_seed = int(reset_seed)
                self.seed = chosen_seed
            try:
                obs, info = self.env.reset(
                    seed=chosen_seed,
                    options={"start": start, "goal": goal,
                             "heading": chosen_heading})
                break
            except ValueError as exc:
                if "placement rejected" not in str(exc):
                    raise
                if pair is not None:
                    raise
        self.frames.clear()
        self.transitions.clear()
        self.frames.append(obs)
        self.prev_xy = np.asarray(info["agent_xy"], np.float64)
        self.recent.clear()
        self.cooldown = 0
        self.last_explore = float(info["reward_explore"])
        self.last_goal = float(info["reward_goal"])
        self.last_step_cost = float(info.get("reward_step", 0.0))
        self.path = [tuple(float(v) for v in self.prev_xy)]
        self.heading0 = float(chosen_heading)
        self.episodes += 1
        self.episode = self.worker * 1_000_000 + self.episodes
        self.step_index = 0
        self.pair = (tuple(start), tuple(goal))

    def history(self) -> tuple[list, list, list]:
        actions = [action for action, _ in self.transitions]
        feedbacks = [state for _, state in self.transitions]
        return list(self.frames), actions, feedbacks

    def act(self, action_word: str) -> dict:
        before = self.prev_xy
        obs, _reward, terminated, truncated, info = self.env.step(ACTION_STEP[action_word])
        after = np.asarray(info["agent_xy"], np.float64)
        moved = float(np.linalg.norm(after - before))
        if action_word == "FORWARD":
            state = STATE_MOVED if moved >= 0.5 * self.cfg.forward_step else STATE_BLOCKED
        else:
            state = STATE_TURNED
        gained = float(info["delta_area"]) > 0.0
        self.recent.append((action_word, gained))
        penalty = 0.0
        if self.cooldown > 0:
            self.cooldown -= 1
        elif (len(self.recent) == self.ppo.penalty_window
              and not any(gain for _, gain in self.recent)
              and not info["success"]):
            counts = Counter(action for action, _ in self.recent)
            if max(counts.values()) >= self.ppo.penalty_same:
                penalty = -float(self.ppo.penalty_value)
                self.cooldown = int(self.ppo.penalty_cooldown)
        explore = float(info["reward_explore"]) - self.last_explore
        goal = float(info["reward_goal"]) - self.last_goal
        step_cost = float(info.get("reward_step", 0.0)) - self.last_step_cost
        self.last_explore = float(info["reward_explore"])
        self.last_goal = float(info["reward_goal"])
        self.last_step_cost = float(info.get("reward_step", 0.0))
        self.frames.append(obs)
        self.transitions.append((action_word, state))
        self.prev_xy = after
        self.path.append((float(after[0]), float(after[1])))
        self.step_index += 1
        return {"reward_explore": explore, "reward_goal": goal, "penalty": penalty,
                "reward_step": step_cost,
                "terminated": bool(terminated), "truncated": bool(truncated),
                "success": bool(info["success"]), "state": state, "moved": moved,
                "discovered": bool(info.get("discovered", False)),
                "target_visible": bool(info.get("target_visible", False)),
                "delta_area": float(info["delta_area"]),
                "coverage": float(info["coverage"])}


class VllmSampler:
    """One offline vLLM engine that samples the constrained three-action token."""

    def __init__(self, model_dir, cfg: PpoConfig, logger=print, engine=None):
        self.cfg = cfg
        self.logger = logger
        if engine is None:
            from .vlm_backend import build_vllm_engine
            engine = build_vllm_engine(
                str(model_dir), dtype="bfloat16", tensor_parallel_size=1,
                gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
                max_model_len=cfg.vllm_max_model_len,
                max_images=cfg.vllm_max_images,
                max_num_seqs=cfg.vllm_max_num_seqs)
        self.llm = engine
        self.last_prompt_tokens: list[list[int]] = []

    def sample(self, histories, builder: PpoPromptBuilder, ids, temperature: float,
               seed: int | None = None) -> list[int]:
        if not histories:
            return []
        requests = []
        for frames, actions, feedbacks in histories:
            requests.append({"prompt": builder.template(frames, actions, feedbacks),
                             "multi_modal_data": {"image": _pil_frames(frames)}})
        from vllm import SamplingParams

        kwargs = {"temperature": float(temperature), "max_tokens": 1,
                  "allowed_token_ids": [int(i) for i in ids],
                  "skip_special_tokens": True}
        if seed is not None:
            kwargs["seed"] = int(seed)
        outputs = self.llm.generate(requests, SamplingParams(**kwargs), use_tqdm=False)
        if len(outputs) != len(requests):
            raise RuntimeError(f"vLLM returned {len(outputs)} samples for "
                               f"{len(requests)} requests")
        self.last_prompt_tokens = [list(out.prompt_token_ids) for out in outputs]
        chosen = []
        for out in outputs:
            tokens = out.outputs[0].token_ids
            if len(tokens) != 1:
                raise RuntimeError(f"expected exactly one sampled token, got {tokens}")
            token = int(tokens[0])
            if token not in ids:
                raise RuntimeError(f"vLLM sampled token {token}, which is not one of "
                                   f"the action ids {ids}")
            chosen.append(ids.index(token))
        return chosen

    def close(self) -> None:
        engine, self.llm = self.llm, None
        release_vllm_engine(engine)


def _copy_sidecar_files(source, target: Path) -> None:
    for path in Path(source).iterdir():
        if not path.is_file():
            continue
        if path.name.endswith(WEIGHT_SUFFIXES) or path.name.endswith(".index.json"):
            continue
        dst = target / path.name
        if not dst.exists():
            shutil.copy2(path, dst)


def export_merged_weights(policy: ActionPolicy, source_dir, target_dir,
                          shards: int = 4) -> dict:
    """Write ``base.weight + scale * B @ A`` for every LoRA target.

    The result is a plain HF checkpoint: no ``.base``/``.lora_A`` key survives, so
    a fresh vLLM engine loads exactly the weights the trainer just updated. Merge
    and shard streaming keep only one shard of host copies alive at a time: the
    full 27B state dict would otherwise demand an extra ~54 GB of RAM.
    """
    from safetensors.torch import save_file

    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    _copy_sidecar_files(source_dir, target)
    wrapped = {name: module for name, module in policy.model.named_modules()
               if isinstance(module, LoRALinear)}
    config = policy.model.config
    tied = bool(getattr(config, "tie_word_embeddings", False)
                or getattr(getattr(config, "text_config", None),
                           "tie_word_embeddings", False))
    entries = []
    for name, param in policy.model.named_parameters(remove_duplicate=False):
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            continue
        if tied and name == "lm_head.weight":
            continue
        if name.endswith(".base.weight"):
            prefix = name[: -len(".base.weight")]
            module = wrapped.get(prefix)
            if module is None:
                raise RuntimeError(f"weight {name} has no LoRALinear module")
            entries.append((prefix + ".weight", param, module))
        else:
            entries.append((name, param, None))
    sizes = {key: param.numel() * param.element_size() for key, param, _ in entries}
    total = sum(sizes.values())
    limit = max(1, total // max(1, shards) + 1)
    weight_map, batch, batch_bytes, shard_index = {}, {}, 0, 0

    def flush():
        nonlocal batch, batch_bytes, shard_index
        if not batch:
            return
        filename = f"model-{shard_index + 1:05d}.safetensors"
        save_file(batch, str(target / filename))
        for key in batch:
            weight_map[key] = filename
        shard_index += 1
        batch, batch_bytes = {}, 0

    merged_count = 0
    for stale in target.glob("model-*.safetensors"):
        stale.unlink()
    with torch.no_grad():
        for key, param, module in entries:
            if module is None:
                tensor = param.detach().cpu().contiguous()
            else:
                low = module.lora_A.detach().float()
                high = module.lora_B.detach().float()
                merged = param.detach().float() + module.scale * (high @ low)
                tensor = merged.to(param.dtype).cpu().contiguous()
                merged_count += 1
            if batch and batch_bytes + sizes[key] > limit and shard_index + 1 < shards:
                flush()
            batch[key] = tensor
            batch_bytes += sizes[key]
    flush()
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (target / "model.safetensors.index.json").write_text(json.dumps(index))
    return {"dir": str(target), "tensors": len(entries), "merged": merged_count,
            "bytes": int(total)}


def verify_merged_dir(target) -> dict:
    """A merged checkpoint must be complete before any engine is pointed at it."""
    target = Path(target)
    index_path = target / "model.safetensors.index.json"
    if not index_path.is_file():
        raise RuntimeError(f"merged export has no index: {index_path}")
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map") or {}
    if not weight_map:
        raise RuntimeError(f"merged index has an empty weight_map: {index_path}")
    if not (target / "config.json").is_file():
        raise RuntimeError(f"merged export has no config.json: {target}")
    shard_sizes = {}
    for name in sorted(set(weight_map.values())):
        shard = target / name
        if not shard.is_file():
            raise RuntimeError(f"merged index references a missing shard: {shard}")
        size = shard.stat().st_size
        if size <= 0:
            raise RuntimeError(f"merged shard is empty: {shard}")
        shard_sizes[name] = size
    on_disk = sum(shard_sizes.values())
    declared = int((index.get("metadata") or {}).get("total_size", 0))
    # safetensors files carry a JSON header, so the on-disk total legitimately
    # exceeds the declared tensor bytes by a few KiB per shard.
    slack = max(4 * 1024 * 1024, int(0.01 * declared))
    if declared and not declared <= on_disk <= declared + slack:
        raise RuntimeError(f"merged shard sizes {on_disk} do not match the declared "
                           f"{declared} bytes (slack {slack})")
    return {"tensors": len(weight_map), "shards": len(shard_sizes),
            "shard_sizes": shard_sizes, "bytes_on_disk": on_disk,
            "bytes_declared": declared}


def export_merged_weights_staged(policy: ActionPolicy, source_dir, stage_root,
                                 tag: str, shards: int = 4) -> dict:
    """Export to a private dir, verify it, then publish it under ``tag``.

    The engine reads the published path only, so a half-written directory can
    never be loaded: shards land in ``<tag>.partial`` and the directory is
    renamed once the index and every shard check out.
    """
    stage_root = Path(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)
    final = stage_root / tag
    partial = stage_root / f"{tag}.partial"
    for stale in (final, partial):
        if stale.exists():
            shutil.rmtree(stale)
    report = export_merged_weights(policy, source_dir, partial, shards=shards)
    verification = verify_merged_dir(partial)
    (partial / "COMPLETE.json").write_text(json.dumps(
        {"tag": tag, "source_dir": str(source_dir), **verification}, indent=2))
    partial.rename(final)
    return {"dir": str(final), "tag": tag, **{k: v for k, v in report.items()
                                              if k != "dir"},
            "verification": verification}


def prune_merged_staging(stage_root, prefix: str, keep: Sequence[str]) -> list[str]:
    """Delete superseded versioned exports; staging dirs are scratch, not checkpoints."""
    stage_root = Path(stage_root)
    if not stage_root.is_dir():
        return []
    retained = set(keep)
    removed = []
    for path in sorted(stage_root.iterdir()):
        name = path.name
        if name in retained or not name.startswith(prefix):
            continue
        body = name[len(prefix):].removesuffix(".partial")
        if not body.isdigit():
            continue
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
        removed.append(name)
    return removed


def collect_rollout(sampler: VllmSampler, policy, runners: list[Runner], steps: int,
                    temperature: float, stats: dict, seed: int | None = None) -> list[Chain]:
    chains: list[Chain] = []
    open_chains: list[list[Transition]] = [[] for _ in runners]
    ids = policy.action_ids.tolist()
    for step in range(steps):
        histories = [runner.history() for runner in runners]
        actions = sampler.sample(histories, policy.builder, ids, temperature,
                                 seed=None if seed is None else seed + step)
        for index, runner in enumerate(runners):
            frames, executed, feedbacks = histories[index]
            transition = Transition(frames=frames, actions=executed,
                                    feedbacks=feedbacks, action=int(actions[index]),
                                    episode=runner.episode, step=runner.step_index)
            outcome = runner.act(ACTION_WORDS[actions[index]])
            transition.reward_explore = outcome["reward_explore"]
            transition.reward_goal = outcome["reward_goal"]
            transition.reward_penalty = outcome["penalty"]
            transition.reward = (outcome["reward_explore"] + outcome["reward_goal"]
                                 + outcome["penalty"] + outcome["reward_step"])
            transition.terminated = outcome["terminated"]
            transition.truncated = outcome["truncated"]
            open_chains[index].append(transition)
            stats["steps"] += 1
            stats["penalty_events"] += int(outcome["penalty"] < 0.0)
            stats["blocked"] += int(outcome["state"] == STATE_BLOCKED)
            stats["coverage_sum"] += outcome["coverage"]
            if transition.terminated or transition.truncated:
                chains.append(Chain(open_chains[index],
                                    None if transition.terminated else runner.history(),
                                    terminal=transition.terminated))
                open_chains[index] = []
                stats["episodes"] += 1
                stats["success"] += int(outcome["success"])
                stats["episode_steps"] += runner.step_index
                stats["return_sum"] += stats["episode_reward"] + transition.reward
                stats["episode_reward"] = 0.0
                runner.start()
            else:
                stats["episode_reward"] += transition.reward
    for index, runner in enumerate(runners):
        if open_chains[index]:
            chains.append(Chain(open_chains[index], runner.history(), terminal=False))
            open_chains[index] = []
    return chains


def rescore(policy, chains: list[Chain], microbatch: int) -> int:
    """Behaviour log-probs and values from the trainer copy, then next values."""
    transitions = [t for chain in chains for t in chain.transitions]
    ends = [chain for chain in chains if chain.end_history is not None]
    if transitions:
        policy.model.eval()
        with torch.no_grad():
            for start in range(0, len(transitions), microbatch):
                chunk = transitions[start:start + microbatch]
                out = policy.forward_histories([(t.frames, t.actions, t.feedbacks)
                                                for t in chunk])
                actions = torch.tensor([t.action for t in chunk],
                                       device=out.logits.device)
                logp = out.log_probs().gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                for item, value, prob in zip(chunk, out.value.tolist(), logp.tolist()):
                    item.old_value = float(value)
                    item.old_logprob = float(prob)
            for start in range(0, len(ends), microbatch):
                chunk = ends[start:start + microbatch]
                out = policy.forward_histories([chain.end_history for chain in chunk])
                for chain, value in zip(chunk, out.value.tolist()):
                    chain.end_value = float(value)
    for chain in chains:
        last = len(chain.transitions) - 1
        for index, transition in enumerate(chain.transitions):
            if index < last:
                transition.next_value = chain.transitions[index + 1].old_value
            elif chain.terminal:
                transition.next_value = 0.0
            else:
                transition.next_value = chain.end_value
    return len(transitions)


def compute_gae(chains: list[Chain], cfg: PpoConfig) -> int:
    count = 0
    for chain in chains:
        advantage = 0.0
        for transition in reversed(chain.transitions):
            boundary = transition.terminated or transition.truncated
            delta = (transition.reward + cfg.gamma * transition.next_value
                     - transition.old_value)
            advantage = delta + (0.0 if boundary else cfg.gamma * cfg.lam * advantage)
            transition.advantage = advantage
            transition.returns = advantage + transition.old_value
            count += 1
    return count


def ratio_check(policy, transitions: list[Transition], limit: int = 32,
                logp_tol: float = 3.0, prob_tol: float = 0.8) -> dict:
    """Compare a fresh recompute against the stored behaviour log-probs.

    The distance is a diagnostic, not a training signal: even pad-free forwards
    pick different kernels for different batch sizes, and Qwen3.5's bf16
    gated-delta-net blocks amplify that into a few tenths of a nat. The hard
    limit only catches what this check exists for — a different prompt, image
    batch or weight set — so a size-dependent numerical drift no longer kills an
    otherwise healthy run. Every deviation is reported in the update record.
    """
    stride = max(1, len(transitions) // limit)
    sample = transitions[::stride][:limit]
    with torch.no_grad():
        out = policy.forward_histories([(t.frames, t.actions, t.feedbacks)
                                        for t in sample])
    actions = torch.tensor([t.action for t in sample], device=out.logits.device)
    logp = out.log_probs().gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    old = torch.tensor([t.old_logprob for t in sample], device=out.logits.device)
    logp_dev = float((logp - old).abs().max().detach())
    prob_dev = float((logp.exp() - old.exp()).abs().max().detach())
    if logp_dev > logp_tol or prob_dev > prob_tol:
        raise RuntimeError(
            f"recomputed policy differs from the behaviour log-probs: max |delta "
            f"log-prob| = {logp_dev:.4f} (limit {logp_tol}), max |delta prob| = "
            f"{prob_dev:.4f} (limit {prob_tol})")
    return {"ratio_deviation": logp_dev, "prob_deviation": prob_dev}


def _microbatches(items, size: int):
    for start in range(0, len(items), max(1, size)):
        yield items[start:start + max(1, size)]


def ppo_update(policy, chains: list[Chain], cfg: PpoConfig,
               optimizer: torch.optim.Optimizer, rng: np.random.Generator,
               logger=print) -> dict:
    transitions = [t for chain in chains for t in chain.transitions]
    if not transitions:
        return {"transitions": 0}
    advantages = torch.tensor([t.advantage for t in transitions], dtype=torch.float32)
    returns = torch.tensor([t.returns for t in transitions], dtype=torch.float32)
    normalised = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    for transition, adv, ret in zip(transitions, normalised.tolist(), returns.tolist()):
        transition.advantage = adv
        transition.returns = ret
    check = ratio_check(policy, transitions, logp_tol=cfg.ratio_logp_tol,
                        prob_tol=cfg.ratio_prob_tol)
    params = policy.trainable_parameters()
    stats = {"transitions": len(transitions), **check,
             "updates": 0, "approx_kl": [], "clip_fraction": [], "entropy": [],
             "policy_loss": [], "value_loss": [], "stop": "epochs"}
    action_counts = [0, 0, 0]
    for epoch in range(cfg.epochs):
        order = rng.permutation(len(transitions))
        policy.model.train()
        for index in range(0, len(order), cfg.minibatch):
            group = [transitions[int(i)] for i in order[index:index + cfg.minibatch]]
            optimizer.zero_grad(set_to_none=True)
            total = len(group)
            kl_sum = clip_sum = entropy_sum = policy_sum = value_sum = 0.0
            for chunk in _microbatches(group, cfg.microbatch):
                out = policy.forward_histories([(t.frames, t.actions, t.feedbacks)
                                                for t in chunk])
                actions = torch.tensor([t.action for t in chunk],
                                       device=out.logits.device)
                old_logp = torch.tensor([t.old_logprob for t in chunk],
                                        device=out.logits.device)
                old_value = torch.tensor([t.old_value for t in chunk],
                                         device=out.logits.device)
                adv = torch.tensor([t.advantage for t in chunk],
                                   device=out.logits.device)
                ret = torch.tensor([t.returns for t in chunk],
                                   device=out.logits.device)
                logp = out.log_probs().gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp(logp - old_logp)
                policy_loss = -torch.min(
                    ratio * adv,
                    torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * adv).mean()
                value_loss = F.mse_loss(out.value, ret)
                entropy = out.entropy().mean()
                loss = (policy_loss + cfg.value_coef * value_loss
                        - cfg.entropy_coef * entropy)
                (loss * (len(chunk) / total)).backward()
                with torch.no_grad():
                    for item in chunk:
                        action_counts[item.action] += 1
                    kl_sum += float(((ratio - 1.0) - torch.log(ratio.clamp_min(1e-12)))
                                    .mean()) * len(chunk)
                    clip_sum += float(((ratio - 1.0).abs() > cfg.clip).float().mean()) * len(chunk)
                    entropy_sum += float(entropy) * len(chunk)
                    policy_sum += float(policy_loss) * len(chunk)
                    value_sum += float(value_loss) * len(chunk)
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            stats["updates"] += 1
            stats["approx_kl"].append(kl_sum / total)
            stats["clip_fraction"].append(clip_sum / total)
            stats["entropy"].append(entropy_sum / total)
            stats["policy_loss"].append(policy_sum / total)
            stats["value_loss"].append(value_sum / total)
            if kl_sum / total > 1.5 * cfg.target_kl:
                stats["stop"] = f"kl_gate(epoch={epoch})"
                logger(f"[ppo-vllm] early stop: approx_kl={kl_sum / total:.4f}")
                break
        if stats["stop"] != "epochs":
            break
    for key in ("approx_kl", "clip_fraction", "entropy", "policy_loss", "value_loss"):
        values = stats[key]
        stats[key] = float(np.mean(values)) if values else 0.0
    total_actions = max(1, sum(action_counts))
    stats["action_fraction"] = [count / total_actions for count in action_counts]
    return stats


def _verify_prompt_tokens(sampler: VllmSampler, policy, history) -> dict:
    """vLLM must see exactly the token sequence the trainer scores.

    The comparison uses the processor's expanded ids (vision placeholders are
    expanded per image), not the bare tokenizer text, so a vision-resize or
    placeholder mismatch fails here instead of silently training on a different
    input than the one the rollout was sampled from.
    """
    inputs = policy.builder([history], policy.device, policy.dtype)
    mask = inputs["attention_mask"][0].to(torch.bool)
    expected = inputs["input_ids"][0][mask].tolist()
    actual = sampler.last_prompt_tokens[0] if sampler.last_prompt_tokens else []
    if expected != actual:
        mismatch = next((i for i, (a, b) in enumerate(zip(expected, actual))
                         if a != b), min(len(expected), len(actual)))
        raise RuntimeError(
            "vLLM and the trainer tokenize the same policy prompt differently "
            f"({len(expected)} vs {len(actual)} tokens, first mismatch at {mismatch}); "
            "the rollout log-probs would belong to a different input. Check the "
            "processor/image settings before training.")
    return {"prompt_tokens": len(expected)}


def move_trainer(policy, device, logger=None) -> None:
    """Park the torch copy on ``device`` and release the old allocations.

    vLLM reserves its budget as a fraction of total VRAM *minus* the torch peak
    it observed, so a resident 27B trainer and a 27B engine cannot fit on one
    card no matter how the fraction is set. Parking the trainer on the host
    while the engine is alive makes the engine's budget nearly the whole card.
    """
    device = torch.device(device)
    if device == policy.device:
        return
    policy.set_device(device)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if logger is not None:
        logger(f"[ppo-vllm] trainer on {device.type}")


def train_ppo_vllm(policy, cfg_env: EnvConfig, cfg: PpoConfig, pairs, out_dir,
                   model_path: str, seed: int = 0, logger=print,
                   save_adapter=None, sampler_factory=None, envs=None,
                   merged_dir=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rl_env = replace(cfg_env, episode_cap=cfg.episode_cap)
    if envs is None:
        envs = [make_env(rl_env) for _ in range(cfg.n_envs)]
    runners = [Runner(env, rl_env, cfg, np.random.default_rng(seed + 1000 + i), pairs,
                      seed=seed * 100000 + i * 1000, worker=i)
               for i, env in enumerate(envs)]
    for runner in runners:
        runner.start()
    factory = sampler_factory or VllmSampler
    # The merged checkpoint is a multi-GB safetensors rewrite per update; OSS
    # mounts reject it (errno 95), so callers hand us a node-local path.
    merged_dir = Path(merged_dir) if merged_dir else out_dir / "merged"
    home = policy.device

    def build_sampler():
        if cfg.trainer_offload:
            move_trainer(policy, torch.device("cpu"), logger)
        return factory(merged_dir, cfg, logger=logger)

    export = export_merged_weights(policy, model_path, merged_dir)
    logger(f"[ppo-vllm] merged export {export['tensors']} tensors "
           f"({export['merged']} LoRA targets, {export['bytes'] / 1e9:.1f} GB)")
    sampler = build_sampler()
    ids = policy.action_ids.tolist()
    canary = [runner.history() for runner in runners]
    sampler.sample(canary, policy.builder, ids, 0.0, seed=seed)
    token_report = _verify_prompt_tokens(sampler, policy, canary[0])
    optimizer = torch.optim.AdamW(
        [{"params": policy.lora_parameters(), "lr": cfg.lr_lora},
         {"params": policy.value_parameters(), "lr": cfg.lr_value}])
    history_path = out_dir / "history.jsonl"
    if history_path.exists():
        history_path.unlink()
    env_steps = 0
    updates = 0
    history = []
    started = time.time()
    while env_steps < cfg.total_steps:
        stats = {"episodes": 0, "success": 0, "steps": 0, "episode_steps": 0,
                 "penalty_events": 0, "blocked": 0, "coverage_sum": 0.0,
                 "episode_reward": 0.0, "return_sum": 0.0}
        rollout_seconds = time.time()
        chains = collect_rollout(sampler, policy, runners, cfg.rollout_steps,
                                 cfg.temperature, stats, seed=seed + env_steps)
        rollout_seconds = time.time() - rollout_seconds
        sampler.close()
        if cfg.trainer_offload:
            move_trainer(policy, home, logger)
        count = rescore(policy, chains, cfg.rescore_microbatch)
        if count == 0:
            sampler = build_sampler()
            continue
        compute_gae(chains, cfg)
        update_stats = ppo_update(policy, chains, cfg, optimizer, rng, logger=logger)
        env_steps += count
        updates += 1
        record = {"update": updates, "env_steps": env_steps,
                  "seconds": round(time.time() - started, 1),
                  "rollout_seconds": round(rollout_seconds, 1),
                  "episodes": stats["episodes"],
                  "success_rate": (stats["success"] / stats["episodes"]
                                   if stats["episodes"] else 0.0),
                  "mean_coverage": (stats["coverage_sum"] / max(1, stats["steps"])),
                  "penalty_events": stats["penalty_events"],
                  "blocked_fraction": stats["blocked"] / max(1, stats["steps"]),
                  "return_per_completed_episode": (stats["return_sum"] / stats["episodes"]
                                                   if stats["episodes"] else 0.0),
                  **update_stats}
        history.append(record)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        logger(f"[ppo-vllm] {record}")
        if save_adapter and cfg.save_every and env_steps % cfg.save_every == 0:
            save_adapter(out_dir / f"ppo_{env_steps}.pt",
                         {"env_steps": env_steps, "update": updates})
        if env_steps >= cfg.total_steps:
            break
        export = export_merged_weights(policy, model_path, merged_dir)
        sampler = build_sampler()
    if sampler.llm is not None:
        sampler.close()
    if cfg.trainer_offload:
        move_trainer(policy, home, logger)
    return {"env_steps": env_steps, "updates": updates, "history": history,
            "merged_dir": str(merged_dir), "token_report": token_report,
            "action_fraction": history[-1]["action_fraction"] if history else [1 / 3] * 3}


def assign_pairs(pairs, episodes: int, seed: int, offset: int = 0) -> list:
    """Deterministic slice of the seeded permutation over the held-out split.

    With the same seed, shards ``assign_pairs(pairs, n, seed, r * n)`` concatenate
    into the full ``assign_pairs(pairs, ranks * n, seed)``, and any shard's prefix
    equals the same-length single-process selection — sharded evals stay
    pairwise-comparable with single-process evals.
    """
    if episodes <= 0 or offset < 0 or offset + episodes > len(pairs):
        raise ValueError(f"empty pair slice: episodes={episodes} offset={offset} "
                         f"pairs={len(pairs)}")
    rng = np.random.default_rng(seed + 777)
    order = rng.permutation(len(pairs))
    return [(tuple(pairs[order[i]][0]), tuple(pairs[order[i]][1]))
            for i in range(offset, offset + episodes)]


def evaluate_vllm(policy, sampler: VllmSampler, cfg_env: EnvConfig, cfg: PpoConfig,
                  pairs, episodes: int = 24, seed: int = 0, temperature: float = 0.0,
                  offset: int = 0, max_workers: int | None = None,
                  logger=print) -> dict:
    """Episodes on held-out pairs, all decisions through vLLM; 0.0 = greedy."""
    rl_env = replace(cfg_env, episode_cap=cfg.episode_cap)
    workers = max(1, min(episodes, max_workers or cfg.n_envs, len(pairs)))
    envs = [make_env(rl_env) for _ in range(workers)]
    assigned = assign_pairs(pairs, episodes, seed, offset)
    runners = [Runner(env, cfg_env, cfg, np.random.default_rng(seed + 9000 + i),
                      pairs, seed=seed * 100000 + 9000 * 1000 + i, worker=i)
               for i, env in enumerate(envs)]
    for index, runner in enumerate(runners):
        runner.start(assigned[index])
    queued = workers  # restart from the queue so no pair is run twice
    idle = [False] * workers
    records = []
    totals = [{"reward": 0.0, "steps": 0, "penalty": 0, "blocked": 0,
               "coverage": 0.0} for _ in runners]
    ids = policy.action_ids.tolist()
    step = 0
    while len(records) < episodes:
        live = [i for i in range(workers) if not idle[i]]
        if not live:
            break  # every assigned pair already reported
        histories = [runners[i].history() for i in live]
        actions = sampler.sample(histories, policy.builder, ids, temperature,
                                 seed=seed + step)
        step += 1
        for position, index in enumerate(live):
            runner = runners[index]
            outcome = runner.act(ACTION_WORDS[actions[position]])
            slot = totals[index]
            slot["reward"] += (outcome["reward_explore"] + outcome["reward_goal"]
                               + outcome["penalty"])
            slot["steps"] += 1
            slot["penalty"] += int(outcome["penalty"] < 0.0)
            slot["blocked"] += int(outcome["state"] == STATE_BLOCKED)
            slot["coverage"] = outcome["coverage"]
            if outcome["terminated"] or outcome["truncated"]:
                records.append({"success": outcome["success"], "steps": runner.step_index,
                                "reward": slot["reward"], "penalty": slot["penalty"],
                                "blocked": slot["blocked"], "coverage": slot["coverage"],
                                "start": runner.pair[0], "goal": runner.pair[1],
                                "heading0": round(runner.heading0, 4),
                                "path": [[round(x, 2), round(z, 2)]
                                         for x, z in runner.path]})
                totals[index] = {"reward": 0.0, "steps": 0, "penalty": 0, "blocked": 0,
                                 "coverage": 0.0}
                if len(records) < episodes and queued < len(assigned):
                    runner.start(assigned[queued])
                    queued += 1
                else:
                    idle[index] = True
    # the final synchronous step can finish several episodes at once
    records = records[:episodes]
    summary = {
        "episodes": len(records),
        "temperature": float(temperature),
        "success_rate": float(np.mean([r["success"] for r in records])),
        "mean_steps": float(np.mean([r["steps"] for r in records])),
        "mean_reward": float(np.mean([r["reward"] for r in records])),
        "mean_coverage": float(np.mean([r["coverage"] for r in records])),
        "mean_blocked": float(np.mean([r["blocked"] for r in records])),
        "penalty_events": int(np.sum([r["penalty"] for r in records])),
    }
    for env in envs:
        env.close()
    logger(f"[ppo-vllm-eval] {summary}")
    return {"summary": summary, "episodes": records}
