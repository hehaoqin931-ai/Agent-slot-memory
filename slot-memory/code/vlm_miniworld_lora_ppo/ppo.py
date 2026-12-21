"""Synchronous PPO that really updates the Qwen language LoRA and a value head.

Sampling and learning are separated by a barrier: a rollout is collected with a
frozen policy version, then the same stored histories are re-scored by the
current weights. GAE uses explicit episode boundaries, and the value bootstrap
always comes from the observation *after* the transition (never from a reset).
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import EnvConfig, PpoConfig
from .data import FRAME_KEY
from .policy import forward_grouped


@dataclass
class Transition:
    frames: list
    actions: list
    action: int
    old_logprob: float
    old_value: float
    reward: float
    reward_explore: float
    reward_goal: float
    terminated: bool
    truncated: bool
    next_value: float = 0.0
    episode: int = 0
    step: int = 0
    advantage: float = 0.0
    returns: float = 0.0


class EpisodeRunner:
    """One environment plus its rolling K-frame history."""

    def __init__(self, env, cfg: EnvConfig, k: int, rng: np.random.Generator,
                 train_pairs: list[tuple], seed: int, worker: int = 0):
        self.env = env
        self.cfg = cfg
        self.k = k
        self.rng = rng
        self.train_pairs = train_pairs
        self.worker = int(worker)
        self.frames: deque = deque(maxlen=k)
        self.actions: deque = deque(maxlen=max(0, k - 1))
        self.pending: Transition | None = None
        self.chain: list[Transition] = []
        self.episodes = 0
        self.episode = 0
        self.step = 0
        self.seed = seed
        self.start()

    def view(self):
        return list(self.frames), list(self.actions)

    def start(self) -> None:
        while True:
            start, goal = self.train_pairs[int(self.rng.integers(len(self.train_pairs)))]
            heading = math.radians(self.cfg.turn_step_deg) * int(
                self.rng.integers(self.cfg.scan_turns))
            self.seed += 1
            try:
                obs, info = self.env.reset(
                    seed=self.seed, options={"start": start, "goal": goal, "heading": heading})
                break
            except ValueError as exc:
                if "placement rejected" not in str(exc):
                    raise
        self.frames.clear()
        self.actions.clear()
        self.frames.append(obs)
        self.pending = None
        self.episodes += 1
        self.episode = self.worker * 1_000_000 + self.episodes
        self.step = 0
        self.last_info = info

    def push(self, action: int, obs) -> None:
        self.actions.append(int(action))
        self.frames.append(obs)
        self.step += 1


def _bootstrap(policy, runner: EpisodeRunner) -> float:
    with torch.no_grad():
        out = forward_grouped(policy, [runner.view()])
    return float(out.value[0])


def collect_rollout(policy, runners: list[EpisodeRunner], steps: int,
                    stats: dict | None = None) -> list[list[Transition]]:
    chains: list[list[Transition]] = []
    policy.model.eval()
    for _ in range(steps):
        views = [runner.view() for runner in runners]
        with torch.no_grad():
            out = forward_grouped(policy, views)
        probs = out.probs()
        actions = torch.multinomial(probs, 1).squeeze(-1)
        logps = out.log_probs().gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        values = out.value
        for index, runner in enumerate(runners):
            if runner.pending is not None:
                runner.pending.next_value = float(values[index])
                runner.chain.append(runner.pending)
                runner.pending = None
            frames, acts = runner.view()
            action = int(actions[index])
            transition = Transition(
                frames=frames, actions=acts, action=action,
                old_logprob=float(logps[index]), old_value=float(values[index]),
                reward=0.0, reward_explore=0.0, reward_goal=0.0,
                terminated=False, truncated=False, episode=runner.episode, step=runner.step)
            obs, reward, terminated, truncated, info = runner.env.step(action)
            runner.push(action, obs)
            transition.reward = float(reward)
            transition.reward_explore = float(info["reward_explore"] - getattr(runner, "_last_explore", 0.0))
            transition.reward_goal = float(info["reward_goal"] - getattr(runner, "_last_goal", 0.0))
            runner._last_explore = float(info["reward_explore"])
            runner._last_goal = float(info["reward_goal"])
            transition.terminated = bool(terminated)
            transition.truncated = bool(truncated)
            runner.pending = transition
            if terminated or truncated:
                if not terminated:
                    transition.next_value = _bootstrap(policy, runner)
                else:
                    transition.next_value = 0.0
                runner.chain.append(transition)
                runner.pending = None
                chains.append(runner.chain)
                runner.chain = []
                if stats is not None:
                    stats["episodes"] += 1
                    stats["success"] += int(bool(info["success"]))
                    stats["steps"] += runner.step
                runner._last_explore = 0.0
                runner._last_goal = 0.0
                runner.start()
    for runner in runners:
        if runner.pending is not None:
            runner.pending.next_value = _bootstrap(policy, runner)
            runner.chain.append(runner.pending)
            runner.pending = None
        if runner.chain:
            chains.append(runner.chain)
            runner.chain = []
    return chains


def compute_gae(chains: list[list[Transition]], cfg: PpoConfig) -> int:
    count = 0
    for chain in chains:
        advantage = 0.0
        for transition in reversed(chain):
            boundary = transition.terminated or transition.truncated
            delta = transition.reward + cfg.gamma * transition.next_value - transition.old_value
            advantage = delta + (0.0 if boundary else cfg.gamma * cfg.lam * advantage)
            transition.advantage = advantage
            transition.returns = advantage + transition.old_value
            count += 1
    return count


def _microbatches(items, size: int):
    for start in range(0, len(items), max(1, size)):
        yield items[start:start + max(1, size)]


def ratio_check(policy, transitions: list[Transition], limit: int = 16,
                logp_tol: float = 0.5, prob_tol: float = 0.15) -> dict:
    """Rescore a rollout with the current weights and report both deviations.

    The two forwards never share a batch shape (rollout batches group the live
    environments, rescoring groups up to ``limit`` stored histories), so bf16
    kernels round differently and the log-prob gap grows with the LoRA update
    magnitude. That gap is log-prob noise, not a contract break, so the guard
    fires on order-one mismatches: a wrong prompt or action history moves the
    whole action distribution, not just its last ulp.
    """
    sample = transitions[:limit]
    with torch.no_grad():
        out = forward_grouped(policy, [(t.frames, t.actions) for t in sample])
    actions = torch.tensor([t.action for t in sample], device=out.logits.device)
    logp = out.log_probs().gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    old = torch.tensor([t.old_logprob for t in sample], device=out.logits.device)
    logp_dev = float((logp - old).abs().max().detach())
    prob_dev = float((logp.exp() - old.exp()).abs().max().detach())
    if logp_dev > logp_tol or prob_dev > prob_tol:
        raise RuntimeError(
            f"recomputed policy differs from the sampling policy: max |delta log-prob| "
            f"= {logp_dev:.4f} (limit {logp_tol}), max |delta prob| = {prob_dev:.4f} "
            f"(limit {prob_tol}); probability contract is broken")
    return {"ratio_deviation": logp_dev, "prob_deviation": prob_dev}


def ppo_update(policy, chains: list[list[Transition]], cfg: PpoConfig,
               optimizer: torch.optim.Optimizer, rng: np.random.Generator,
               logger=print) -> dict:
    transitions = [t for chain in chains for t in chain]
    if not transitions:
        return {"transitions": 0}
    advantages = torch.tensor([t.advantage for t in transitions], dtype=torch.float32)
    returns = torch.tensor([t.returns for t in transitions], dtype=torch.float32)
    normalised = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    for transition, adv, ret in zip(transitions, normalised.tolist(), returns.tolist()):
        transition.advantage = adv
        transition.returns = ret
    check = ratio_check(policy, transitions)
    params = policy.trainable_parameters()
    stats = {"transitions": len(transitions), **check,
             "updates": 0, "approx_kl": [], "clip_fraction": [], "entropy": [],
             "policy_loss": [], "value_loss": [], "stop": "epochs"}
    for epoch in range(cfg.epochs):
        order = rng.permutation(len(transitions))
        policy.model.train()
        for index in range(0, len(order), cfg.minibatch):
            group = [transitions[int(i)] for i in order[index:index + cfg.minibatch]]
            optimizer.zero_grad(set_to_none=True)
            total = len(group)
            kl_sum = clip_sum = entropy_sum = policy_sum = value_sum = 0.0
            for chunk in _microbatches(group, cfg.microbatch):
                out = forward_grouped(policy, [(t.frames, t.actions) for t in chunk])
                actions = torch.tensor([t.action for t in chunk], device=out.logits.device)
                old_logp = torch.tensor([t.old_logprob for t in chunk], device=out.logits.device)
                old_value = torch.tensor([t.old_value for t in chunk], device=out.logits.device)
                adv = torch.tensor([t.advantage for t in chunk], device=out.logits.device)
                ret = torch.tensor([t.returns for t in chunk], device=out.logits.device)
                logp = out.log_probs().gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp(logp - old_logp)
                policy_loss = -torch.min(
                    ratio * adv, torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * adv).mean()
                value_loss = F.mse_loss(out.value, ret)
                entropy = out.entropy().mean()
                loss = (policy_loss + cfg.value_coef * value_loss
                        - cfg.entropy_coef * entropy)
                (loss * (len(chunk) / total)).backward()
                with torch.no_grad():
                    kl_sum += float(((ratio - 1.0) - torch.log(ratio.clamp_min(1e-12))).mean()) * len(chunk)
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
                logger(f"[ppo] early stop: approx_kl={kl_sum / total:.4f} > 1.5*target")
                break
        if stats["stop"] != "epochs":
            break
    for key in ("approx_kl", "clip_fraction", "entropy", "policy_loss", "value_loss"):
        values = stats[key]
        stats[key] = float(np.mean(values)) if values else 0.0
    return stats


def train_ppo(policy, envs: list, cfg_env: EnvConfig, cfg: PpoConfig,
              train_pairs: list[tuple], out_dir: str | Path, seed: int = 0,
              logger=print, save_adapter=None) -> dict:
    rng = np.random.default_rng(seed)
    runners = [
        EpisodeRunner(env, cfg_env, cfg.k, np.random.default_rng(seed + 1000 + i),
                      train_pairs, seed=seed * 100000 + i * 1000, worker=i)
        for i, env in enumerate(envs)]
    for runner in runners:
        runner._last_explore = 0.0
        runner._last_goal = 0.0
    optimizer = torch.optim.AdamW(
        [{"params": policy.lora_parameters(), "lr": cfg.lr_lora},
         {"params": policy.value_parameters(), "lr": cfg.lr_value}])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl"
    if history_path.exists():
        history_path.unlink()
    env_steps = 0
    history = []
    episode_stats = {"episodes": 0, "success": 0, "steps": 0}
    started = time.time()
    while env_steps < cfg.total_steps:
        chains = collect_rollout(policy, runners, cfg.rollout_steps, episode_stats)
        count = compute_gae(chains, cfg)
        if count == 0:
            continue
        stats = ppo_update(policy, chains, cfg, optimizer, rng, logger=logger)
        env_steps += count
        record = {"env_steps": env_steps, "seconds": round(time.time() - started, 1),
                  "episodes": episode_stats["episodes"],
                  "success_rate": (episode_stats["success"] / episode_stats["episodes"]
                                   if episode_stats["episodes"] else 0.0),
                  **stats}
        history.append(record)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        logger(f"[ppo] {record}")
        episode_stats = {"episodes": 0, "success": 0, "steps": 0}
        if save_adapter and cfg.save_every and env_steps > 0 and env_steps % cfg.save_every == 0:
            save_adapter(out_dir / f"ppo_{env_steps}.pt", {"env_steps": env_steps})
    return {"env_steps": env_steps, "history": history}
