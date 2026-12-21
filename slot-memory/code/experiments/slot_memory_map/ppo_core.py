"""Environment-agnostic online slot-map PPO core.

DoorKey and Crafter provide their own encoders, reward callbacks and maps;
this module holds the actor-critic, phase-indexed online map, imagination and
PPO update shared by both.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import nn
from torch.distributions import Categorical

from .slot_memory import SlotBinder, SlotMemory, TextMemory, local_embedding, train_binder
from .transition_map import phase_features


MODES = ('real', 'graph', 'slot', 'frontier')
GAMMA = 0.99
GAE_LAMBDA = 0.95


@lru_cache(maxsize=32768)
def fields(text):
    tokens = text.split()
    return dict(zip(tokens[::2], tokens[1::2]))


class ActorCritic(nn.Module):
    def __init__(self, input_size, action_count, encode):
        super().__init__()
        self.encode = encode
        self.body = nn.Sequential(nn.Linear(input_size, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, action_count)
        self.critic = nn.Linear(64, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.1)
        nn.init.zeros_(self.actor.bias)

    def forward(self, observation):
        hidden = self.body(observation)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

    @torch.no_grad()
    def sample(self, text, generator, greedy=False):
        observation = self.encode(text)
        device = next(self.parameters()).device
        if observation.device != device:
            observation = observation.to(device)
        logits, value = self(observation)
        log_probs = logits.log_softmax(-1)
        action = logits.argmax() if greedy else torch.multinomial(log_probs.exp(), 1, generator=generator)[0]
        return int(action), float(log_probs[action]), float(value)


@dataclass(frozen=True)
class Step:
    source: str
    action: int
    target: str
    reward: float
    terminal: bool
    log_prob: float = 0.0
    value: float = 0.0


class OnlineMap:
    """Observed action graph plus a phase index over all remembered states."""

    def __init__(self, action_names):
        self.action_names = tuple(action_names)
        content = TextMemory(local_embedding())
        binder = SlotBinder(content.embed.width, 16, self.action_names, conditional=True)
        self.memory = SlotMemory(content, binder)
        self.optimizer = torch.optim.AdamW(binder.parameters(), lr=0.003)
        self.edges = defaultdict(lambda: defaultdict(Counter))
        self.nodes = defaultdict(set)
        self.replay = []
        self.inferred = Counter()
        self.terminal = set()
        self.anchors = {}

    def update(self, traces, updates, generator):
        for layout, steps in traces:
            keys = self.memory.record_episode([steps[0].source, *[step.target for step in steps]],
                                              [self.action_names[step.action] for step in steps])
            self.nodes[layout].update(keys)
            for index, step in enumerate(steps):
                src, dst = keys[index:index + 2]
                self.edges[layout][src, step.action][dst, step.terminal] += 1
                self.replay.append((src, self.action_names[step.action], dst))
                if step.terminal:
                    self.terminal.add((layout, dst))
        if updates:
            train_binder(self.memory.binder, self.memory.content, self.replay, updates, 0.1,
                         optimizer=self.optimizer, generator=generator)
        self.refresh()

    def refresh(self):
        """Refresh phase addresses and per-layout anchors after binder changes."""
        self.memory.rebind()
        for layout, nodes in self.nodes.items():
            keys = sorted(nodes)
            self.anchors[layout] = (keys, phase_features(torch.stack([self.memory.addresses[key]
                                                                    for key in keys])))

    def text(self, key):
        return self.memory.content.get(key).text

    def id_for(self, text):
        return self.memory.content.add([text])[0]

    def prefixes(self, layout, root):
        pending = deque([root])
        paths = {root: []}
        while pending:
            node = pending.popleft()
            for action in range(len(self.action_names)):
                for target, terminal in self.edges[layout].get((node, action), {}):
                    if target not in paths and not terminal:
                        paths[target] = [*paths[node], action]
                        pending.append(target)
        return paths

    @torch.inference_mode()
    def predict(self, layout, source, action):
        if layout not in self.anchors or source not in self.nodes[layout]:
            return []
        keys, anchors = self.anchors[layout]
        phase = self.memory.addresses[source][None]
        predicted, _ = self.memory.binder.transition(phase, torch.tensor([action]))
        distances = (2 * (predicted.shape[-1] - (phase_features(predicted) @ anchors.T)[0])).clamp_min(0).sqrt()
        values, indices = distances.topk(min(2, len(keys)), largest=False)
        return [(keys[index], value) for index, value in zip(indices.tolist(), values.tolist())]

    def frontier(self, layout, root, limit, rng):
        options = []
        for node, path in self.prefixes(layout, root).items():
            if len(path) > limit:
                continue
            missing = [a for a in range(len(self.action_names)) if (node, a) not in self.edges[layout]]
            if missing:
                # Favor states with several untried actions, then charge travel.
                options.append((len(missing) - 0.10 * len(path), rng.random(), path))
        return max(options, default=(0, 0, []))[2]

    def explore(self, layout, text, rng, probed):
        source = self.id_for(text)
        missing = [action for action in range(len(self.action_names))
                   if (source, action) not in self.edges[layout] and (source, action) not in probed]
        if not missing:
            return rng.randrange(len(self.action_names))

        def uncertainty(action):
            candidates = self.predict(layout, source, action)
            if len(candidates) < 2:
                return (1.0, rng.random())
            return (candidates[0][1] / max(candidates[1][1], 1e-6), rng.random())

        return max(missing, key=uncertainty)

    def inferred_step(self, layout, source, action):
        """Task-specific hook; return a successor to add an inferred edge."""
        return None

    def imagined_step(self, layout, source, action, rng, infer):
        observed = self.edges[layout].get((source, action))
        if observed:
            (destination, terminal), = rng.choices(list(observed), weights=list(observed.values()))
            return destination, terminal, False
        if infer:
            destination = self.inferred_step(layout, source, action)
            if destination is not None:
                self.inferred[layout, source, action, destination] += 1
                return destination, False, True
        return None


def imagine(memory, actor, target_steps, horizon, rng, generator, infer, reward):
    roots = [(layout, key) for layout, edges in memory.edges.items()
             for key in sorted({source for source, _ in edges})]
    segments = []
    accepted = attempted = inferred = 0
    while accepted < target_steps and attempted < 4 * target_steps:
        layout, source = rng.choice(roots)
        steps = []
        for _ in range(horizon):
            text = memory.text(source)
            action, old_log_prob, value = actor.sample(text, generator)
            result = memory.imagined_step(layout, source, action, rng, infer)
            attempted += 1
            if result is None:
                break
            destination, terminal, inferred_step = result
            following = memory.text(destination)
            steps.append(Step(text, action, following,
                              reward(layout, source, action, destination, terminal, inferred_step),
                              terminal, old_log_prob, value))
            source = destination
            inferred += inferred_step
            accepted += 1
            if terminal or accepted >= target_steps or attempted >= 4 * target_steps:
                break
        if steps:
            segments.append((layout, steps))
    return segments, {'imagined_steps': accepted, 'imagined_attempts': attempted,
                      'imagined_inferred_steps': inferred}


@torch.no_grad()
def ppo_batch(actor, segments):
    all_steps = [step for _, steps in segments for step in steps]
    if not all_steps:
        return None
    device = next(actor.parameters()).device
    values = actor(torch.stack([actor.encode(step.target) for step in all_steps]).to(device))[1].tolist()
    advantages = []
    offset = 0
    for _, steps in segments:
        carry = 0.0
        trace = []
        for index in reversed(range(len(steps))):
            step = steps[index]
            live = float(not step.terminal)
            delta = step.reward + live * GAMMA * values[offset + index] - step.value
            carry = delta + live * GAMMA * GAE_LAMBDA * carry
            trace.append(carry)
        advantages.extend(reversed(trace))
        offset += len(steps)
    advantage = torch.tensor(advantages)
    returns = advantage + torch.tensor([step.value for step in all_steps])
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    return (torch.stack([actor.encode(step.source) for step in all_steps]).to(device),
            torch.tensor([step.action for step in all_steps]).to(device),
            torch.tensor([step.log_prob for step in all_steps]).to(device), returns.to(device),
            advantage.to(device))


def ppo_update(actor, optimizer, real, imagined, updates, generator, reducer=None):
    stats = Counter()
    device = next(actor.parameters()).device
    for _ in range(updates):
        real_count = 64 if imagined is None else 32
        indices = torch.randint(len(real[0]), (real_count,), generator=generator, device=device)
        data = [tensor[indices] for tensor in real]
        if imagined is not None:
            indices = torch.randint(len(imagined[0]), (64 - real_count,), generator=generator, device=device)
            data = [torch.cat((current, extra[indices])) for current, extra in zip(data, imagined)]
        obs, actions, old, returns, advantages = (tensor.to(device) for tensor in data)
        logits, values = actor(obs)
        distribution = Categorical(logits=logits)
        log_ratio = distribution.log_prob(actions) - old
        ratio = log_ratio.exp()
        loss = (-torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()
                + 0.25 * (values - returns).square().mean() - 0.01 * distribution.entropy().mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if reducer is not None:
            reducer(actor.parameters())
        nn.utils.clip_grad_norm_(actor.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
        stats['ppo_kl'] += float(((ratio - 1) - log_ratio).mean().detach()) / updates
    return dict(stats)
