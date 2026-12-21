import random

import torch
from torch import nn

from experiments.slot_memory_map.slot_memory import PhaseBinder, local_embedding
from experiments.slot_memory_map.transition_map import phase_features, wrap
from langgraph_agent.slot_binding import ActionSlotBinder

from ..core.schemas import CRAFTER_ACTIONS


class MatrixTransition(PhaseBinder):
    """Absolute periodic successor under an action-conditioned matrix."""

    def __init__(self, width, action_width, slots):
        super().__init__(width, slots)
        self.projection = nn.Linear(action_width, slots ** 2)

    def predict(self, phase, action):
        weights = self.projection(action).reshape(-1, self.slots, self.slots)
        return wrap(torch.bmm(weights, phase.sin().unsqueeze(-1)).squeeze(-1) * self.slots)


class DiscreteTransition(PhaseBinder):
    def __init__(self, width, slots):
        super().__init__(width, slots)
        self.rotations = nn.Embedding(len(CRAFTER_ACTIONS), slots)
        nn.init.normal_(self.rotations.weight, std=0.15)

    def predict(self, phase, action):
        return wrap(phase + self.rotations(action))


class PhaseDynamicsEngine:
    def __init__(self, cfg, width):
        self.cfg = cfg
        self.action_embedder = local_embedding(128)
        self.action_cache = {}
        self.rng = random.Random(cfg.seed)
        self.optimizer_steps = 0
        self.mean_phase_shift_rad = 0.0
        self.distinct_replay = 0
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.seed)
            if cfg.transition_model == "discrete":
                self.model = DiscreteTransition(width, cfg.slots)
            else:
                binder = MatrixTransition if cfg.transition_model == "matrix" else ActionSlotBinder
                self.model = binder(width, 256, cfg.slots)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate)

    def _encode(self, action):
        if self.cfg.transition_model == "discrete":
            if action not in CRAFTER_ACTIONS:
                raise ValueError("Discrete dynamics require the Crafter action vocabulary")
            return torch.tensor(CRAFTER_ACTIONS.index(action))
        command = " ".join(action.casefold().split())
        return self.action_embedder([command, command.partition(" ")[0]]).flatten()

    def actions(self, actions):
        if len(self.action_cache) > 4096:
            self.action_cache.clear()
        for action in dict.fromkeys(actions):
            if action not in self.action_cache:
                self.action_cache[action] = self._encode(action)
        return torch.stack([self.action_cache[action] for action in actions])

    def train(self, fresh, history, updates):
        if not fresh or not updates or not self.cfg.enable_phase:
            return
        distinct = set()
        shifts = []
        for _ in range(updates):
            past = self.rng.sample(history, min(len(history), self.cfg.replay_batch_size))
            distinct.update((edge.episode, edge.step) for edge in past)
            rows = [*fresh, *past]
            losses, _, target, phase = self.batch_objective(rows)
            loss = losses[:len(fresh)].mean()
            if past:
                loss = (loss + losses[len(fresh):].mean()) / 2
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.optimizer_steps += 1
            with torch.no_grad():
                shifts.append(float(wrap(self.model.bind(target) - phase).abs().mean()))
        self.mean_phase_shift_rad = sum(shifts) / len(shifts)
        self.distinct_replay = len(distinct)

    def batch_objective(self, rows):
        source = torch.stack([row.source for row in rows])
        target = torch.stack([row.target for row in rows])
        actions = self.actions([row.action for row in rows])
        aliases = (target[:, None, :] == target[None, :, :]).all(-1)
        prediction = self.model.predict(self.model.bind(source), actions)
        phase = self.model.bind(target)
        logits = (phase_features(prediction) @ phase_features(phase).T) / 0.08
        positive = logits.masked_fill(~aliases, -torch.inf).logsumexp(-1)
        losses = logits.logsumexp(-1) - positive + (1 - (prediction - phase).cos()).mean(-1)
        accuracy = aliases.gather(1, logits.argmax(-1, keepdim=True)).float().mean()
        return losses, accuracy, target, phase
