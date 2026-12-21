"""Matched update schedules and frozen prediction using the existing phase Binder."""
from dataclasses import dataclass
import hashlib
import random
import time

import torch
from torch.nn import functional as F

from ..slot_binding import SlotBank, phase_features, wrap
from .evidence import WIDTH, vectors
from .public import ACTIONS, digest


@dataclass(frozen=True)
class Edge:
    demo: int
    step: int
    source: int
    target: int
    action: str


def edges_for(demos):
    edges, offset = [], 0
    for d, demo in enumerate(demos):
        edges.append([Edge(d, i, offset+i, offset+i+1, o.action)
                      for i, o in enumerate(demo[1:])])
        offset += len(demo)
    return edges


def seeded(seed, scope, purpose):
    return random.Random(int(digest([seed, *scope, purpose])[:16], 16))


def schedule(edges, updates, size, sampler, seed, scope, *, match_recent=False):
    if sampler == "none" and updates:
        raise ValueError("sampler none requires U=0")
    pool = [edge for demo in edges for edge in demo]
    eligible = edges[-1] if sampler == "recent" else pool
    size = min(size, len(edges[-1]) if match_recent else len(eligible))
    rng = seeded(seed, scope, "replay")
    batches = [("fresh", batch) for batch in edges]
    if updates:
        batch = list(eligible) if size == len(eligible) else rng.sample(eligible, size)
        for index in range(updates):
            if index and sampler != "fixed" and size < len(eligible):
                batch = rng.sample(eligible, size)
            batches.append(("replay", batch))
    return batches, size, len(eligible) <= size


def tensor_digest(obj):
    hash_ = hashlib.sha256()

    def visit(value):
        if torch.is_tensor(value):
            data = value.detach().cpu().contiguous()
            hash_.update(str((data.dtype, tuple(data.shape))).encode())
            hash_.update(data.numpy().tobytes())
        elif isinstance(value, dict):
            for key, child in sorted(value.items()):
                visit(key)
                visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                visit(child)
        else:
            hash_.update(repr(value).encode())
    visit(obj)
    return hash_.hexdigest()


class Binder:
    def __init__(self, seed, device):
        with torch.random.fork_rng(devices=[]):
            bank = SlotBank(0, 0, 0, seed=seed)
        self.model = bank.binder.to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=bank.optimizer.defaults["lr"])
        self.device = device
        self.action_vectors = dict(zip(ACTIONS, bank.action_vectors(ACTIONS).to(device)))
        if self.model.width != 3 * WIDTH:
            raise ValueError("Binder does not match the protocol input width")
        self.initial_digest = tensor_digest(self.model.state_dict())

    def state_digest(self):
        return tensor_digest([self.model.state_dict(), self.optimizer.state_dict()])

    def update(self, rows, batch, triplets, *, distinct_moves=False):
        start = time.perf_counter()
        keys = list(dict.fromkeys(key for e in batch for key in (e.source, e.target)))
        index = {key: i for i, key in enumerate(keys)}
        subset = rows[keys]
        source = [index[e.source] for e in batch]
        target = [index[e.target] for e in batch]
        actions = torch.stack([self.action_vectors[e.action] for e in batch])
        _, groups = torch.unique(subset, dim=0, return_inverse=True)
        aliases = groups[target, None] == groups[None, :]
        phases = self.model.bind(subset)
        prediction = self.model.predict(phases[source], actions)
        logits = phase_features(prediction) @ phase_features(phases).T / .08
        positives = logits.masked_fill(~aliases, -torch.inf)
        transition = (logits.logsumexp(dim=-1) - positives.logsumexp(dim=-1)
                      + (1 - (prediction - phases[target]).cos()).mean(dim=-1)).mean()
        alignment = transition.new_zeros(())
        if triplets:
            ids = [node for triplet in triplets for node in triplet]
            i, p, n = self.model.bind(rows[ids]).reshape(-1, 3, self.model.slots).unbind(1)
            pos = (1 + (i-p).cos().mean(dim=-1)) / 2
            neg = (1 + (i-n).cos().mean(dim=-1)) / 2
            alignment = F.softplus((neg-pos+.1)/.1).mean()
        # Opt-in only for successful, injective moves. Blocked/self-loop actions in
        # general environments are legitimate and must not be given this prior.
        action_loss = transition.new_zeros(())
        if distinct_moves:
            controls = torch.stack(list(self.action_vectors.values()))
            count = len(controls)
            sources = phases[source].repeat_interleave(count, dim=0)
            forecasts = self.model.predict(sources, controls.repeat(len(batch), 1))
            forecasts = forecasts.view(len(batch), count, -1)
            scores = (forecasts-phases[target, None]).cos().mean(-1)
            idx = torch.tensor([list(self.action_vectors).index(e.action) for e in batch],
                               device=rows.device)
            different = groups[source] != groups[target]
            if different.any():
                self_score = (prediction-phases[source]).cos().mean(-1)
                logits_action = torch.cat([scores, self_score[:, None]], dim=1)
                action_loss = F.cross_entropy(logits_action[different]/.04, idx[different])
        loss = transition + .25 * alignment + action_loss
        if not loss.isfinite():
            raise FloatingPointError("non-finite Binder loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float("inf"),
                                              error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            shift = wrap(self.model.bind(subset) - phases).abs().mean()
        return dict(transition_loss=float(transition.detach()), alignment_loss=float(alignment.detach()),
                    **({"action_loss": float(action_loss.detach())} if distinct_moves else {}),
                    grad_norm=float(grad), mean_phase_shift=float(shift),
                    elapsed_ms=1000*(time.perf_counter()-start))

    @torch.inference_mode()
    def bind(self, rows):
        result = self.model.bind(rows.to(self.device))
        if not result.isfinite().all():
            raise FloatingPointError("non-finite Binder phase")
        return result

    @torch.inference_mode()
    def scores(self, sources, action_sequences, index_phases):
        query = self.bind(sources)
        for step in zip(*action_sequences):
            query = self.model.predict(query, torch.stack([self.action_vectors[a] for a in step]))
        return (phase_features(query) @ phase_features(index_phases).T).cpu()


def fit(rows, edges, triplets, *, arm, budgets, batch, sampler, seed, scope, device,
        match_recent=False):
    binder = Binder(seed, device)
    if arm == "R":
        yield 0, binder, []
        return
    batches, actual, no_contrast = schedule(edges, max(budgets), batch, sampler, seed, scope,
                                            match_recent=match_recent)
    rng = seeded(seed, scope, "alignment")
    rows = rows.to(device)
    events, previous = [], None
    seen = set()
    for index, (stage, selected) in enumerate(batches, 1):
        # The second demo is unavailable for alignment during the first fresh update.
        align = rng.sample(triplets, min(8, len(triplets))) if arm == "L" and index >= len(edges) else []
        ids = {(e.demo, e.step) for e in selected}
        jaccard = (len(ids & previous) / len(ids | previous)
                   if previous is not None and stage == "replay" else None)
        seen.update(ids)
        event = binder.update(rows, selected, align)
        events.append(dict(event, update_index=index, fresh_or_replay=stage, support_N=min(index, len(edges)),
                           edge_ids=sorted(ids), batch_digest=digest(sorted(ids)), unique_count=len(ids),
                           cumulative_unique=len(seen), triplet_count=len(align),
                           skip_reason=("no_weak_triplets" if not triplets else "second_demo_unavailable")
                           if arm == "L" and not align else None, adjacent_jaccard=jaccard,
                           batch_size=actual if stage == "replay" else len(selected),
                           no_sampling_contrast=no_contrast))
        previous = ids if stage == "replay" else None
        if index - len(edges) in budgets:
            yield index - len(edges), binder, list(events)


def features(demos, schemas, mode, history=3):
    return torch.cat([vectors(d, s, mode=mode, history=history) for d, s in zip(demos, schemas)])
