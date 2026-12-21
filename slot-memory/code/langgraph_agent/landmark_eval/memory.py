"""Observation-only graph search and action-conditioned phase retrieval."""
from collections import defaultdict
from functools import lru_cache
import heapq
import random

import torch
from torch.nn.functional import normalize

from ..slot_binding import SlotBank, phase_features, wrap
from ..stitched_v2.evidence import encode
from ..stitched_v2.learning import Binder, Edge, tensor_digest

from .public import MOVES, View


def rotate(v, k):
    return View(v.cue, v.exits[k:]+v.exits[:k], v.action)


@lru_cache(maxsize=16000)
def feature(history):
    v = history[-1]
    past = tuple(f'{i}:{old.cue}:{old.exits}:{new.action}'
                 for i, (old, new) in enumerate(zip(history[-2::-1], history[:0:-1])))
    return torch.cat([encode(('cue:'+v.cue,)), encode(('open:'+v.exits,)), encode(past)])


class MatrixTransition(torch.nn.Module):
    """Predict the absolute successor using an action-conditioned linear map on sin(z)."""
    def __init__(self, original):
        super().__init__()
        self.router = original.router
        self.slots = original.slots
        self.width = original.width
        self.proj = torch.nn.Linear(original.control.in_features, self.slots**2)

    def bind(self, rows):
        return wrap(self.router(rows))

    def predict(self, phase, action):
        weights = self.proj(action).reshape(-1, self.slots, self.slots)
        return wrap(torch.bmm(weights, phase.sin().unsqueeze(-1)).squeeze(-1)*self.slots)


def snapshots(rows, batches, actions, seed, budgets, sampler, device, objective="base"):
    """Each prefix restarts from identical initialization. No query inputs."""
    model = Binder(seed, device)
    if objective in ('matrix', 'matrix_contrast'):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model.model = MatrixTransition(model.model).to(device)
        model.optimizer = torch.optim.AdamW(model.model.parameters(), lr=model.optimizer.defaults['lr'])
        model.initial_digest = tensor_digest(model.model.state_dict())
    bank = SlotBank(0, 0, 0, seed=seed)
    model.action_vectors = dict(zip(actions, bank.action_vectors(actions).to(device)))
    rows = rows.to(device)
    yield 'random', model, []
    pool = [e for b in batches for e in b]
    rng = random.Random(seed)
    size = min(len(pool), 32)
    fixed = rng.sample(pool, size)
    events = []
    for i in range(len(batches)+max(budgets)):
        u = i-len(batches)+1
        if u <= 0:
            batch = batches[i]
        elif sampler == 'fixed' or u == 1:
            batch = fixed
        else:
            batch = rng.sample(pool, size)
        update = model.update(rows, batch, [], distinct_moves=objective in ("contrast", "matrix_contrast"))
        events.append(dict(update, step=i+1, replay=max(0, u),
                           selected=[(e.demo, e.step) for e in batch]))
        if u in budgets:
            yield f'slot_{u}', model, list(events)


def histories(trace):
    return [trace[max(0, i-2):i+1] for i in range(len(trace))]


class Evidence:
    """Rows are demonstration occurrences. A backtrack is derived only for search."""
    def __init__(self, traces, queries):
        self.traces = traces
        self.batches, self.hist = [], []
        self.exits = defaultdict(list)
        for d, trace in enumerate(traces):
            start = len(self.hist)
            self.hist.extend(histories(trace))
            batch = []
            for i, v in enumerate(trace[1:]):
                a = start+i
                turn = MOVES.index(v.action)
                batch.append(Edge(d, i, a, a+1, v.action))
                self.exits[a].append((turn, a+1, 0))
                self.exits[a+1].append((2, a, (turn+2)%4))
            self.batches.append(batch)
        self.n = len(self.hist)
        self.rows = torch.stack([feature(t) for t in self.hist])
        self.hist.extend(q[-3:] for q in queries)
        # For each occurrence index and new heading, calculate the observable scan.
        # Search can align episodes using any rotation consistent with the scan.
        catalog = defaultdict(list)
        self.states, vectors = [], []
        for i, t in enumerate(self.hist):
            for k in range(4):
                v = rotate(t[-1], k)
                self.states.append(v)
                vectors.append(feature(t[:-1]+(v,)) if not k else feature((v,)))
                if i < self.n:
                    catalog[v[:2]].append((i, k))
        self.all_rows = torch.stack(vectors)
        self.adj = []
        self.matches = []
        for v in self.states:
            links = []
            matches = catalog[v[:2]]
            self.matches.append(matches)
            for j, k in matches:
                for turn, b, landing in self.exits[j]:
                    links.append(((turn-k)%4, b*4+landing, j*4+k))
            self.adj.append(links)

    def arms(self, seed, budgets, sampler, device, objective="base"):
        yield 'graph', None, []
        yield 'context', None, []
        yield from snapshots(self.rows, self.batches, MOVES, seed, budgets, sampler, device, objective)


class Search:
    @torch.inference_mode()
    def __init__(self, data, arm, model):
        self.data = data
        self.arm = arm
        if model is None:
            self.embed = normalize(data.all_rows)
            self.pred = None
        else:
            phase = model.bind(data.all_rows)
            self.embed = phase_features(phase).cpu()/model.model.slots**.5
            predictions = [model.model.predict(phase, model.action_vectors[m].expand(len(phase), -1))
                           for m in MOVES]
            self.pred = phase_features(torch.stack(predictions)).cpu()/model.model.slots**.5
        # Compute only candidate-compatible links. No truth alignment or global heading.
        # Incoming room signatures in the reference frame of the last move.
        self.behind = []
        for j in range(len(data.states)):
            idx, orientation = divmod(j, 4)
            self.behind.append({data.states[4*b+(k+2)%4][:2]
                                for turn, b, k in data.exits.get(idx, ())
                                if (turn-orientation)%4 == 2})
        self.costs = [[] for _ in data.adj]
        if arm == 'graph':
            self.costs = [[(1., a, b, j) for a, b, j in links] for links in data.adj]
            return
        links = [(i, a, b, j) for i, candidates in enumerate(data.adj) for a, b, j in candidates]
        for start in range(0, len(links), 8192):
            block = links[start:start+8192]
            src, act, dst, other = torch.tensor(block).T
            match = (self.embed[src]*self.embed[other]).sum(1)
            if self.pred is not None:
                trans = (self.pred[act, src]*self.embed[dst]).sum(1)
                match = .5*(trans+match)
            for (i, a, b, block_j), score in zip(block, match.tolist()):
                self.costs[i].append((1.+2.*max(0., 1.-score), a, b, block_j))

    def route(self, query, tags):
        """Only the indices of occurrences carrying the requested token are available."""
        if not tags:
            return ()
        start = 4*(self.data.n+query)
        prefix = self.data.hist[start//4]
        prev = rotate(prefix[-2], MOVES.index(prefix[-1].action))[:2]
        queue = [(0., (), start, prev)]
        seen = set()
        while queue:
            cost, path, node, prev = heapq.heappop(queue)
            if node in seen:
                continue
            seen.add(node)
            if node//4 in tags:
                return tuple(MOVES[a] for a in path)
            for delta, a, b, j in self.costs[node]:
                if a == 2 or b in seen or (not path and a not in (1, 3)):
                    continue
                if self.arm != 'graph':
                    if self.behind[j] and prev not in self.behind[j]:
                        continue
                    if not self.behind[j]:
                        delta += 2.
                next_prev = rotate(self.data.states[node], a)[:2]
                heapq.heappush(queue, (cost+delta, path+(a,), b, next_prev))
        return ()

    def retrieve(self, query):
        src = 4*(self.data.n+query)
        candidates = [4*j+k for j, k in self.data.matches[src]]
        if not candidates:
            return []
        sim = (self.embed[candidates] @ self.embed[src]).tolist()
        if self.arm == 'graph':
            sim = [1.]*len(sim)
        return [x for _, x in sorted(zip(sim, candidates), key=lambda t: -t[0])]
