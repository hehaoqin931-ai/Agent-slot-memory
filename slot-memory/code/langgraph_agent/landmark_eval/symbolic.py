"""Held-out factor combinations with world-specific permutations and inverse actions."""
import random
import torch

from ..stitched_v2.evidence import encode
from ..stitched_v2.learning import Edge
from .memory import snapshots

COLORS = 'blue green pink white yellow orange purple red'.split()
ANIMALS = 'cat dog fox deer rabbit horse wolf bird'.split()
ACTIONS = ('A', 'B', 'C', 'D')


def dataset(seed):
    rng = random.Random(seed)
    def cycle():
        order = rng.sample(range(8), 8)
        return {a: order[(i+1)%8] for i, a in enumerate(order)}
    x, y = cycle(), cycle()
    for _ in range(100):
        train, test = partition(rng, x, y)
        if len({s for s, _, _ in train}) == 64:
            return train, test
    raise ValueError("cannot get full state coverage")


def partition(rng, x, y):
    train, test = [], []
    for a, b in (('A', 'C'), ('B', 'D')):
        for i in range(8):
            withheld = set(rng.sample(range(8), 2))
            for j in range(8):
                s, t = ((i, j), (x[i], j)) if a == 'A' else ((j, i), (j, y[i]))
                part = test if j in withheld else train
                part.extend([(s, a, t), (t, b, s)])
    rng.shuffle(train)
    return train, test


def run(seed, budgets, sampler, device, objective="base"):
    train, held = dataset(seed)
    catalog = [(i, j) for i in range(8) for j in range(8)]
    index = {c: i for i, c in enumerate(catalog)}
    rows = torch.stack([torch.cat([encode((COLORS[x],)), encode((ANIMALS[y],)),
                                   torch.zeros(512)]) for x, y in catalog])
    lookup = {(s, a): t for s, a, t in train}
    rules = {}
    batches = [[] for _ in range(12)]
    for k, (s, a, t) in enumerate(train):
        dim = int(a in ('B', 'D'))
        rules[a, s[dim]] = t[dim]
        d, j = divmod(k, 16)
        batches[d].append(Edge(d, j, index[s], index[t], a))
    for arm, model, events in snapshots(rows, batches, ACTIONS, seed, budgets, sampler, device, objective):
        phase = model.bind(rows)
        for split, cases in [('seen', train), ('held', held)]:
            sources = torch.tensor([index[s] for s, _, _ in cases])
            targets = torch.tensor([index[t] for _, _, t in cases])
            scores = model.scores(rows[sources],
                                  [(a,) for _, a, _ in cases], phase)/model.model.slots
            rank = scores.topk(3).indices
            without_self = scores.clone()
            without_self[torch.arange(len(cases)), sources] = -torch.inf
            inverse = dict(zip(ACTIONS, ('C', 'D', 'A', 'B')))
            swapped = model.scores(rows[sources], [(inverse[a],) for _, a, _ in cases], phase).clone()
            swapped[torch.arange(len(cases)), sources] = -torch.inf
            factor = 0
            for s, a, t in cases:
                dim = int(a in ('B', 'D'))
                guess = list(s)
                guess[dim] = rules[a, s[dim]]
                factor += tuple(guess) == t
            yield dict(seed=seed, arm=arm, split=split, n=len(cases), updates=len(events),
                       exact_lookup=sum(lookup.get((s, a)) == t for s, a, t in cases)/len(cases),
                       factorized=factor/len(cases),
                       predicts_self=float((rank[:, 0] == sources).float().mean()),
                       mask_self_top1=float((without_self.argmax(1) == targets).float().mean()),
                       mask_self_inverse_top1=float((swapped.argmax(1) == targets).float().mean()),
                       top1=float((rank[:, 0] == targets).float().mean()),
                       top3=float((rank == targets[:, None]).any(1).float().mean()),
                       nll=float(torch.nn.functional.cross_entropy(scores/.08, targets)))
