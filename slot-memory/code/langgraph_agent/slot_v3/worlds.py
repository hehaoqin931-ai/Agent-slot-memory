"""Private generation and scoring labels, public finite-state evidence and queries."""
from dataclasses import dataclass
from collections import defaultdict
from itertools import combinations
from functools import lru_cache
import random

import torch

from ..landmark_eval.symbolic import COLORS, ANIMALS, ACTIONS, dataset
from ..landmark_eval.validation.tunnel import preflight as tunnel
from ..stitched_v2.evidence import encode
from ..stitched_v2.public import digest


@dataclass(frozen=True)
class Public:
    names: tuple
    actions: tuple
    episodes: tuple   # each event has unique ID (episode, offset)
    questions: tuple  # flat (anchor, moves, goal), no labels or pair IDs for learners

    def events(self):
        return {f'{d}/{j}':e for d,b in enumerate(self.episodes) for j,e in enumerate(b)}

    def fingerprint(self):
        return digest([self.names,self.actions,self.events(),self.questions])


@dataclass(frozen=True)
class Truth:
    answers: tuple
    transitions: tuple
    splits: tuple
    paths: tuple


@lru_cache(maxsize=2)
def vectors(names):
    def row(s):
        components = [encode((x,)) for x in s.split('/')]
        return torch.cat(components+[torch.zeros(512)]*(3-len(components)))
    x = torch.stack([row(s) for s in names])
    if len(x.unique(dim=0)) != len(names):
        raise ValueError('colliding state features')
    return x


def history(seed, repeat, error, noise):
    if noise not in ('iid','systematic'):
        raise ValueError(noise)
    events, pairs = tunnel.generate(seed, repeats=repeat, error=error)
    clean,_ = tunnel.generate(seed, repeats=1)
    states, actions = tunnel.MARKS,tunnel.ACTIONS
    def triple(e):
        s,a,t = e
        return states.index(s),actions.index(a),states.index(t)
    gold = tuple(sorted(map(triple,clean)))
    table = {(s,a):t for s,a,t in gold}
    stream = tuple(map(triple,events))
    if noise=='systematic':
        # Repeated observation of a corrupted transition gives the same wrong target.
        fixed = {(s,a):t for s,a,t in stream[:24]}
        stream = tuple((s,a,fixed[s,a]) for s,a,t in stream)
    queries, answers, paths = [], [], []
    for pair in pairs:
        for q,y in pair:
            src,seq,goal = states.index(q.anchor), tuple(map(actions.index,q.moves)), states.index(q.goal)
            queries.append((src,seq,goal))
            answers.append(actions.index(y))
            path = []
            for a in seq:
                src = table[src,a]
                path.append(src)
            paths.append(tuple(path))
            if [a for a in (0,1) if table[src,a]==goal] != [answers[-1]]:
                raise ValueError('non-unique answer')
    public = Public(states,actions,tuple(stream[j:j+24] for j in range(0,len(stream),24)),tuple(queries))
    return public, Truth(tuple(answers),gold,('seen',)*len(gold),tuple(paths))


def composition(seed, shuffled=False, pairs=12):
    """Hold out both directions of 32 edges and only one direction of 16 others.

    Query paths are three consecutive moves on a single axis. On an 8-cycle this is
    the unique shortest route. Exactly one missing hop and two distinct support
    batches per query. Scrambling permutes public identities, preserving topology.
    """
    rng = random.Random(981000+seed)
    train,held = dataset(seed)
    names = tuple(x+'/'+y for x in COLORS for y in ANIMALS)
    perm = list(range(64))
    if shuffled:
        random.Random(seed+824000).shuffle(perm)
    def pack(e):
        (x,y),a,(u,v) = e
        return perm[8*x+y],ACTIONS.index(a),perm[8*u+v]
    known = list(map(pack,train))
    hidden = list(map(pack,held))
    all_edges = sorted(known+hidden)
    trans = {(x,a):y for x,a,y in all_edges}
    for _ in range(100):
        forwards = rng.sample([t for t in known if t[1]<2],16)
        reverse = {(y,a+2,x) for x,a,y in forwards}
        public = [t for t in known if t not in reverse]
        if len({s for s,_,_ in public})!=64:
            continue
        batches = tuple(tuple(public[i:i+16]) for i in range(0,len(public),16))
        owner = {e:j for j,b in enumerate(batches) for e in b}
        pool = defaultdict(list)
        for s in perm:
            for a in range(4):
                u, route, sources = s, [], []
                for _step in range(3):
                    v = trans[u,a]
                    sources.append(owner.get((u,a,v)))
                    route.append(v)
                    u = v
                if sources.count(None)==1 and len(set(sources))==3:
                    k = sources.index(None)
                    missing = (route[k-1] if k else s,a,route[k])
                    if missing in hidden:
                        pool[s].append((a,tuple(route)))
        choices = [(s,x,y) for s,options in pool.items() for x,y in combinations(options,2)]
        # Prefer different starts. Sampling does not inspect model predictions.
        rng.shuffle(choices)
        chosen, used = [], set()
        for s,x,y in choices:
            if s in used:
                continue
            chosen.append((s,x,y))
            used.add(s)
        if len(chosen)>=pairs:
            break
    else:
        raise ValueError(f'insufficient eligible queries {seed}')
    queries,answers,paths = [],[],[]
    for s,x,y in chosen[:pairs]:
        for a,route in rng.sample([x,y],2):
            queries.append((s,(),route[-1]))
            answers.append(a)
            paths.append(route)
    split = tuple('seen' if e in owner else 'reverse' if e in reverse else 'held' for e in all_edges)
    return (Public(names,ACTIONS,batches,tuple(queries)),
            Truth(tuple(answers),tuple(all_edges),split,tuple(paths)))


def conditions(stage):
    if stage=='v1':
        return [(3,p,'iid') for p in (0.,.1,.2)]
    if stage=='v2':
        return [(r,p,n) for r in (1,3,5) for p in (0.,.1,.2)
                for n in (['iid','systematic'] if p and r>1 else ['iid'])]
    if stage=='v3':
        return [(1,0.,n) for n in ('factor','scrambled')]
    raise ValueError(stage)


def build(stage,seed,condition):
    r,p,n = condition
    return composition(seed,n=='scrambled') if stage=='v3' else history(seed,r,p,n)
