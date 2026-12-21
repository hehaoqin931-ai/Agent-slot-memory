"""Exploratory rules: use openings and motion for hard constraints, markers for tie breaking."""
from collections import Counter, defaultdict
from itertools import accumulate

from ..registration import RegisteredMap, best, fits, integrate


def ranks(base, patch, cues):
    # Preserve all cue evidence, even repeated or contradictory observations.
    def histogram(part):
        counts = defaultdict(Counter)
        for idx,(p,h) in part.visits.items():
            counts[p][cues[idx]] += 1
        return counts
    reference = histogram(base)
    for overlap, candidate in fits(base,patch):
        votes = sum((reference[p] & counts).total() for p,counts in histogram(candidate).items())
        yield (overlap,votes), candidate


class RobustMap(RegisteredMap):
    def __init__(self, traces, prefixes, *, use_markers=True):
        def structural(t, start):
            return integrate([v._replace(cue='') for v in t],start)
        cues = {i:v.cue for i,v in enumerate(v for t in traces for v in t)} if use_markers else {}
        def options(base, patch, public):
            return ranks(base,patch,public) if use_markers else fits(base,patch)
        parts = [structural(t,idx) for t,idx in zip(traces,accumulate(map(len,traces),initial=0))]
        self.groups = []
        while parts:
            base = parts.pop(0)
            while parts:
                candidates = [(fit[0],i,fit[1]) for i,part in enumerate(parts)
                              if (fit:=best(options(base,part,cues))) is not None]
                if not candidates:
                    break
                _, i, moved = max(candidates,key=lambda x:x[0])
                parts.pop(i)
                base.cells.update(moved.cells)
                base.visits.update(moved.visits)
                base.edges.update(moved.edges)
            self.groups.append(base)
        self.locations = []
        for trace in prefixes:
            patch = structural(trace,-len(trace))
            public = {**cues, **{i:v.cue for i,v in enumerate(trace,-len(trace))}}
            self.locations.append(best((rank,g,t.visits[-1]) for g in self.groups
                                       for rank,t in options(g,patch,public)))
