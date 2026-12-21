"""Strong non-neural control for noiseless unit steps on a square lattice.

No world, true locations, orientations, goal assignments or queries in map building.
Only traverse edges actually demonstrated, in either direction.
"""
from collections import Counter, deque
from dataclasses import dataclass

from ..public import DIRS, MOVES


def add(p, d):
    return p[0]+d[0], p[1]+d[1]


def turn(p, k):
    x, y = p
    return ((x,y), (-y,x), (-x,-y), (y,-x))[k%4]


def scan(v, k):
    cue, bits = v
    return cue, bits[-k:]+bits[:-k]


@dataclass
class Patch:
    cells: dict
    visits: dict
    edges: set

    def transform(self, k, shift):
        def move(p):
            return add(turn(p,k),shift)
        return Patch({move(p):scan(v,k) for p,v in self.cells.items()},
                     {i:(move(p),(h+k)%4) for i,(p,h) in self.visits.items()},
                     {(move(a),move(b)) for a,b in self.edges})


def integrate(trace, offset=0):
    p, h = (0,0), 0
    patch = Patch({}, {}, set())
    for i, v in enumerate(trace):
        if i:
            h = (h+MOVES.index(v.action))%4
            q = add(p, DIRS[h])
            if patch.cells[p][1][h] != '1' or v.exits[2] != '1':
                raise ValueError('inconsistent motion')
            patch.edges.update(((p,q),(q,p)))
            p = q
        value = scan(v[:2],h)
        if p in patch.cells and value != patch.cells[p]:
            return None  # inconsistent Writer on a loop, abstain
        patch.cells[p] = value
        patch.visits[offset+i] = (p,h)
    return patch


def fits(base, other):
    """Hough votes from distinct matching rooms. Reject contradictory overlaps."""
    if other is None:
        return
    votes = Counter()
    for k in range(4):
        for p, val in other.cells.items():
            x,y = turn(p,k)
            sig = scan(val,k)
            for (a,b), ref in base.cells.items():
                if sig == ref:
                    votes[k,(a-x,b-y)] += 1
    for (k,shift), count in votes.most_common():
        if count < 2:
            break
        part = other.transform(k,shift)
        if any(p in base.cells and base.cells[p] != v for p,v in part.cells.items()):
            continue
        if any(v[1][h] != base.cells[q][1][(h+2)%4]
               for p,v in part.cells.items() for h,d in enumerate(DIRS)
               if (q:=add(p,d)) in base.cells):
            continue
        yield count, part


def best(candidates):
    rows = sorted(candidates, key=lambda x:x[0], reverse=True)
    if not rows or (len(rows)>1 and rows[0][0]==rows[1][0]):
        return None
    return rows[0]


def register(traces):
    parts, offset = [], 0
    for trace in traces:
        part = integrate(trace, offset)
        if part is not None:
            parts.append(part)
        offset += len(trace)
    groups = []
    while parts:
        base = parts.pop(0)
        while parts:
            matches = [(fit[0], i, fit[1]) for i,p in enumerate(parts)
                       if (fit:=best(fits(base,p))) is not None]
            if not matches:
                break
            _, i, aligned = max(matches, key=lambda x:x[0])
            parts.pop(i)
            base.cells.update(aligned.cells)
            base.visits.update(aligned.visits)
            base.edges.update(aligned.edges)
        groups.append(base)
    return groups


class RegisteredMap:
    def __init__(self, traces, prefixes):
        self.groups = register(traces)
        self.locations = []
        for trace in prefixes:
            local = integrate(trace)
            location = best((n,g,t.visits[len(trace)-1]) for g in self.groups
                            for n,t in fits(g,local))
            self.locations.append(location)

    def route(self, i, tags):
        location = self.locations[i]
        if not location:
            return ()
        _, group, (start, heading) = location
        targets = {group.visits[j][0] for j in tags if j in group.visits}
        queue = deque([(start, heading, ())])
        seen = {start}
        while queue:
            p,h,path = queue.popleft()
            if p in targets:
                return path
            for a in ((1,3) if not path else (0,1,3)):
                k = (h+a)%4
                nxt = add(p, DIRS[k])
                if nxt not in seen and (p,nxt) in group.edges:
                    queue.append((nxt,k,path+(MOVES[a],)))
                    seen.add(nxt)
        return ()
