"""History-controlled text task. Predictors only receive the public evidence and one query."""
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import random
from statistics import mean

from ..audit import save, paired
from ...report import digest

ACTIONS = ('dax','wug','kiv')
MARKS = ('amber','birch','cedar','dawn','ember','fern','glow','haze')


@dataclass(frozen=True)
class Query:
    anchor: str
    moves: tuple
    goal: str

    def suffix(self):
        # All post-anchor observations are the same neutral tunnel.
        return self.moves[-3:], self.goal, ACTIONS[:2]


def generate(seed, repeats=3, error=.0, count=12):
    if not 0<=error<=1 or count<1 or repeats<1:
        raise ValueError('invalid evidence settings')
    env = random.Random(seed)
    while True:
        fn = {a:dict(zip(MARKS,env.sample(MARKS,len(MARKS)))) for a in ACTIONS}
        if all(fn[ACTIONS[0]][s]!=fn[ACTIONS[1]][s] for s in MARKS):
            break
    inv = {a:{t:s for s,t in row.items()} for a,row in fn.items()}
    evidence = []
    rng = random.Random(seed+100000)
    for _ in range(repeats):
        batch = [(s,a,fn[a][s]) for s in MARKS for a in ACTIONS]
        rng.shuffle(batch)
        evidence.extend(batch)
    corrupt = random.Random(seed+200000)
    rows = []
    for s,a,t in evidence:
        draw = corrupt.random()
        other = corrupt.choice([x for x in MARKS if x!=t])
        rows.append((s,a,other if draw<error else t))
    rng = random.Random(seed+300000)
    cases = []
    for h in (4,8,16):
        seen = set()
        while len(seen)<count:
            moves = tuple(rng.choices(ACTIONS,k=h))
            goal = rng.choice(MARKS)
            if (moves,goal) in seen:
                continue
            seen.add((moves,goal))
            pair = []
            for answer in ACTIONS[:2]:
                s = inv[answer][goal]
                for a in reversed(moves):
                    s = inv[a][s]
                pair.append((Query(s,moves,goal),answer))
            rng.shuffle(pair)
            cases.append(tuple(pair))
    return tuple(rows),tuple(cases)


class Counts:
    """Full-history discrete baseline. Propagate categorical probabilities."""
    def __init__(self, rows, majority=False):
        votes = defaultdict(Counter)
        for s,a,t in rows:
            votes[s,a][t] += 1
        self.transitions = {}
        for key,c in votes.items():
            if majority:
                c = Counter({t:1 for t,n in c.items() if n==max(c.values())})
            self.transitions[key] = {t:n/sum(c.values()) for t,n in c.items()}

    def step(self, dist, a):
        result = Counter()
        for s,p in dist.items():
            for t,w in self.transitions.get((s,a),{}).items():
                result[t] += p*w
        return result

    def decide(self, q):
        dist = {q.anchor:1.}
        for a in q.moves:
            dist = self.step(dist,a)
        scores = [self.step(dist,a)[q.goal] for a in ACTIONS[:2]]
        return ACTIONS[int(scores[1]>scores[0])]


def evaluate(seed,error):
    evidence, cases = generate(seed,error=error)
    votes = Counts(evidence,True)
    dist = Counts(evidence)
    rows = []
    qhash = digest([[asdict(q) for q,_ in p] for p in cases])
    for h in (4,8,16):
        pairs = [p for p in cases if len(p[0][0].moves)==h]
        for arm in ('suffix','majority','probability','wrong_anchor'):
            results = []
            for pair in pairs:
                (x,y),(u,v) = pair
                if x.suffix()!=u.suffix() or y==v or x.anchor==u.anchor:
                    raise ValueError('invalid pair')
                if arm=='suffix':
                    actions = [ACTIONS[0]]*2
                else:
                    planner = dist if arm=='probability' else votes
                    actions = [planner.decide(q) for q in (x,u)]
                    if arm=='wrong_anchor':
                        actions.reverse()
                results.append((actions[0]==y,actions[1]==v))
            rows.append(dict(seed=seed,error=error,horizon=h,arm=arm,queries=qhash,
                             evidence=digest(evidence),pairs=len(pairs),
                             correct=mean(sum(r)/2 for r in results),both=mean(all(r) for r in results)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    args = p.parse_args()
    rows = [r for s in range(71001,71025) for e in (0.,.1,.2) for r in evaluate(s,e)]
    save(args.out/'tunnel.csv',rows)
    summary = []
    for e in (0.,.1,.2):
        for h in (4,8,16):
            def data(arm,metric):
                return {r['seed']:r[metric] for r in rows if (r['error'],r['horizon'],r['arm'])==(e,h,arm)}
            for arm in ('majority','probability','wrong_anchor'):
                summary.append(dict(error=e,horizon=h,arm=arm,control='suffix',
                                    both=mean(data(arm,'both').values()),
                                    **paired(data(arm,'correct'),data('suffix','correct'))))
    save(args.out/'tunnel_summary.csv',summary)


if __name__=='__main__':
    main()
