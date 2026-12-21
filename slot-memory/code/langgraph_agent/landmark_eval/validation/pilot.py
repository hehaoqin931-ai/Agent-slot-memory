"""Offline diagnostic. Keep geometry, model interventions and private scoring separate."""
import argparse
from copy import copy
from pathlib import Path
import random
from statistics import mean

import torch

from ..__main__ import SEEDS
from ..memory import Evidence, Search
from ..report import digest, load, save
from ..score import annotations, rollout
from ..world import layout, support, queries, observe, marks
from .audit import save as table, paired
from .registration import RegisteredMap


def cases(start, count):
    found = []
    for seed in range(start, start+100*count):
        try:
            g = layout(seed)
            ps = queries(g, support(g), 20)
        except ValueError:
            continue
        if len({q.prefix[-1] for q in ps}) >= 5:
            found.append(seed)
            if len(found) == count:
                return found
    raise ValueError('not enough layouts')


def public(g, level, demos, ps, noise):
    markers = marks(g, level)
    cues = sorted({x['id'] for x in markers.values()})
    rng = random.Random(1000+g.cfg.layout_seed)
    def stream(path):
        out = []
        for v in observe(g,markers,path):
            if rng.random() < noise:
                v = v._replace(cue=rng.choice([c for c in cues if c != v.cue]))
            out.append(v)
        return tuple(out)
    traces = [stream(d) for d in demos]
    # identical observations for duplicate prefixes
    lookup = {p:stream(p) for p in dict.fromkeys(q.prefix for q in ps)}
    return traces, [lookup[q.prefix] for q in ps]


def planners(traces, prefixes, seed, geometry_only):
    yield 'registered', RegisteredMap(traces, prefixes)
    if geometry_only:
        return
    data = Evidence(traces, prefixes)
    for name, model, _ in data.arms(seed, [0,64], 'resample', 'cpu'):
        if name == 'graph':
            continue
        search = Search(data,name,model)
        yield name, search
        if name == 'slot_64':
            # Same trained weights and graph. Exchange action vectors only for cost scoring.
            wrong = copy(model)
            wrong.action_vectors = dict(model.action_vectors)
            wrong.action_vectors['LEFT'],wrong.action_vectors['RIGHT'] = (
                model.action_vectors['RIGHT'],model.action_vectors['LEFT'])
            yield 'swap_lr', Search(data,name,wrong)
            # Recompute the same cost with only learned matching, no transition term.
            similarity = copy(search)
            similarity.costs = []
            with torch.inference_mode():
                for i, links in enumerate(search.costs):
                    similarity.costs.append([
                        (1.+2.*max(0.,1.-float((search.embed[i]*search.embed[j]).sum())),a,b,j)
                        for _,a,b,j in links])
            yield 'bind_only', similarity


def evaluate(seed, level, noise, geometry_only):
    g = layout(seed)
    demos = support(g)
    ps = queries(g,demos,20)
    traces, prefixes = public(g,level,demos,ps,noise)
    _, labels = annotations(demos)
    rows = []
    for name,planner in planners(traces,prefixes,seed,geometry_only):
        for i,q in enumerate(ps):
            for version in (0,1):
                side = q.label_order ^ version
                ref = (q.left,q.right)[side]
                goal = ref[-1]
                path = planner.route(i,set(labels[goal]))
                success, steps, reason = rollout(g,q,path,goal)
                rows.append(dict(seed=seed, level=level, noise=noise, arm=name, pair=i,
                                 version=version, path=path, reason=reason,
                                 correct=int(path[:1]==(('LEFT','RIGHT')[side],)),
                                 success=int(success), spl=success*(len(ref)-1)/max(steps,len(ref)-1)))
    return dict(seed=seed, layout=g.layout_sha256, evidence=digest([traces,prefixes]),
                junctions=len({q.prefix[-1] for q in ps}), prefixes=len(set(prefixes)), rows=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--new',type=int,default=0)
    p.add_argument('--geometry-only',action='store_true')
    p.add_argument('--noise',type=float,default=0.)
    args = p.parse_args()
    if not 0<=args.noise<=1 or args.new<0:
        p.error('invalid parameters')
    torch.set_num_threads(1)
    out = args.out
    config = out/'config.json'
    source = Path(__file__).resolve().parents[1]
    code = digest([f.read_text() for d in (source,source/'validation') for f in sorted(d.glob('*.py'))])
    params = dict(code=code,noise=args.noise,new=args.new,geometry_only=args.geometry_only)
    if config.exists():
        settings = load(config)
        if settings['params'] != params:
            p.error('use new directory for different config')
        seeds = settings['seeds']
    else:
        seeds = cases(62001,args.new) if args.new else SEEDS
        save(config,dict(params=params,seeds=seeds))
    summary, stats = [], []
    for level in ('L1','L2'):
        scores = {}
        for seed in seeds:
            path = out/'records'/f'{seed}_{level}.json'
            if not path.exists():
                save(path,evaluate(seed,level,args.noise,args.geometry_only))
            rec = load(path)
            for name in sorted({r['arm'] for r in rec['rows']}):
                rows = [r for r in rec['rows'] if r['arm']==name]
                if len(rows)!=40:
                    raise ValueError('incomplete')
                m = {k:mean(r[k] for r in rows) for k in ('correct','success','spl')}
                m.update({k:mean(r['reason']==k for r in rows) for k in ('blocked','wrong_destination','no_plan')})
                summary.append(dict(seed=seed,level=level,arm=name,evidence=rec['evidence'],
                                    junctions=rec['junctions'],prefixes=rec['prefixes'],**m))
                scores.setdefault(name,{})[seed] = m['success']
        print(level,{k:round(mean(v.values()),4) for k,v in scores.items()},flush=True)
        for k,v in scores.items():
            if k!='slot_64' and 'slot_64' in scores:
                stats.append(dict(level=level,a='slot_64',b=k,**paired(scores['slot_64'],v)))
    table(out/'layout.csv',summary)
    if stats:
        table(out/'contrasts.csv',stats)


if __name__=='__main__':
    main()
