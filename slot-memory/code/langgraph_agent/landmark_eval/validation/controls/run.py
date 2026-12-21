"""Pair stronger geometric controls with the exact evidence of a completed pilot."""
import argparse
from pathlib import Path
from statistics import mean
from ...report import load, digest
from ...score import annotations, rollout
from ...world import layout, queries, support
from ..audit import save, paired
from ..pilot import public
from .robust import RobustMap


def run(root):
    config = load(root/'config.json')
    noise = config['params']['noise']
    summary, effects = [], []
    for level in ('L1','L2'):
        scores = {k:{} for k in ('structure','soft','slot_64')}
        for seed in config['seeds']:
            rec = load(root/'records'/f'{seed}_{level}.json')
            g = layout(seed)
            demos = support(g)
            ps = queries(g,demos,20)
            traces,prefixes = public(g,level,demos,ps,noise)
            if rec['evidence'] != digest([traces,prefixes]) or rec['layout'] != g.layout_sha256:
                raise ValueError('unmatched pilot')
            _, tags = annotations(demos)
            scores['slot_64'][seed] = mean(r['success'] for r in rec['rows'] if r['arm']=='slot_64')
            for name in ('structure','soft'):
                m = RobustMap(traces,prefixes,use_markers=name=='soft')
                rows = []
                for i,q in enumerate(ps):
                    for a,ref in [('LEFT',q.left),('RIGHT',q.right)]:
                        path = m.route(i,set(tags[ref[-1]]))
                        success,steps,reason = rollout(g,q,path,ref[-1])
                        rows.append(dict(correct=int(path[:1]==(a,)),success=int(success),
                                         spl=success*(len(ref)-1)/max(steps,len(ref)-1),
                                         no_plan=int(not path),blocked=int(reason=='blocked')))
                result = {k:mean(r[k] for r in rows) for k in rows[0]}
                scores[name][seed] = result['success']
                summary.append(dict(seed=seed,level=level,noise=noise,arm=name,**result))
        print(root,level,{k:mean(v.values()) for k,v in scores.items()},flush=True)
        for k in ('structure','slot_64'):
            effects.append(dict(level=level,a='soft',b=k,**paired(scores['soft'],scores[k])))
    save(root/'robust.csv',summary)
    save(root/'robust_effects.csv',effects)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('roots',type=Path,nargs='+')
    for root in parser.parse_args().roots:
        run(root)
