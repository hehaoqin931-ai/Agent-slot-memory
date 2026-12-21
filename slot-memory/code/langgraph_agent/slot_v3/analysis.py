"""Paired analysis, with initializations averaged within world before inference."""
from collections import defaultdict
from statistics import mean
import numpy as np

from ..stitched_v2.report import csv_table


def summarize(root, records, stage, actor=False):
    grouped = defaultdict(dict)
    metadata = {}
    expected = {}
    for rec in records:
        cond, seed = rec['condition'], rec['seed']
        signature = sorted((r['h'],r['arm']) for r in rec['rows'])
        if expected.setdefault(cond,signature)!=signature:
            raise ValueError('different arm sets between paired worlds')
        for r in rec['rows']:
            key = (cond,r['h'],r['arm'])
            group = grouped[key]
            if seed in group:
                raise ValueError('duplicate world in summary')
            group[seed] = r
            metadata[cond] = rec['condition']
    summary = []
    for (cond,h,arm),by_world in sorted(grouped.items()):
        metrics = {k:mean(float(row[k]) for row in by_world.values())
                   for k in next(iter(by_world.values())) if k not in ('arm','h','pred','init','n')}
        if 'follow_count' in metrics:
            metrics['advice_follow_rate'] = (metrics['follow_count']/metrics['advice_count']
                                             if metrics['advice_count'] else None)
        summary.append(dict(condition=cond,h=h,arm=arm,worlds=len(by_world),**metrics))
    csv_table(root/'summary.csv',summary)
    contrasts = []

    def contrast(cond,h,a,b,metric,primary=False):
        x,y = grouped[cond,h,a],grouped[cond,h,b]
        if not x or x.keys()!=y.keys():
            raise ValueError(f'unpaired {cond} {a} {b}')
        d = np.array([x[s][metric]-y[s][metric] for s in sorted(x)])
        rng = np.random.default_rng(20261213)
        lo,hi = np.quantile(rng.choice(d,(10000,len(d))).mean(1),[.025,.975])
        null = (rng.choice([-1,1],(10000,len(d)))*d).mean(1)
        p = (1+int((abs(null)>=abs(d.mean())-1e-12).sum()))/10001
        standard_error_target = (2.8*d.std(ddof=1)/.05)**2 if len(d)>1 else 0
        contrasts.append(dict(condition=cond,estimated_n_5pp=int(np.ceil(standard_error_target)),h=h,a=a,b=b,metric=metric,primary=primary,
                              worlds=len(d),delta=d.mean(),lo=lo,hi=hi,win=int((d>1e-10).sum()),
                              loss=int((d< -1e-10).sum()),p=p,holm=None))
    for cond in sorted(metadata):
        if actor:
            for h in sorted({h for c,h,_ in grouped if c==cond}):
                for a,b in [('oracle','wrong'),('slot','table'),('slot','raw'),('slot','none'),('slot128','slot'),('fusion128','table')]:
                    contrast(cond,h,a,b,'correct')
            continue
        if stage=='v1':
            for b in ['matrix.64/continuous','matrix.0/project','matrix.random/project',
                      'matrix.64/swap_anchor','matrix.64/reverse_order','matrix.fixed64/project',
                      'matrix.recent64/project','base.64/project','assignment/table']:
                contrast(cond,16,'matrix.64/project',b,'both',
                         cond=='iid-r3-e0' and b in ('matrix.64/continuous','matrix.0/project'))
        elif stage=='v2':
            for b in ('assignment/table','majority/table','counts/table','matrix.64/project'):
                contrast(cond,16,'matrix.64/fusion',b,'both',
                         cond=='iid-r3-e10' and b=='assignment/table')
        else:
            for b in ['vector.64/fusion','table','reverse_table','graph_bfs','context','factor','matrix.64/wrong_action',
                      'matrix.0/fusion','matrix.random/fusion','matrix.64/project','base.64/fusion']:
                contrast(cond,3,'matrix.64/fusion',b,'both',
                         cond=='factor-r1-e0' and b in ('graph_bfs','matrix.0/fusion'))
                contrast(cond,3,'matrix.64/fusion',b,'held')
            if (cond,3,'matrix.128/fusion') in grouped:
                for b in ('vector.128/fusion','matrix.64/fusion','factor','graph_bfs'):
                    for metric in ('both','held','arrival'):
                        contrast(cond,3,'matrix.128/fusion',b,metric)
    active = sorted([r for r in contrasts if r['primary']],key=lambda r:r['p'])
    adj = 0.
    for j,r in enumerate(active):
        adj = max(adj,min(1.,(len(active)-j)*r['p']))
        r['holm'] = adj
    csv_table(root/'contrasts.csv',contrasts)
    return len(summary),len(contrasts)
