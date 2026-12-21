"""Compare continuous rollout with nearest-state projection of identical frozen Slot weights."""
import argparse
from pathlib import Path
from statistics import mean

import torch

from .preflight import generate, MARKS, ACTIONS
from ..audit import save, paired, read
from ...memory import snapshots, Edge
from ....stitched_v2.evidence import encode


def fit(seed, evidence, objective):
    index = {c:i for i,c in enumerate(MARKS)}
    rows = torch.stack([torch.cat([encode((c,)),torch.zeros(1024)]) for c in MARKS])
    batches = [[] for _ in range(3)]
    for k,(s,a,t) in enumerate(evidence):
        d,j = divmod(k,24)
        batches[d].append(Edge(d,j,index[s],index[t],a))
    for arm,model,_ in snapshots(rows,batches,ACTIONS,seed,[0,64],'resample','cpu',objective):
        yield arm, model, rows


@torch.inference_mode()
def compare(model,rows,cases,clean):
    catalog = model.bind(rows)
    scores = torch.stack([model.scores(rows,[(a,)]*len(rows),catalog) for a in ACTIONS],1)
    one_step = mean(int(scores[MARKS.index(s),ACTIONS.index(a)].argmax())==MARKS.index(t)
                    for s,a,t in clean)
    truth = {(s,a):t for s,a,t in clean}
    for h in (4,8,16):
        batch = [(q,answer) for p in cases if len(p[0][0].moves)==h for q,answer in p]
        start = torch.tensor([MARKS.index(q.anchor) for q,_ in batch])
        goal = torch.tensor([MARKS.index(q.goal) for q,_ in batch])
        # Evaluate both actions for every query. The scoring labels never enter search.
        continuous = torch.stack([model.scores(rows[start],[q.moves+(a,) for q,_ in batch],catalog)
                                  for a in ACTIONS[:2]],1)
        state = start
        for t in range(h):
            action = torch.tensor([ACTIONS.index(q.moves[t]) for q,_ in batch])
            state = scores[state,action].argmax(1)
        free_state = model.scores(rows[start],[q.moves for q,_ in batch],catalog).argmax(1)
        # Clean intermediate labels are scoring-only, derived AFTER blind rollout.
        def target(q):
            s = q.anchor
            for a in q.moves:
                s = truth[s,a]
            return MARKS.index(s)
        expected = torch.tensor([target(q) for q,_ in batch])
        for name,vals,pred in [('continuous',continuous,free_state),('projected',scores[state,:2],state),
                               ('free_match',continuous,free_state),('snap_match',scores[state,:2],state)]:
            if name.endswith('_match'):
                margins = (vals.argmax(-1)==goal[:,None]).long()
            else:
                margins = vals[torch.arange(len(batch)),:,goal]
            actions = margins.argmax(1).tolist()
            correct = [ACTIONS[a]==y for a,(_,y) in zip(actions,batch)]
            yield dict(horizon=h,mode=name,one_step=one_step,state_accuracy=float((pred==expected).float().mean()),correct=mean(correct),
                       both=mean(x and y for x,y in zip(correct[::2],correct[1::2])),
                       ties=float((margins[:,0]==margins[:,1]).float().mean()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    baselines=read(args.out/'tunnel.csv')
    values=[]
    for seed in range(71001,71025):
        clean=generate(seed,repeats=1)[0]
        for error in (0.,.1,.2):
            evidence,cases=generate(seed,error=error)
            for objective in ('base','matrix'):
                for arm,model,rows in fit(seed,evidence,objective):
                    values.extend(dict(seed=seed,error=error,objective=objective,arm=arm,**r)
                                  for r in compare(model,rows,cases,clean))
    save(args.out/'phase.csv',values)
    summary=[]
    for error in (0.,.1,.2):
        for h in (4,8,16):
            control={int(r['seed']):float(r['correct']) for r in baselines if
                     r['arm']=='majority' and int(r['horizon'])==h and float(r['error'])==error}
            for objective in ('base','matrix'):
                for mode in ('continuous','projected','free_match','snap_match'):
                    for arm in ('random','slot_0','slot_64'):
                        part=[r for r in values if (r['error'],r['horizon'],r['objective'],r['mode'],r['arm'])
                              ==(error,h,objective,mode,arm)]
                        summary.append(dict(error=error,horizon=h,objective=objective,mode=mode,arm=arm,
                                            one_step=mean(r['one_step'] for r in part),
                                            both=mean(r['both'] for r in part),state_acc=mean(r['state_accuracy'] for r in part),ties=mean(r['ties'] for r in part),control='majority',
                                            **paired({r['seed']:r['correct'] for r in part},control)))
    save(args.out/'phase_summary.csv',summary)


if __name__=='__main__':
    main()
