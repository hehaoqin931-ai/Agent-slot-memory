"""Sharded experiments. One durable, checksummed record per condition and world."""
from dataclasses import asdict
from pathlib import Path
from statistics import mean
import json
import time
import torch

from ..landmark_eval.report import save,load
from ..stitched_v2.public import digest
from ..stitched_v2.report import csv_table
from .worlds import conditions, build
from .learner import train
from .reader import discrete,graph_tables
from .scoring import history_metrics,graph_metrics,snapshot
from .analysis import summarize


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    files = [*sorted((root/'slot_v3').glob('*.py')),
             *(root/s for s in ('landmark_eval/memory.py','landmark_eval/symbolic.py',
                'landmark_eval/validation/tunnel/preflight.py','slot_binding.py',
                'stitched_v2/evidence.py','stitched_v2/learning.py',
                '../experiments/slot_memory_map/slot_memory.py',
                '../experiments/slot_memory_map/transition_map.py'))]
    return digest([f.read_text() for f in files])


def label(cond):
    r,p,n = cond
    return f'{n}-r{r}-e{round(p*100)}'


def manifest(stage, split, worlds, inits, budgets, batch, device):
    start = {'smoke':81001,'dev':82001,'confirm':72001}[split]
    start += 1000*(['v1','v2','v3'].index(stage) if split=='confirm' else 4*['v1','v2','v3'].index(stage))
    return dict(stage=stage,split=split,seeds=list(range(start,start+worlds)),inits=inits,
                budgets=budgets,conditions=[label(c) for c in conditions(stage)],code=fingerprint(),
                batch=batch,device=device,torch=str(torch.__version__))


def new_record(cfg,seed,condition):
    stage = cfg['stage']
    p,t = build(stage,seed,condition)
    rows = []
    if stage=='v3':
        for arm,mat in graph_tables(p).items():
            rows.extend(graph_metrics(p,t,mat,arm))
            if arm=="reverse_table":
                rows.extend(graph_metrics(p,t,mat,"graph_bfs"))
    else:
        for arm,mat in discrete(p).items():
            rows.extend(history_metrics(p,t,mat,arm))
    return p,t,dict(manifest=digest(cfg),condition=label(condition),seed=seed,
                    evidence=p.fingerprint(),event_count=len(p.events()),public=asdict(p),
                    rows=rows,learned=[],training=[])


def fold(record, inits, truth):
    grouped = {}
    for r in record['learned']:
        group = grouped.setdefault((r['arm'],r['h']),{})
        if r['init'] in group:
            raise ValueError('duplicate init')
        group[r['init']] = r
    refs = {(r['arm'],r['h']):r['pred'] for r in record['rows']}
    for (arm,h),group in grouped.items():
        if set(group)!=set(inits):
            raise ValueError('missing initialization')
        metrics = {k:mean(r[k] for r in group.values()) for k in group[inits[0]]
                   if k not in ('init','arm','h','pred','n')}
        if arm.endswith('/fusion'):
            ref = refs['assignment/table' if h!=3 else 'table',h]
            prog = [r['pred'] for r in group.values()]
            gold = [y for y,path in zip(truth.answers,truth.paths,strict=True) if len(path)==h]
            metrics['corrected_vs_no_slot'] = mean(a==y and b!=y for seq in prog for a,b,y in zip(seq,ref,gold,strict=True))
            metrics['harmed_vs_no_slot'] = mean(a!=y and b==y for seq in prog for a,b,y in zip(seq,ref,gold,strict=True))
            metrics['changed_vs_no_slot'] = mean(a!=b for seq in prog for a,b in zip(seq,ref,strict=True))
        record['rows'].append(dict(arm=arm,h=h,**metrics))


def run_batch(cfg,seeds,cond,device):
    stage = cfg['stage']
    cells = [new_record(cfg,s,cond) for s in seeds]
    indices = [(i,init) for i in range(len(cells)) for init in cfg['inits']]
    jobs = [('matrix','resample',cfg['budgets'])]
    if stage=='v3':
        jobs.append(('vector','resample',cfg['budgets']))
    if stage!='v2':
        jobs.append(('base','resample',cfg['budgets']))
    if stage=='v1':
        jobs += [('matrix',s,[64]) for s in ('fixed','recent')]
    for objective,policy,budgets in jobs:
        it = train([cells[j][0] for j,_ in indices],[init for _,init in indices],
                   objective,device,budgets,policy,stage=='v1')
        for k,u,mat,free,audit in it:
            if policy!='resample' and u=='random':
                continue
            j,init = indices[k]
            p,t,record = cells[j]
            arm = objective+'.'+('' if policy=='resample' else policy)+u
            record['training'].append(dict(arm=arm,init=init,**audit))
            metrics = snapshot(p,t,stage,arm,mat,free,arm=='matrix.64')
            record['learned'].extend(dict(init=init,**r) for r in metrics)
    for p,t,r in cells:
        if p.fingerprint()!=r['evidence'] or len(p.events())!=r['event_count']:
            raise ValueError('evidence changed during Replay')
        fold(r,cfg['inits'],t)
        yield r


def checked(path,cfg,seed,cond):
    rec = load(path)
    if (rec['seed'],rec['condition'],rec['manifest']) != (seed,label(cond),digest(cfg)):
        raise ValueError(f'incompatible record {path}')
    return rec


def run(args):
    cfg = manifest(args.stage,args.split,args.worlds,args.inits,args.budgets,args.batch,args.device)
    root = args.out
    dst = root/'manifest.json'
    if dst.exists():
        if cfg!=load(dst):
            raise ValueError('incompatible output, use a new directory')
    elif args.rank==0:
        save(dst,cfg)
    device = torch.device(args.device)
    if args.device=='cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
    started = time.monotonic()
    for cond in conditions(args.stage):
        folder = root/'records'/label(cond)
        # Assign whole vectorized batches, so resuming preserves batch shape.
        for j in range(0,len(cfg['seeds']),args.batch):
            if (j//args.batch)%args.shards!=args.rank:
                continue
            seeds = cfg['seeds'][j:j+args.batch]
            missing = []
            for seed in seeds:
                path = folder/f'{seed}.json'
                if path.exists():
                    checked(path,cfg,seed,cond)
                else:
                    missing.append(seed)
            if not missing:
                continue
            for rec in run_batch(cfg,seeds,cond,device):
                if rec['seed'] in missing:
                    path = folder/f"{rec['seed']}.json"
                    save(path,rec)
                    checked(path,cfg,rec['seed'],cond)
            print(json.dumps(dict(rank=args.rank,condition=label(cond),seeds=missing,
                  seconds=round(time.monotonic()-started,2),
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20) if device.type=='cuda' else 0)),flush=True)
    if args.shards==1:
        merge(root)


def merge(root):
    cfg = load(root/'manifest.json')
    if cfg['code']!=fingerprint():
        raise ValueError('source code mismatch')
    def records():
        for c in conditions(cfg['stage']):
            for s in cfg['seeds']:
                path = root/'records'/label(c)/f'{s}.json'
                if not path.exists():
                    raise ValueError(f'incomplete run: {path}')
                r = checked(path,cfg,s,c)
                yield {k:r[k] for k in ('seed','condition','rows')}
    data = list(records())
    total,contrasts = summarize(root,data,cfg['stage'])
    csv_table(root/'by_world.csv', (dict(seed=r['seed'],condition=r['condition'],
                  **{k:v for k,v in row.items() if k!='pred'}) for r in data for row in r['rows']))
    result = dict(complete=True,manifest=digest(cfg),cells=len(data),summary=total,contrasts=contrasts)
    save(root/'complete.json',result)
    print('SLOT_V3_RESULT',json.dumps(result),flush=True)
