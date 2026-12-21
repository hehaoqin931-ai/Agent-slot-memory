"""Re-score the same saved 9B requests at zero and frozen calibration thresholds."""
from pathlib import Path
from statistics import mean
import argparse
from ...report import load
from ..audit import save


def run(root, out):
    rows = []
    for split,seeds in [('cal1',[41001,41008]),('cal2',[41010,41019])]:
        records = [load(f) for f in sorted((root/split).glob('**/16.json'))]
        if sorted(d['seed'] for d in records)!=seeds:
            raise ValueError('expected two complete calibration layouts per split')
        for d in records:
            for a in d['actors']:
                rows.append(dict(split=split, seed=d['seed'], **{k:a[k] for k in
                            ['pair','version','key','arm','answer','raw_score','bias','action']}))
    train = {r['key']:r for r in rows if r['split']=='cal1' and r['arm']=='oracle'}
    bias = mean(mean(r['raw_score'] for r in train.values() if r['answer']==s) for s in ('LEFT','RIGHT'))
    print('bias',bias,'train keys',len(train))
    for r in rows:
        if r['split']=='cal2' and (abs(r['bias']-bias)>1e-7 or r['key'] in train):
            raise ValueError('unexpected calibration or shared key')
        for k,t in [('zero',0.),('calibrated',bias)]:
            m = r['raw_score']-t
            r[k] = 'LEFT' if m>0 else 'RIGHT' if m<0 else ''
    for arm in ('oracle','wrong','none'):
        data = [r for r in rows if r['split']=='cal2' and r['arm']==arm]
        keys = list({r['key']:r for r in data}.values())
        print(arm, len(data),len(keys),min(r['raw_score'] for r in keys),max(r['raw_score'] for r in keys))
        for group in ([data] if arm=='none' else [data,keys]):
            print(len(group),[sum(r[k]==r['answer'] for r in group) for k in ['zero','calibrated']])
    save(out,rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    run(args.root,args.out)
