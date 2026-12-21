"""Recompute paired differences from by_layout.csv, retaining the metric name."""
import argparse
import csv
from pathlib import Path
import numpy as np

CASES = dict(rgb='sensor_writer', sensor='sensor_text_direct_free',
             text='text_text_direct_choice', free='text_text_direct_free',
             full='full_text_direct_choice', crop='crop_text_direct_choice',
             hybrid='hybrid_text_direct_free', verified='verified_text_direct_free',
             pixel='pixel_text_direct_free')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired(a, b):
    if a.keys() != b.keys() or not a:
        raise ValueError('unpaired layout sets')
    ids = sorted(a)
    x, y = (np.array([float(t[i]) for i in ids]) for t in (a, b))
    d = x-y
    rng = np.random.default_rng(20261213)
    low, high = np.quantile(rng.choice(d, (10000, len(d))).mean(1), [.025, .975])
    return dict(layouts=len(ids), mean_a=x.mean(), mean_b=y.mean(), delta=d.mean(),
                lo=low, hi=high, win=(d>0).sum(), tie=(d==0).sum(), loss=(d<0).sum())


def audit(root, out):
    tables, summaries, writers = {}, [], []
    for name, folder in CASES.items():
        case = root/folder
        rows = read(case/'by_layout.csv')
        data = {}
        for r in rows:
            key = r['level'], r['stage'], r['arm'], int(r['seed'])
            if key in data or int(r['pairs']) != 20:
                raise ValueError((name, key))
            data[key] = r
        if len(data) != 12*2*15 or (tables and data.keys() != tables['rgb'].keys()):
            raise ValueError('incomplete '+name)
        tables[name] = data
        for row in read(case/'summary.csv'):
            if row['stage'] != 'actor':
                continue
            p = float(row['correct'])
            arm = row['arm']
            # Direct advice is explicitly known for oracle and wrong only.
            follow = p if arm == 'oracle' else 1-p-float(row['invalid']) if arm == 'wrong' else ''
            summaries.append(dict(case=name, level=row['level'], arm=arm, accuracy=p,
                                  follow=follow, flip=row['flip'], both=row['both'], invalid=row['invalid']))
        if (case/'writer.csv').exists():
            for level in ('L1','L2'):
                items = [r for r in read(case/'writer.csv') if r['level']==level]
                writers.append(dict(case=name, level=level, **{
                    k:sum(int(r[k]) for r in items) for k in ('poses','valid','correct','before','corrected')}))
    contrasts = []
    def compare(stage, a, arm, b, ctrl, metrics):
        for level in ('L1', 'L2'):
            for m in metrics:
                def values(case, branch):
                    return {s:r[m] for (l,k,t,s),r in tables[case].items()
                            if (l,k,t)==(level,stage,branch)}
                stats = paired(values(a,arm),values(b,ctrl))
                contrasts.append(dict(level=level, stage=stage, metric=m, a=a+'/'+arm,
                                      b=b+'/'+ctrl, **stats))
    for a,b in [('crop','full'),('crop','text'),('text','full'),('text','free'),
                *[('sensor',x) for x in ('rgb','crop','pixel','verified','hybrid')]]:
        for arm in ('slot_64','context','graph','random','slot_0'):
            compare('script',a,arm,b,arm,['success','correct','both','spl','pose1'])
    for case in CASES:
        for ref in ('context','slot_0','random','graph'):
            compare('script',case,'slot_64',case,ref,['success','correct','both','spl','pose1'])
            compare('actor',case,'slot_64',case,ref,['correct','both'])
        compare('actor',case,'oracle',case,'wrong',['correct','both'])
    for arm in ('oracle','wrong','none','context','slot_64'):
        compare('actor','rgb',arm,'sensor',arm,['correct','both'])
    save(out/'paired.csv', contrasts)
    save(out/'writer_counts.csv', writers)
    save(out/'actor.csv', summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    audit(args.root, args.out)
