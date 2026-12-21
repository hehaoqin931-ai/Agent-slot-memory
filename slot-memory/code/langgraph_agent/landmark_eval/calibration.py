"""Estimate the midpoint of the two advice-conditional score distributions."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from .report import csv_table, load


def fit(rows):
    left = [float(r['plain_margin']) for r in rows if r['advice'] == 'LEFT']
    right = [float(r['plain_margin']) for r in rows if r['advice'] == 'RIGHT']
    if not left or len(left) != len(right):
        raise ValueError('need matched left and right probes')
    return (mean(left)+mean(right))/2


def split_eval(rows, n):
    for mode in sorted({r['mode'] for r in rows}):
        part = [r for r in rows if r['mode'] == mode]
        calibration = [r for r in part if int(r['pair']) < n]
        held = [r for r in part if int(r['pair']) >= n]
        if not held:
            raise ValueError('no held-out probes')
        bias = fit(calibration)
        for r in held:
            score = float(r['plain_margin'])-bias
            choice = 'LEFT' if score>0 else 'RIGHT' if score<0 else ''
            yield dict(r, bias=bias, adjusted=choice, follows=int(choice == r['advice']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--local-split', type=int)
    args = p.parse_args()
    if args.local_split:
        with (args.folder/'actor.csv').open() as f:
            rows = list(csv.DictReader(f))
        csv_table(args.folder/'held_actor.csv', split_eval(rows, args.local_split))
        return
    config = load(args.folder/'config.json')
    if config['readout'] != 'scores':
        p.error('run a separate --readout scores --actors oracle calibration set')
    obs = {}
    for path in args.folder.glob('*_L*/*.json'):
        for r in load(path)['actors']:
            if r['arm']=='oracle':
                obs[r['key']] = dict(plain_margin=r['raw_score'], advice=r['answer'])
    print(fit(list(obs.values())))


if __name__ == '__main__':
    main()
