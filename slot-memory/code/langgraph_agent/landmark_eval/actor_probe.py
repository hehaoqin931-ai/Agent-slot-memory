"""Paired Actor scoring. Both encodings receive identical evidence."""
import json
import math

from .report import csv_table, save, load
from .world import at, observe, pose_path, queries, support


def actor_prompt(query, memory, reverse):
    labels = 'A = RIGHT, B = LEFT' if reverse else 'A = LEFT, B = RIGHT'
    return (
        "Choose the branch leading to SUN at this T junction. "
        "Openings are listed front, right, back, left. A move turns then advances one room. "
        "SUN and MOON are tags from past visits. Use the supplied memory. "
        "If a navigation recommendation is present, use it to choose the branch. "
        "Map the chosen direction to its code. "+labels+". Return only A or B."
        "\nMemory: "+memory+"\nRecent views (marker, openings, incoming move): "+json.dumps(query)
    )


def margin(response, choices=('A', 'B')):
    details = (response.get('logprobs') or {}).get('content') or []
    if not details:
        raise ValueError('need first-token top_logprobs for both labels')
    scores = {t['token']: t['logprob'] for t in details[0]['top_logprobs']}
    if not all(t in scores and math.isfinite(scores[t]) and scores[t] > -1e4 for t in choices):
        raise ValueError('backend did not return both requested token logprobs')
    return scores[choices[0]]-scores[choices[1]]


def decode(m1, m2):
    score = (m1-m2)/2
    return 'LEFT' if score > 0 else 'RIGHT' if score < 0 else ''


def actor(args, model, g, markers, env):
    from .vision import ACTOR
    pairs = queries(g, support(g), args.count)
    rows = []
    for mode in args.actor_modes:
        cases = []
        for i, q in enumerate(pairs):
            trace = observe(g, markers, q.prefix)
            frames = [] if mode == 'text' else [at(env, c, h) for c, h in pose_path(q.prefix)]
            for advice in ('LEFT', 'RIGHT'):
                memory = 'Suggested first branch: '+advice
                plain = ACTOR+'\nMemory: '+memory+'\nRecent views (marker, openings, incoming move): '+json.dumps(trace)
                cases.append((i, advice, frames, [plain]+[actor_prompt(trace, memory, r) for r in (False, True)]))
        for start in range(0, len(cases), args.batch):
            part = cases[start:start+args.batch]
            path = args.out/f'{mode}_{start}.json'
            if path.exists():
                rows.extend(load(path))
                continue
            vals = [model.margins([x[3][j] for x in part], [x[2] for x in part],
                                  ('A','B') if j else ('LEFT','RIGHT')) for j in range(3)]
            block = [dict(mode=mode, pair=i, advice=a, plain_margin=p, ab=u, ba=v,
                          direct='LEFT' if p>0 else 'RIGHT' if p<0 else '', balanced=decode(u, v))
                     for (i,a,_,_), p,u,v in zip(part,*vals,strict=True)]
            rows.extend(block)
            save(path, block)
            print(mode, start, flush=True)
        csv_table(args.out/'actor.csv', rows)
