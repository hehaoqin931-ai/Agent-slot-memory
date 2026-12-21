"""Causal Writer cache, Binder inputs, and candidate diagnostics."""
from collections import Counter, defaultdict
from functools import lru_cache

import torch

from experiments.slot_memory_map.slot_memory import local_embedding
from ..slot_context import _schema_tokens, parse_step_schema
from .public import candidate_pairs, digest, groups, poses, route

WIDTH = 512
STATIC_FIELDS = ("place_signature", "view_exits", "salient_cues")


@lru_cache(maxsize=32768)
def encode(tokens):
    if not tokens:
        return torch.zeros(WIDTH)
    # Exact position/value tokens, without lexical bigrams across cells.
    vector = torch.zeros(WIDTH)
    for token in tokens:
        key = int(digest(token)[:16], 16)
        vector[key % WIDTH] += -1 if key >> 63 else 1
    return torch.nn.functional.normalize(vector, dim=0)


@lru_cache(maxsize=32768)
def cells(signature):
    return tuple(f"cell:{i}:{value}" for i, value in enumerate(bytes.fromhex(signature)))


def static_tokens(schema):
    if not schema:
        return ()
    cues = () if "target_visible" in schema.get("goal_signal", "") else tuple(
        f"cue:{cue}" for cue in schema["salient_cues"].split(";")
        if cue and not any(word in cue for word in ("target", "beacon", "goal")))
    return tuple(f"{key}:{schema[key]}" for key in STATIC_FIELDS[:2] if schema[key]) + cues


def vectors(trace, schemas=None, *, mode="rules_only", history=3):
    schemas = tuple(schemas) if schemas is not None else (None,) * len(trace)
    if len(schemas) != len(trace):
        raise ValueError("one causal schema per observation is required")
    structural = [cells(o.structure) if mode != "llm_only" else () for o in trace]
    static = [static_tokens(s) if mode != "rules_only" else () for s in schemas]
    rows = []
    for i in range(len(trace)):
        past = []
        for lag in range(1, min(i, history) + 1):
            j = i - lag
            past.extend(f"{lag}:{token}" for token in structural[j] + static[j])
            past.append(f"{lag}:{trace[j+1].action}:{trace[j+1].feedback}")
        rows.append(torch.cat((encode(structural[i]), encode(static[i]), encode(tuple(past)))))
    return torch.stack(rows)


def window_key(scope, trace, start, end, writer):
    if not 0 <= start <= end < len(trace):
        raise ValueError("Writer window outside public history")
    return digest([scope, start, end, writer, [[o.rgb, o.action, o.feedback, o.beacon]
                                               for o in trace[start:end + 1]]])


def commit_schemas(trace, windows, *, through=None):
    through = len(trace) - 1 if through is None else through
    facts = defaultdict(list)
    for entry in windows:
        start, end, written = (entry[k] for k in ("start", "end", "written_at"))
        if not 0 <= start <= end <= written < len(trace):
            raise ValueError("invalid Writer availability")
        if written > through or not entry["accepted"]:
            continue
        for fact in (entry.get("patch") or {}).get("facts", []):
            subject = fact.get("subject", "")
            step = subject.removeprefix("obs_")
            if not subject.startswith("obs_") or not step.isdecimal():
                continue
            step = int(step)
            evidence = set(fact.get("evidence") or ())
            valid = {f"obs:{step}"}
            if step and trace[step].feedback:
                valid.add(f"action:{step-1}")
            if (start <= step <= end and evidence and evidence <= valid
                    and isinstance(fact.get("value"), str)):
                facts[step].append(fact)
    return tuple(parse_step_schema(facts[i], visual=True) if facts[i] else None
                 for i in range(through + 1))


def score_schema(a, b):
    return (1 + float(encode(a) @ encode(b))) / 2 if a and b else .5


def consistency(demos, i, j, signatures, *, history=True):
    a, b = demos
    x, y = signatures
    comparisons = []
    if i + 1 < len(a) and j + 1 < len(b) and a[i+1].action == b[j+1].action:
        if x[i+1] and y[j+1]:
            comparisons.append(x[i+1] == y[j+1])
    if history:
        for lag in range(min(3, i, j)):
            p, q = a[i-lag], b[j-lag]
            if (p.action, p.feedback) == (q.action, q.feedback) and x[i-lag-1] and y[j-lag-1]:
                comparisons.append(x[i-lag-1] == y[j-lag-1])
    return sum(comparisons) / len(comparisons) if comparisons else .5


def candidates(demos, schemas, mode, candidate_rule="main"):
    tokens = [[static_tokens(s) for s in steps] for steps in schemas]
    if candidate_rule == "all":
        pairs = candidate_pairs(demos, None)
    elif mode == "llm_only":
        pairs = [(i, j) for i, a in enumerate(tokens[0]) if a for j in
                 sorted((j for j, b in enumerate(tokens[1]) if b),
                        key=lambda j: (-score_schema(a, tokens[1][j]), j))[:5]]
    else:
        pairs = candidate_pairs(demos, "structure")
    signatures = tokens if mode == "llm_only" else [[o.structure for o in demo] for demo in demos]
    local = poses(demos[0])
    grouped = groups(demos, pairs)
    largest = max(map(len, grouped.values()), default=1)
    details = {}
    for key, by_cell in grouped.items():
        for seams in by_cell.values():
            for i, j in seams:
                details[i, j] = dict(transform=key, cell=local[i][:2],
                                     support_distinct_cells=len(by_cell), votes=len(by_cell)/largest,
                                     static=score_schema(tokens[0][i], tokens[1][j]),
                                     consistency=consistency(demos, i, j, signatures))
    return details, grouped, signatures


def weak_supervision(demos, details, grouped, signatures):
    labels = {}
    winners = {}
    examples = defaultdict(lambda: ([], []))
    for seam, row in details.items():
        i, j = seam
        cell = row["cell"]
        if cell not in winners:
            scores = sorted(((len(bucket) - int(cell in bucket), key)
                             for key, bucket in grouped.items()), reverse=True)
            support, leading = scores[0]
            lead = support - (scores[1][0] if len(scores) > 1 else 0)
            winners[cell] = leading if support >= 2 and lead >= 2 else None
        leading = winners[cell]
        if leading is None:
            continue
        if leading == row["transform"]:
            labels[seam] = 1
            examples[i][0].append(j)
        elif consistency(demos, i, j, signatures, history=False) == 0:
            labels[seam] = 0
            examples[i][1].append(j)
    return labels, [(i, p, n) for i, (pos, neg) in sorted(examples.items()) for p in pos for n in neg]


def rank(demos, details, grouped, extra=None, weak_history=False):
    ranked = []
    for key, cells_ in grouped.items():
        seams = [seam for cell in cells_.values() for seam in cell]
        representative = min(seams, key=lambda seam: (len(route(demos, seam)), seam))
        average = lambda f: sum(sum(f(seam) for seam in cell)/len(cell)
                                for cell in cells_.values()) / len(cells_)
        static = average(lambda s: details[s]["static"])
        c = average(lambda s: details[s]["consistency"])
        base = .60 * details[representative]["votes"] + .20 * static + .20 * c
        p = average(extra) if extra is not None else c
        score = .75 * base + .25 * p if extra is not None or weak_history else base
        ranked.append((representative, key, score, p))
    return sorted(ranked, key=lambda r: (-r[2], len(route(demos, r[0])), r[0]))


def collision(rows, demos, truth):
    mapping, transitions = defaultdict(Counter), defaultdict(Counter)
    split = rows.split([len(d) for d in demos])
    for bank, demo, poses_ in zip(split, demos, truth):
        hashes = [digest(row.numpy().tobytes().hex()) for row in bank]
        for i, key in enumerate(hashes):
            mapping[key][poses_[i]] += 1
            if i+1 < len(hashes):
                transitions[key, demo[i+1].action][demo[i+1].structure] += 1
    def tally(groups_):
        n = sum(sum(c.values()) for c in groups_.values())
        ambiguous = sum(sum(c.values()) for c in groups_.values() if len(c) > 1)
        upper = sum(max(c.values()) for c in groups_.values())
        return dict(n=n, groups=len(groups_), ambiguous_groups=sum(len(c) > 1 for c in groups_.values()),
                    ambiguous=ambiguous, rate=ambiguous/n if n else None,
                    majority_upper=upper/n if n else None)
    return {"pose": tally(mapping), "transition": tally(transitions)}


def gate_diagnostics(demos, schemas, windows, truth, selected=None):
    embed = local_embedding()
    observations, anchors, ranges = [], [], []
    for demo, schema, writes in zip(demos, schemas, windows):
        bounds = {i: w["end"] for w in writes for i in range(w["start"], w["end"] + 1)}
        views = embed([_schema_tokens(s, visual=True) if s else "" for s in schema])
        flags = []
        for i, s in enumerate(schema):
            s = s or dict.fromkeys(("salient_cues", "state_delta", "goal_signal",
                                     "place_signature", "view_exits"), "")
            commands = {demo[i].action}
            if i < bounds.get(i, i):
                commands.add(demo[i+1].action)
            flags.append(bool(i == 0 or s["salient_cues"] or s["state_delta"] or s["goal_signal"]
                         or (s["place_signature"] and not s["place_signature"].startswith(
                             ("corridor", "hallway_straight")))
                         or set(s["view_exits"].split(",")) & {"left", "right", "blocked_ahead"}
                         or commands & {"LEFT", "RIGHT"}))
        observations.append(views)
        anchors.append(flags)
        ranges.append({i for w in writes if w["accepted"] for i in range(w["start"], w["end"]+1)})
    counts, rejects, first = Counter(), Counter(), Counter()
    scores = (observations[0] @ observations[1].T).tolist()
    for i, j in candidate_pairs(demos, None):
        a, b = schemas[0][i] or {}, schemas[1][j] or {}
        label = ("same_pose" if truth[0][i] == truth[1][j] else
                 "same_cell" if truth[0][i][:2] == truth[1][j][:2] else "different_cell")
        checks = {"valid_write": i in ranges[0] and j in ranges[1],
                  "anchors": anchors[0][i] and anchors[1][j],
                  "exits_nonempty": bool(a.get("view_exits") and b.get("view_exits")),
                  "exits_match": not (a.get("view_exits") and b.get("view_exits"))
                                 or a["view_exits"] == b["view_exits"],
                  "place_compatible": not (a.get("place_signature") and b.get("place_signature"))
                                      or a["place_signature"] == b["place_signature"],
                  "score_threshold": scores[i][j] >= .88, "selected": (i, j) == selected}
        counts[f"{label}:observed"] += 1
        failed = False
        for stage, passed in checks.items():
            key = f"{label}:{stage}"
            if not passed:
                rejects[key] += 1
                if not failed:
                    first[key] += 1
                failed = True
            if not failed:
                counts[key] += 1
    return dict(counts=counts, all_rejects=rejects, first_rejects=first)
