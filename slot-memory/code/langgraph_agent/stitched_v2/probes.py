"""Independent native walks and private scoring of fixed public catalogs."""
from dataclasses import astuple

import torch

from ..minigrid import floor_graph
from .evidence import commit_schemas, static_tokens, vectors
from .learning import seeded
from .public import ACTIONS, digest
from .simulator import rollout


def independent_walks(trial, seed, frames=None):
    env, _ = trial.reset("query")
    try:
        floor = sorted(floor_graph(env.env))
    finally:
        env.close()
    for walk in range(2):
        rng = seeded(seed, trial.key, f"transition-probe-{walk}")
        start = rng.choice(floor)
        # Any goal outside the maximum possible reach of a 16-action probe
        # preserves the ordinary public frame and avoids terminal censoring.
        goal = [p for p in floor if sum(abs(x-y) for x, y in zip(start, p)) > 16]
        actions = rng.choices(ACTIONS, weights=(.6, .2, .2), k=16)
        heading = rng.randrange(4)
        if not goal:
            # Find a cell the sampled action sequence cannot reach on this map.
            from ..eval_diagnostics import _moves
            env, _ = trial.reset("query")
            try:
                graph = floor_graph(env.env)
            finally:
                env.close()
            pose, visited = (start, heading), {start}
            for action in actions:
                pose = _moves(graph, "minigrid", pose)[action]
                visited.add(pose[0])
            goal = [p for p in floor if p not in visited]
        yield rollout(trial, "probe", actions,
                      spec=dict(start=start, goal=rng.choice(goal), heading=heading), frames=frames)[:2]


def score_probes(walks, demos, truth, binder, phases, mode, scope,
                 demo_schemas, walk_writes):
    catalog = tuple(p for trace in truth for p in trace)
    signatures = ([static_tokens(s) for schemas in demo_schemas for s in schemas]
                  if mode == "llm_only" else [o.structure for demo in demos for o in demo])
    seen = {(path[i], obs.action, path[i+1]) for demo, path in zip(demos, truth)
            for i, obs in enumerate(demo[1:])}
    order = sorted(range(len(catalog)), key=lambda i: digest([scope, "catalog", i]))
    results = []
    for walk, (trace, path) in enumerate(walks):
        causal = [commit_schemas(trace, walk_writes[walk], through=i) for i in range(len(trace))]
        rows = (vectors(trace, mode=mode) if mode == "rules_only" else
                torch.stack([vectors(trace[:i+1], schemas, mode=mode)[-1]
                             for i, schemas in enumerate(causal)]))
        no_action = binder.scores(rows, [()] * len(rows), phases).tolist()
        for horizon in (0, 1, 3, 5):
            n = len(trace)-horizon
            sequences = [tuple(o.action for o in trace[i+1:i+horizon+1]) for i in range(n)]
            model = binder.scores(rows[:n], sequences, phases).tolist()
            for i in range(n):
                positives = {j for j, p in enumerate(catalog) if p == path[i+horizon]}
                bucket = ("seen" if horizon == 1 and (path[i], sequences[i][0], path[i+1]) in seen
                          else "unseen_node" if path[i] not in catalog or not positives
                          else "unseen_edge_both_nodes_seen" if horizon == 1
                          else "both_nodes_seen")
                static = static_tokens(causal[i][-1])
                query_eligible = mode != "llm_only" or bool(static)
                signature = static if mode == "llm_only" else trace[i].structure
                lookup = [float(o == signature) for o in signatures]
                methods = {"binder": model[i], "lookup": lookup}
                if horizon:
                    methods["no_action"] = no_action[i]
                for method, scores in methods.items():
                    ranked = sorted(order, key=lambda j: -scores[j]) if query_eligible else []
                    rank = next((r for r, j in enumerate(ranked, 1) if j in positives), None)
                    maximum = max(scores)
                    results.append(dict(probe_id=f"{walk}:{i}:{horizon}", horizon=horizon, method=method,
                                        OOV=not positives, seen_bucket=bucket, candidate_n=len(catalog),
                                        positive_n=len(positives), rank=rank, top1=rank == 1,
                                        top3=rank is not None and rank <= 3, MRR=1/rank if rank else 0,
                                        tie_n=sum(s == maximum for s in scores) if ranked else None,
                                        blocked=any(o.feedback == "blocked" for o in trace[i+1:i+horizon+1]),
                                        actions=sequences[i], query_schema=bool(static),
                                        reason=None if ranked else "missing_probe_schema",
                                        public_digest=digest(astuple(trace[i]))))
    return results
