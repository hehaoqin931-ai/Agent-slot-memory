"""Private simulator and scorer. Predictors consume Observation tuples only."""
from collections import Counter
from dataclasses import dataclass
import hashlib
from importlib.metadata import version

from ..eval_diagnostics import _moves
from ..minigrid import MiniGridAdapter, floor_graph
from ..stitched_navigation import _path, load_stitched_manifest
from .public import Observation, TASK, candidate_pairs, digest, route, select_rule


@dataclass(frozen=True)
class Trial:
    layout: str
    seed: int
    trial: dict

    @property
    def key(self):
        return "minigrid", self.layout, self.trial["trial_id"]

    def reset(self, role, spec=None):
        spec = self.trial[role] if spec is None else spec
        options = {"layout_sha256": self.layout, "env_config": {"layout_seed": self.seed},
                   "start": spec["start"], "goal": spec["goal"], "heading": spec["heading"]}
        adapter = MiniGridAdapter(options)
        try:
            packet = adapter.reset({"options": options, "task": TASK})
        except BaseException:
            adapter.close()
            raise
        return adapter, packet


def trials(directory):
    if version("minigrid") != "3.1.0":
        raise ValueError("MiniGrid 3.1.0 is required for the pinned renderer")
    layouts = set()
    for seed in range(31001, 31005):
        manifest = load_stitched_manifest(directory / f"dev_{seed}.json", "minigrid")
        spec = manifest["domains"]["minigrid"]
        if manifest["layout_seed"] != seed or spec["layout_sha256"] in layouts:
            raise ValueError("unexpected or duplicate development layout")
        if len(spec["trials"]) != 24:
            raise ValueError("expected 24 trials in each development layout")
        layouts.add(spec["layout_sha256"])
        yield from (Trial(spec["layout_sha256"], seed, trial) for trial in spec["trials"])


def observation(packet, action=None, beacon=False, frames=None):
    frame = packet["public"]["frame"]
    rgb = hashlib.sha256(frame.tobytes()).hexdigest()
    if frames is not None:
        frames[rgb] = frame.copy()
    structure = frame[16::32, 16::32, 0].tobytes().hex()
    if len(structure) != 98:
        raise ValueError("unexpected MiniGrid renderer geometry")
    return Observation(rgb, structure, action, packet["public"].get("feedback", {}).get("result"),
                       beacon and packet["audit"]["success"])


def pose(packet):
    return tuple(map(int, (*packet["audit"]["pos"], packet["audit"]["agent_dir"])))


def rollout(trial, role, actions, *, spec=None, frames=None):
    adapter, packet = trial.reset(role, spec)
    trace, truth = [observation(packet, frames=frames)], [pose(packet)]
    query = trial.trial["query"]
    budget = query["decision_limit"] if role == "query" and spec is None else len(actions)
    reason = "plan_ended"
    try:
        for action in actions[:budget]:
            packet = adapter.step(action)
            trace.append(observation(packet, action, role == "demo_2", frames))
            truth.append(pose(packet))
            if packet["terminated"] or packet["truncated"]:
                reason = "success" if packet["audit"]["success"] else "environment_ended"
                break
        else:
            if len(actions) >= budget and role == "query" and spec is None:
                reason = "budget"
        if role.startswith("demo") and (reason != "success" or len(trace) != len(actions) + 1):
            raise ValueError("pinned demonstration did not reach its endpoint")
        return tuple(trace), tuple(truth), reason
    finally:
        adapter.close()


def collect(trial, frames=None):
    traces = [rollout(trial, role, trial.trial[role]["actions"], frames=frames)
              for role in ("demo_1", "demo_2")]
    return tuple(entry[0] for entry in traces), tuple(entry[1] for entry in traces)


def designated(trial, demos, truth):
    junction = tuple(trial.trial["junction"])
    matches = [(i, j) for i, a in enumerate(truth[0]) for j, b in enumerate(truth[1])
               if a == b and a[:2] == junction
               and len(route(demos, (i, j))) == trial.trial["query"]["stitched_action_steps"]]
    return min(matches, key=lambda seam: (len(route(demos, seam)), seam))


def evaluate(trial, demos, truth, seam, actions=None):
    query = trial.trial["query"]
    optimum = query["optimal_action_steps"]
    actions = route(demos, seam) if actions is None and seam is not None else (actions or ())
    trace, _, reason = rollout(trial, "query", actions)
    steps = len(trace) - 1
    correct = seam is not None and truth[0][seam[0]] == truth[1][seam[1]]
    success = reason == "success"
    first_error = ("no_candidate" if seam is None else "wrong_transform" if not correct else
                   "route_exceeds_budget" if len(actions) > query["decision_limit"] and not success else
                   "blocked" if any(o.feedback == "blocked" for o in trace) else
                   None if success else reason)
    return dict(plan_found=bool(actions), selection_correct=correct, all_seams_correct=correct,
                full_length=len(actions), script_success=success, grounded_success=success and correct,
                false_shortcut=bool(actions) and len(actions) < optimum, steps=steps, end_reason=reason,
                first_error=first_error, infra_error=False, SPL=optimum / max(steps, optimum) if success else 0)


def regression(trial, demos, truth):
    query = trial.trial["query"]
    first, second = truth
    common = {p[:2] for p in first} & {p[:2] for p in second}
    edges = [set(zip(path, path[1:])) for path in truth]
    i, j = designated(trial, demos, truth)
    initial, _, _ = rollout(trial, "query", ())
    oracle = evaluate(trial, demos, truth, (i, j))
    adapter, _ = trial.reset("query")
    try:
        graph = floor_graph(adapter.env)
        optimum = len(_path((first[0][:2], first[0][2]),
                            lambda p: p[0] == tuple(query["goal"]),
                            lambda p: _moves(graph, "minigrid", p).items()))
    finally:
        adapter.close()
    result = dict(optimal=optimum, budget=(13 * optimum + 9) // 10 + 2,
                  via_j=oracle["full_length"], shared_cells=len(common),
                  shared_poses=len(set(first) & set(second)),
                  true_pairs=sum(a == b for a in first for b in second),
                  shared_edges=len(edges[0] & edges[1]), j_demo1=i, j_demo2=j,
                  j_rgb_equal=int(demos[0][i].rgb == demos[1][j].rgb),
                  j_structure_equal=int(demos[0][i].structure == demos[1][j].structure),
                  via_j_right=int("RIGHT" in route(demos, (i, j))),
                  oracle_success=int(oracle["script_success"]))
    for signature in ("rgb", "structure"):
        pairs = candidate_pairs(demos, signature)
        result[f"{signature}_pairs"] = len(pairs)
        result[f"{signature}_true_pairs"] = sum(first[a] == second[b] for a, b in pairs)
        if getattr(initial[0], signature) != getattr(demos[0][0], signature):
            pairs = []
        for mode in ("short", "vote"):
            seam = select_rule(demos, pairs, mode == "vote")
            scored = evaluate(trial, demos, truth, seam)
            for short, name in (("plan", "plan_found"), ("correct", "selection_correct"),
                                ("success", "script_success")):
                result[f"{signature}_{mode}_{short}"] = int(seam is not None if short == "plan" else scored[name])
    return result
