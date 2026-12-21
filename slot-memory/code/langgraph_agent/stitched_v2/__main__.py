from collections import Counter, defaultdict
import argparse
import csv
from dataclasses import asdict, astuple
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time

import torch
import yaml

from .decisions import Plan, closed_loop, fixed_prefixes, scripted_actor
from .evidence import (candidates, collision, commit_schemas, gate_diagnostics, rank,
                       weak_supervision, window_key)
from .learning import edges_for, features, fit
from .probes import independent_walks, score_probes
from .public import TASK, candidate_pairs, digest, route, select_rule
from .report import Store, atomic, csv_table, failures, jsonl, paired
from .simulator import collect, designated, evaluate, regression, trials

PROTOCOL = "slot_memory_v2"


def regression_expected(path, key):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {(int(row["layout_seed"]), row[key]): row for row in rows}
    if len(result) != 96 or len(result) != len(rows):
        raise ValueError(f"incomplete or duplicate regression keys in {path.name}")
    return result


def check_regression(t, demos, truth, expected, oracle):
    result = regression(t, demos, truth)
    for k, v in result.items():
        if k in expected and int(expected[k]) != v:
            raise ValueError(f"{t.key} {k}: native {v}, regression {expected[k]}")
    checks = dict(opt=result["optimal"], budget=result["budget"], via_J=result["via_j"],
                  common_cells=result["shared_cells"], true_pose_pairs=result["true_pairs"],
                  pose_matched_false_pairs=result["structure_pairs"]-result["structure_true_pairs"],
                  source_step=result["j_demo1"], dest_step=result["j_demo2"],
                  oracle_success=result["oracle_success"])
    cells = result["shared_cells"]
    band = "low" if 1 <= cells <= 4 else "mid" if 5 <= cells <= 9 else "high" if cells >= 10 else None
    if band != oracle["band"]:
        raise ValueError(f"{t.key} overlap band disagrees with native geometry")
    checks["turns"] = sum(a != "FORWARD" for a in route(demos, designated(t, demos, truth)))
    for k, v in checks.items():
        if int(oracle[k]) != v:
            raise ValueError(f"{t.key} {k}: native {v}, oracle {oracle[k]}")
    return result


def public_digest(demos, writes):
    return digest([[[astuple(o) for o in demo] for demo in demos], writes])


def cross_fit(args, t, demos, schemas, truth, details, grouped, signatures, event,
              walks, walk_writes):
    labels, weak = weak_supervision(demos, details, grouped, signatures)
    offset = len(demos[0])
    weak = [(i, p+offset, n+offset) for i, p, n in weak]
    data = features(demos, schemas, args.mode)
    scope = (digest([[astuple(o) for o in demo] for demo in demos]),)
    chosen, updates, snapshots, probes, ranks, phase_scores = {}, [], [], [], {}, {}
    bank_graph = digest([[astuple(o) for o in demo] for demo in demos])
    for arm in ("G", "G_context"):
        ranks[arm, 0] = rank(demos, details, grouped, weak_history=arm == "G_context")
    ranks["G_weak", 0] = rank(demos, details, grouped, extra=lambda pair: labels.get(pair, .5))
    for arm in ("V", "S"):
        seam = select_rule(demos, details, arm == "V")
        chosen[arm, 0] = seam
    if args.stage != "p1":
        edges = edges_for(demos)
        pool_digest = digest([[astuple(e) for e in demo] for demo in edges])
        for arm in ("R", "T", "L"):
            for u, binder, events in fit(data, edges, weak, arm=arm, budgets=args.updates,
                                          batch=args.batch_size, sampler=args.sampler, seed=args.seed,
                                          scope=scope, device=args.device, match_recent=args.match_recent):
                before = binder.state_digest()
                phase = binder.bind(data)
                values = {}
                if details:
                    i, j = zip(*details)
                    numbers = ((1+(phase[list(i)]-phase[[offset+k for k in j]]).cos().mean(dim=-1))/2)
                    values = dict(zip(details, numbers.tolist()))
                ranks[arm, u] = rank(demos, details, grouped, extra=values.__getitem__)
                phase_scores[arm, u] = values
                probes.extend(dict(event(arm, "transition_probe", r["probe_id"], r["method"], u),
                                   **r, U=u) for r in score_probes(walks, demos, truth, binder,
                                                                  phase, args.mode, scope, schemas, walk_writes))
                after = binder.state_digest()
                if before != after or bank_graph != digest([[astuple(o) for o in d] for d in demos]):
                    raise RuntimeError("frozen Binder or graph was mutated by prediction")
                snapshots.append(dict(event(arm, "snapshot", u), U=u, N=2, frozen=True,
                                      initial_digest=binder.initial_digest, before_query=before,
                                      after_query=after, bank_digest=before, graph_digest=bank_graph,
                                      replay_digest=pool_digest, rng_digest=digest([args.seed, scope, args.sampler,
                                                          [x["batch_digest"] for x in events]]),
                                      snapshot_id=digest([scope, arm, u, before]), buffer_size=sum(map(len, edges)),
                                      fresh_steps=0 if arm == "R" else 2, replay_steps=u, evictions=0,
                                      unique_edges=events[-1]["cumulative_unique"] if events else 0,
                                      edge_draws=sum(e["unique_count"] for e in events),
                                      weak_triplets_available=len(weak)))
            updates.extend(dict(event(arm, "update", row["update_index"]), **row) for row in events)
    for key, ranked in ranks.items():
        chosen[key] = ranked[0][0] if ranked else None
    chosen["O", 0] = designated(t, demos, truth)
    candidate_digest = digest(sorted(details))
    reference = chosen["G", 0]
    feasible = [pair for pair in details
                if truth[0][pair[0]] == truth[1][pair[1]]
                and len(route(demos, pair)) <= t.trial["query"]["decision_limit"]
                and evaluate(t, demos, truth, pair)["script_success"]]
    plans, scores = [], []
    for (arm, u), seam in chosen.items():
        actions = route(demos, seam) if seam is not None else ()
        ranked = ranks.get((arm, u), [])
        transform = details.get(seam, {}).get("transform")
        plan_id = digest([t.key, arm, u, seam, actions])
        plans.append(dict(event(arm, "plan", u), U=u, plan_id=plan_id, full_actions=actions,
                          source_type="oracle" if arm == "O" else "observed_demos",
                          selected_seams=[seam] if seam is not None else [],
                          candidate_set_digest=candidate_digest, step=0, cursor=0,
                          prefix_id=digest([demos[0][0].rgb]), preview=actions[:3],
                          next_action=actions[0] if actions else None, phase_read=arm in ("R","T","L"),
                          phase_applied=arm in ("R","T","L") and bool(ranked), warmup_ok=None, ratio_ok=None,
                          top1_before=reference, top1_after=seam, status="freshly_planned" if actions else "abstain",
                          reason=None if actions else "empty_route" if seam is not None else "no_candidate",
                          ranked_transforms=ranked))
        scored = evaluate(t, demos, truth, seam)
        baseline_actions = route(demos, reference) if reference is not None else ()
        scores.append(dict(event(arm, "script_score", u), **scored, N=2, U=u, plan_id=plan_id,
                           coverage=bool(feasible), candidate_set_digest=candidate_digest,
                           seam=seam, transform=transform, seam_changed=seam != reference,
                           transform_changed=transform != details.get(reference, {}).get("transform"),
                           first_action_changed=actions[:1] != baseline_actions[:1],
                           full_actions=actions))
    rank_tables = {f"{a}@{u}": {key: ix for ix, (_, key, _, _) in enumerate(rs, 1)}
                   for (a,u), rs in ranks.items()}
    candidate_rows = [dict(event("shared", "candidate", i, j), source=[0,i], target=[1,j], **row,
                           weak_label=labels.get((i,j)), eligible=True, first_reject=None, all_rejects=[],
                           phase_score={f"{a}@{u}": values[i,j] for (a,u), values in phase_scores.items()},
                           rank_no_phase=rank_tables["G@0"][row["transform"]],
                           rank_phase={name: table[row["transform"]] for name,table in rank_tables.items()
                                       if name[0] in ("R","T","L")},
                           input_digest=digest([data[i].numpy().tobytes().hex(),
                                                data[offset+j].numpy().tobytes().hex()]),
                           schema_mask=[bool(schemas[0][i]), bool(schemas[1][j])]) for (i,j), row in details.items()]
    fitted = (updates, snapshots, probes, plans, scores, candidate_rows)
    selections = {arm: chosen.get((arm, max(args.updates) if arm == "L" else 0)) for arm in ("G","L")}
    return fitted, selections


def execute(args, t, gold, oracle, store, endpoint):
    frames = {} if args.stage in ("p1", "p3", "export") or endpoint else None
    demos, truth = collect(t, frames=frames)
    band = oracle["band"]
    key = digest([PROTOCOL, "development", t.key, args.seed])
    shared = dict(protocol=PROTOCOL, schema_version=2, run_id=store.run_id, domain=t.key[0],
                  split="development", layout_sha256=t.layout, trial_id=t.key[-1], band=band,
                  stream_id=key, pair_key=key, seed=args.seed, episode_uid=f"{store.run_id}/{key}")

    if args.stage == "p0":
        return {"regression": [dict(shared, **check_regression(t, demos, truth, gold, oracle),
                                    layout_seed=t.seed)]}
    writes = [[], []]
    if args.mode != "rules_only":
        from .endpoint import get_writes
        writes = get_writes(args, t.key, demos, frames, endpoint)
    sd = public_digest(demos, [[{k:v for k,v in w.items() if k != "hit"}
                                for w in ws] for ws in writes])
    shared["evidence_digest"] = sd

    def event(arm, stage, *identity):
        fields = {k:v for k,v in shared.items() if k != "band" or stage in
                  {"script_score", "fixed_prefix", "closed_loop", "evidence", "transition_probe"}}
        return dict(fields, arm=arm, stage=stage, event_id=digest([store.run_id, key, arm, stage, identity]))

    result = {}
    if args.stage in ("export", "p1"):
        result["demos"] = [dict(event("shared", "demo", d, i), demo_uid=f"{key}/{d}",
                                step=i, available_at=i, frame_ref=f"frames/{o.rgb}.png",
                                frame_digest=o.rgb, done=i == len(trace)-1, **asdict(o))
                           for d, trace in enumerate(demos) for i, o in enumerate(trace)]
        result["writes"] = [dict(event("shared", "write", d, w["start"]), demo_uid=f"{key}/{d}", **w)
                            for d, windows in enumerate(writes) for w in windows]
        if frames is not None:
            from PIL import Image
            for frame_id, image in frames.items():
                output = args.output / args.stage / "public" / "frames" / f"{frame_id}.png"
                if not output.exists():
                    output.parent.mkdir(parents=True, exist_ok=True)
                    temp = output.with_suffix(".tmp")
                    Image.fromarray(image).save(temp, format="PNG")
                    temp.replace(output)
    if args.stage == "export":
        return result
    schemas = tuple(commit_schemas(d, w) for d, w in zip(demos, writes))
    details, groups_, signatures = candidates(demos, schemas, args.mode, args.candidate_rule)
    walks, walk_writes = [], []
    if args.stage == "p2" and not args.no_probes:
        probe_frames = {} if endpoint and args.mode != "rules_only" else None
        walks = list(independent_walks(t, 20261212, probe_frames))
        walk_writes = [[] for _ in walks]
        if args.mode != "rules_only":
            walk_writes = get_writes(args, t.key, tuple(trace for trace, _ in walks),
                                     probe_frames, endpoint, role="probe")
    fitted, chosen = cross_fit(args, t, demos, schemas, truth, details, groups_, signatures,
                               event, walks, walk_writes)
    if walks and args.mode != "rules_only":
        result["probe_writes"] = [dict(event("shared", "probe_write", d, w["start"]), **w)
                                  for d, windows in enumerate(walk_writes) for w in windows]
    names = ("updates", "snapshots", "probes", "plans", "trials", "candidates")
    result.update((name, rows) for name, rows in zip(names, fitted) if rows)
    if args.stage == "p1":
        result["labels"] = [dict(event("shared","labels"), truth=truth, oracle_seam=designated(t,demos,truth),
                                 optimum=t.trial["query"]["optimal_action_steps"])]
        result["evidence"] = [dict(event("shared", "evidence"),
                                   static=collision(features(demos, schemas, args.mode, history=0), demos, truth),
                                   history=collision(features(demos, schemas, args.mode), demos, truth),
                                   gate=gate_diagnostics(demos, schemas, writes, truth, chosen["G"]),
                                   true_candidates=sum(truth[0][i]==truth[1][j] for i,j in details),
                                   candidate_count=len(details), writer_enabled=args.mode != "rules_only",
                                   comparisons={sig: dict(candidate_n=len(pairs), true_n=sum(
                                       truth[0][i]==truth[1][j] for i,j in pairs))
                                       for sig, pairs in ((s,candidate_pairs(demos,s)) for s in ("rgb","structure"))},
                                   target_beacon_written=bool(schemas[-1][-1] and
                                                              schemas[-1][-1]["goal_signal"]),
                                   target_beacon_available=demos[-1][-1].beacon)]
    if args.stage == "p3":
        plans = {arm: Plan.stitched(demos, seam) if seam is not None else None for arm, seam in chosen.items()}
        actor = endpoint.actor if endpoint else scripted_actor
        prefix = list(fixed_prefixes(t, demos, truth, plans, frames, actor, schemas,
                                     evidence_prompt=not args.old_prompt))
        result["fixed"] = [dict(event(row["arm"], "fixed_prefix", row["step"]), **{k:v for k,v in row.items()
                               if k != "arm"}, controller="endpoint" if endpoint else "scripted") for row in prefix]
        if args.closed_loop:
            result["actor"] = []
            for row in closed_loop(t, demos, plans, frames, actor, schemas,
                                   evidence_prompt=not args.old_prompt):
                decisions = row.pop("decisions")
                arm = row.pop("arm")
                result["actor"].append(dict(event(arm, "closed_loop"), **row,
                                            controller="endpoint" if endpoint else "scripted"))
                result.setdefault("decisions", []).extend(dict(event(arm, "decision", e["step"]), **e)
                                                          for e in decisions)
    return result


def aggregate(output, stage, records):
    out = output / stage
    combined = defaultdict(list)
    for record in records:
        for kind, rows in record.items():
            combined[kind].extend(rows)
    for name, rows in combined.items():
        if name in {"regression", "trials", "probes", "fixed", "actor", "evidence", "decisions"}:
            csv_table(out / "scored" / f"{name}.csv", rows)
        elif name == "labels":
            jsonl(out / "private" / "labels.jsonl", rows)
        else:
            # Oracle plans are evaluator-only.
            jsonl(out / "public" / f"{name}.jsonl", [r for r in rows if r.get("arm") != "O"])
            oracle = [r for r in rows if r.get("arm") == "O"]
            if oracle:
                jsonl(out / "private" / f"{name}.jsonl", oracle)
    scored = combined["trials"]
    if scored:
        jsonl(out / "analysis" / "failures.jsonl", failures(scored))
        expected = sorted({r["pair_key"] for r in scored})
        atomic(out / "analysis" / "expected.json", json.dumps(expected))
        summarize(scored, out / "analysis" / "paired.csv", expected)
    if combined["actor"]:
        rows = combined["actor"]
        keys = sorted({r["pair_key"] for r in rows})
        csv_table(out / "analysis" / "actor_paired.csv", [
            paired(rows, keys, a,b,"actor_success") for a,b in (("L","G"),("O+","W"))])
    if combined["fixed"]:
        samples = {(r["pair_key"], r["prefix_id"], r["arm"]): r for r in combined["fixed"]}
        decision_pairs = []
        for arm, baseline in (("O+","W"),("O+","O-"),("W","O-"),("L","G")):
            groups = defaultdict(list)
            for (key, prefix, condition), row in samples.items():
                if condition != arm or row["action_correct"] is None:
                    continue
                other = samples.get((key, prefix, baseline))
                if other is None or other["action_correct"] is None:
                    continue
                if other["context_digest"] != row["context_digest"]:
                    raise ValueError("fixed-prefix conditions differ outside memory")
                groups[key, arm].append(row)
                groups[key, baseline].append(other)
            rows = [dict(rs[0], action_correct=sum(r["action_correct"] for r in rs)/len(rs))
                    for rs in groups.values()]
            keys = sorted({r["pair_key"] for r in rows})
            decision_pairs.append(dict(n_prefixes=sum(len(rs) for rs in groups.values())//2,
                                       **paired(rows, keys, arm, baseline, "action_correct")))
        csv_table(out / "analysis" / "decision_paired.csv", decision_pairs)
    return combined


def summarize(rows, output, expected):
    summaries = []
    for u in sorted({r["U"] for r in rows if r["arm"] == "L"}):
        for a,b in (("L","G"),("L","R"),("L","V"),("L","G_weak"),("L","G_context")):
            subset = [r for r in rows if r["arm"] == a and r["U"] == u
                      or r["arm"] == b and r["U"] == 0]
            summaries.append(dict(U=u, **paired(subset, expected, a,b)))
    csv_table(output, summaries)


def main(argv=None):
    parser = argparse.ArgumentParser(description="MiniGrid stitched_v2 development experiments")
    parser.add_argument("stage", choices=("p0", "export", "p1", "p2", "p3", "analyze"))
    parser.add_argument("--dev-private", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="layout 31001, two samples per band")
    parser.add_argument("--pilot", action="store_true", help="four layouts, two samples per band")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0, choices=(0,1,2))
    parser.add_argument("--updates", type=int, nargs="+", default=[64])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sampler", choices=("resample","fixed","recent","none"), default="resample")
    parser.add_argument("--match-recent", action="store_true")
    parser.add_argument("--mode", choices=("rules_only","hybrid","llm_only"), default="rules_only")
    parser.add_argument("--candidate-rule", choices=("main","all"), default="main")
    parser.add_argument("--no-probes", action="store_true")
    parser.add_argument("--closed-loop", action="store_true")
    parser.add_argument("--old-prompt", action="store_true")
    parser.add_argument("--writer-cache", type=Path)
    parser.add_argument("--endpoint-env", help="environment variable holding the existing compatible endpoint URL")
    parser.add_argument("--endpoint-model")
    parser.add_argument("--writer-model", help="original served model ID for offline cache reads")
    parser.add_argument("--backend", choices=("vllm","sglang"), default="vllm")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.stage == "analyze":
        with (args.output / "p2" / "scored" / "trials.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            for k in ("script_success", "infra_error"):
                r[k] = bool(int(r[k]))
            r["U"] = int(r["U"])
        analysis = args.output / "p2" / "analysis"
        expected = json.loads((analysis / "expected.json").read_text())
        summarize(rows, analysis / "paired.csv", expected)
        return
    if args.dev_private is None:
        parser.error("--dev-private is required")
    if args.smoke and args.pilot:
        parser.error("--smoke and --pilot are mutually exclusive")
    if min(args.updates) < 0 or args.batch_size < 1 or args.threads < 1:
        parser.error("updates must be nonnegative and batch size and threads positive")
    if args.sampler == "none" and max(args.updates) > 0 and args.stage in {"p2", "p3"}:
        parser.error("sampler none requires only U=0")
    args.updates = sorted(set(args.updates))
    protocol_path = args.protocol or args.dev_private.parent / "protocol.yaml"
    protocol = yaml.safe_load(protocol_path.read_text())
    if protocol["protocol"] != PROTOCOL or protocol["scope"] != "development":
        parser.error("this runner requires the development v2 contract")
    if args.mode != "rules_only" and args.writer_cache is None:
        parser.error("model evidence requires --writer-cache")
    if args.mode != "rules_only" and not (args.endpoint_model or args.writer_model):
        parser.error("provide the original Writer model ID with --endpoint-model or --writer-model")
    if args.mode != "rules_only" or args.endpoint_env:
        from .endpoint import writer_identity
        args.writer_identity = writer_identity(args, protocol)
    if bool(args.endpoint_env) != bool(args.endpoint_model):
        parser.error("--endpoint-env and --endpoint-model must be provided together")
    torch.set_num_threads(args.threads)
    gold = regression_expected(args.dev_private / "dev_regression.csv", "trial")
    oracle = regression_expected(args.dev_private / "dev_oracle.csv", "trial_id")
    def git(*command):
        try:
            return subprocess.check_output(["git", *command], stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):
            return None

    head, dirty = git("rev-parse", "HEAD"), git("diff", "--no-ext-diff", "--binary", "HEAD")
    metadata = {k:v for k,v in vars(args).items() if not isinstance(v,Path)}
    metadata.update(commit=head.decode().strip() if head else None,
                    dirty_diff_digest=digest(dirty.hex()) if dirty is not None else None,
                    source_digest=digest([[p.name,p.read_text()] for p in sorted(Path(__file__).parent.glob("*.py"))]),
                    manifest_digest=digest([p.read_text() for p in sorted(args.dev_private.glob("dev_*"))]),
                    dependencies={name:version(name) for name in ("torch","minigrid","PyYAML")},
                    protocol_digest=digest(protocol), timezone="UTC", controller="endpoint" if args.endpoint_env else "scripted",
                    model_checkpoint_expected=protocol["model"]["checkpoint"] if args.endpoint_env else None,
                    relevant_dependencies={str(p):digest(p.read_text()) for p in
                        (Path("langgraph_agent/slot_binding.py"), Path("langgraph_agent/stitched_navigation.py"),
                         Path("langgraph_agent/stitched_map.py"), Path("vlm_miniworld_lora_ppo/nav_prompts.py"))})
    if args.stage in ("p2", "p3"):
        gate = args.output / "p0" / "acceptance.json"
        if (not gate.is_file() or json.loads(gate.read_text()) !=
                {"n": 96, "manifest_digest": metadata["manifest_digest"]}):
            parser.error("P2/P3 require a passing 96-trial P0 for the same development data")
    store = Store(args.output, args.stage, metadata)
    samples, completed = defaultdict(int), []
    started = time.monotonic()
    endpoint = None
    if args.endpoint_env:
        from .endpoint import EndpointSession
        endpoint = EndpointSession(args, protocol)
    try:
        for t in trials(args.dev_private):
            k = t.seed,t.key[-1]
            band = oracle[k]["band"]
            if args.smoke and t.seed != 31001:
                continue
            if (args.smoke or args.pilot) and samples[t.seed,band] >= 2:
                continue
            samples[t.seed,band] += 1
            record = store.load(t.key)
            if record is None:
                record = execute(args, t, gold[k], oracle[k], store, endpoint)
                store.save(t.key, record)
            completed.append(record)
            if len(completed)%20 == 0:
                print(f"{args.stage} {len(completed)} trials {time.monotonic()-started:.1f}s", flush=True)
    finally:
        if endpoint:
            endpoint.close()
    n = 6 if args.smoke else 24 if args.pilot else 96
    if len(completed) != n:
        raise ValueError("development scope is incomplete")
    combined = aggregate(args.output, args.stage, completed)
    if args.stage == "p0" and n == 96:
        if set(samples.values()) != {8} or len(samples) != 12:
            raise ValueError("expected eight trials per overlap band in each development layout")
        for name, target in protocol["regression"].items():
            if name in ("check_first_frame","tie_break"):
                continue
            field = "oracle_success" if name == "oracle" else f"{name.removeprefix('exact_')}_success"
            if sum(r[field] for r in combined["regression"]) != target:
                raise ValueError(f"aggregate regression mismatch: {name}")
        atomic(args.output / "p0" / "acceptance.json",
               json.dumps({"n": n, "manifest_digest": metadata["manifest_digest"]}))
    scores = Counter((r["arm"],r["U"]) for r in combined["trials"] if r["script_success"])
    print(f"{args.stage} completed {n} trials in {time.monotonic()-started:.1f}s {dict(scores)}",flush=True)


if __name__ == "__main__":
    main()
