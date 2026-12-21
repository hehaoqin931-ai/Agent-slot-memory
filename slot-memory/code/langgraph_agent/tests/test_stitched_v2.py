from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from langgraph_agent.stitched_v2.decisions import Cursor, Plan, advice, request_actor, scripted_actor
from langgraph_agent.stitched_v2.evidence import (
    candidates, commit_schemas, rank, vectors, weak_supervision, window_key,
)
from langgraph_agent.stitched_v2.learning import edges_for, features, fit, schedule
from langgraph_agent.stitched_v2.public import Observation, groups, poses
from langgraph_agent.stitched_v2.report import Store, paired
from langgraph_agent.stitched_v2.simulator import Trial, collect, evaluate, trials
from langgraph_agent.stitched_navigation import load_stitched_manifest


def observation(i, action=None, feedback=None):
    return Observation(str(i), (bytes([i])*49).hex(),
                       action, feedback)


def test_pose_and_vote_repeat_turns_at_same_cell():
    a = (observation(0), observation(1, "RIGHT", "turned"),
         observation(2, "LEFT", "turned"), observation(3, "FORWARD", "moved"))
    b = (observation(0), observation(1, "RIGHT", "turned"), observation(2, "LEFT", "turned"))
    assert poses(a) == [(0,0,0), (0,0,1), (0,0,0), (1,0,0)]
    votes = groups((a,b), [(0,0),(1,1),(2,2),(1,0)])
    assert len(votes[(0,0,0)]) == 1
    assert len(votes[(0,0,0)][0,0]) == 3
    assert (1,0,0) in votes


def test_causal_input_and_cache_ignores_future_frames():
    trace = tuple(observation(i, "LEFT" if i else None, "turned" if i else None) for i in range(6))
    altered = (*trace[:4], observation(25,"RIGHT","turned"), observation(26,"RIGHT","turned"))
    assert torch.equal(vectors(trace)[:4], vectors(altered)[:4])
    assert window_key(("scope",),trace,0,3,{}) == window_key(("scope",),altered,0,3,{})
    patch = {"facts":[{"subject":"obs_2", "predicate":"place_signature",
                       "value":"junction", "evidence":["obs:2"]},
                      {"subject":"obs_3", "predicate":"place_signature",
                       "value":"future", "evidence":["obs:4"]}]}
    windows = [dict(start=0,end=3,written_at=4,accepted=True,patch=patch)]
    assert all(x is None for x in commit_schemas(trace, windows, through=3))
    schemas = commit_schemas(trace, windows, through=4)
    assert schemas[2]["place_signature"] == "junction" and schemas[3] is None


def test_seed_matched_replay_and_frozen_read():
    torch.set_num_threads(1)
    traces = tuple(tuple(observation((i+d)%16, "FORWARD" if i else None, "moved" if i else None)
                         for i in range(12)) for d in range(2))
    edges = edges_for(traces)
    fixed, _, _ = schedule(edges, 5, 6, "fixed", 0, ("same",))
    resampled, _, _ = schedule(edges, 5, 6, "resample", 0, ("same",))
    assert all(b == fixed[2] for b in fixed[2:])
    assert fixed[:3] == resampled[:3] and any(b != fixed[2] for b in resampled[3:])
    assert resampled == schedule(edges, 5, 6, "resample", 0, ("same",))[0]
    rows = features(traces, ((None,)*12,)*2, "rules_only")
    def learn(arm, seed):
        return list(fit(rows, edges, [(0,12,13)], arm=arm, budgets=[2], batch=6,
                        sampler="resample", seed=seed, scope=("same",), device="cpu"))[0]
    _, t, t_events = learn("T", 0)
    _, l, l_events = learn("L", 0)
    assert t.initial_digest == l.initial_digest != learn("T", 1)[1].initial_digest
    assert [e["edge_ids"] for e in t_events] == [e["edge_ids"] for e in l_events]
    assert [e["triplet_count"] for e in l_events] == [0,1,1,1]
    before = l.state_digest()
    phase = l.bind(rows)
    assert l.scores(rows[:1], [("LEFT","RIGHT")], phase).shape == (1,len(rows))
    assert l.state_digest() == before


@pytest.mark.parametrize("n", [13,25])
def test_full_cursor_and_actual_prompt(n):
    trace = tuple(observation(i, "FORWARD" if i else None,"moved" if i else None) for i in range(n+1))
    plan = Plan(("FORWARD",)*n,("moved",)*n,tuple(o.structure for o in trace))
    c = Cursor(plan)
    c.observe_start(trace[0])
    for i in range(n):
        assert len(c.remaining()) == n-i
        assert len(advice(c.remaining(),False)["recommended_plan"]["preview"]) <= 3
        c.advance(trace[i+1])
    assert c.remaining() == ()
    c.observe_start(trace[0])
    c = Cursor(plan)
    c.observe_start(trace[0])
    c.advance(observation(0,"FORWARD","blocked"))
    assert not c.remaining()
    frames = {o.rgb:np.zeros((7,7,3),dtype=np.uint8) for o in trace}
    action, measured = request_actor(scripted_actor, trace[:4],frames,advice(("RIGHT",),True))
    assert action == "RIGHT" and measured["sent"] and measured["adopted"]
    assert measured["frame_refs"] == ["0","1","2","3"]
    action, measured = request_actor(scripted_actor, trace[:4],frames,advice(("RIGHT",),True),budget=4)
    assert action == "FORWARD" and not measured["sent"] and measured["truncated_keys"]


def test_checkpoint_resume_and_cluster_pairing(tmp_path):
    key = ("minigrid","sha","trial")
    store = Store(tmp_path,"p2",{"config":1})
    store.save(key,{"values":[1,2]})
    assert Store(tmp_path,"p2",{"config":1}).load(key) == {"values":[1,2]}
    with pytest.raises(ValueError,match="configuration changed"):
        Store(tmp_path,"p2",{"config":2})
    records = [dict(pair_key=pair, arm=arm, script_success=score, layout_sha256=layout, band="low")
               for pair, layout, arm, score in (("a","x","L",1),("a","x","G",0),
                                               ("b","y","L",0),("b","y","G",1),
                                               ("c","y","L",1),("c","y","G",1))]
    result = paired(records,["a","b","c"],"L","G")
    assert (result["n10"],result["n01"],result["n11"],result["effect_pp"]) == (1,1,1,25)
    assert not paired(records[:-1],["a","b","c"],"L","G")["accepted"]
    with pytest.raises(ValueError,match="duplicate"):
        paired(records+[records[0]],["a","b","c"],"L","G")


def test_historical_001_is_false_shortcut():
    root = Path(__file__).resolve().parents[4]
    path = root / "artifacts/stitched_nav_20261211/stitched_manifest.json"
    if not path.exists():
        pytest.skip("historical manifest is outside the AgileCode checkout")
    manifest = load_stitched_manifest(path,"minigrid")
    info = manifest["domains"]["minigrid"]
    t = Trial(info["layout_sha256"],manifest["layout_seed"],info["trials"][0])
    demos, truth = collect(t)
    scored = evaluate(t,demos,truth,(8,8))
    assert scored["full_length"] == 14 and t.trial["query"]["optimal_action_steps"] == 19
    assert scored["false_shortcut"] and not scored["selection_correct"] and not scored["script_success"]


def test_development_metadata_does_not_change_predictions():
    if not (path := os.environ.get("STITCHED_V2_DEV_PRIVATE")):
        pytest.skip("set STITCHED_V2_DEV_PRIVATE to the handoff data directory")
    t = next(trials(Path(path)))
    demos, truth = collect(t)
    renamed = replace(t, trial=dict(t.trial, trial_id="different_name"))
    d2, _ = collect(renamed)
    assert d2 == demos

    def proposal(public_demos):
        schemas = tuple((None,)*len(d) for d in public_demos)
        details, grouped, signatures = candidates(public_demos,schemas,"rules_only")
        return rank(public_demos,details,grouped), weak_supervision(public_demos,details,grouped,signatures)

    shuffled_truth = tuple(tuple(reversed(p)) for p in truth)
    assert shuffled_truth != truth
    assert proposal(demos) == proposal(d2)
    assert t.key != renamed.key


def test_real_http_transport_shape_with_fake_models(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import httpx
    from langgraph_agent.stitched_v2 import endpoint
    from langgraph_agent.stitched_v2.endpoint import EndpointSession, get_writes

    frames = {str(i): np.zeros((7,7,3), dtype=np.uint8) for i in range(3)}
    trace = (observation(0), observation(1, "RIGHT", "turned"), observation(2, "FORWARD", "moved"))
    received = []
    patch = dict(entities=[dict(ref="obs_2", kind="view", label="current view", evidence=["obs:2"])],
                 facts=[dict(subject="obs_2", predicate="place_signature", value="junction",
                             evidence=["obs:2"])], uncertainties=[], attention=[])

    def serve(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data":[{"id":"frozen-test"}]})
        body = json.loads(request.content)
        received.append(body)
        assert body["model"] == "frozen-test" and body["seed"] == 20261210
        assert body["temperature"] == 0
        assert all(s not in request.content for s in (b"private-only", b"optimal_action_steps"))
        assert any(x["type"] == "image_url" for m in body["messages"]
                   if isinstance(m["content"],list) for x in m["content"])
        content = patch if body["max_tokens"] == 1536 else {"action":"RIGHT"}
        return httpx.Response(200, json={"choices":[{"finish_reason":"stop",
                                                    "message":{"content":json.dumps(content)}}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(serve), **kw))
    monkeypatch.setenv("TEST_ENDPOINT_URL", "http://test.invalid/v1")
    args = SimpleNamespace(endpoint_env="TEST_ENDPOINT_URL", endpoint_model="frozen-test",
                           backend="vllm", writer_cache=tmp_path)
    protocol = {"model":{"checkpoint":"pinned-test", "inference_seed":20261210}}
    args.writer_identity = endpoint.writer_identity(args, protocol)
    session = EndpointSession(args, protocol)
    try:
        writes = get_writes(args, ("minigrid","sha","private-only"), (trace,), frames, session)
        assert writes[0][0]["accepted"] and not writes[0][0]["hit"]
        assert get_writes(args, ("minigrid","sha","private-only"), (trace,), frames, None)[0][0]["hit"]
        action, metrics = request_actor(session.actor, trace, frames, advice(("RIGHT",), True))
        assert action == "RIGHT" and metrics["sent"]
        assert [body["max_tokens"] for body in received] == [1536,64]
    finally:
        session.close()
