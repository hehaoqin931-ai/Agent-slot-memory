import pytest

from langgraph_agent.landmark_eval.public import View
from langgraph_agent.landmark_eval.validation.registration import (
    integrate, register, RegisteredMap, fits, best
)
from langgraph_agent.landmark_eval.validation.audit import paired
from langgraph_agent.landmark_eval.validation.pilot import public
from langgraph_agent.landmark_eval.world import layout, queries, support
from langgraph_agent.landmark_eval.score import annotations, rollout


def test_partial_rotation_and_ambiguity():
    trace = (View('a','1000',''), View('b','0110','FORWARD'), View('c','0010','RIGHT'))
    patch = integrate(trace)
    for k in range(4):
        moved = patch.transform(k,(3,-4))
        n, reconstructed = best(fits(patch,moved))
        assert n == 3 and reconstructed == patch
    assert best([(3,1),(3,2)]) is None
    assert best(fits(patch,integrate(trace[:1]))) is None
    assert len(register([trace,trace])) == 1
    wrong = trace[:2]+(trace[2]._replace(cue='other'),)
    assert best(fits(patch,integrate(wrong))) is None


def test_reject_invalid_or_inconsistent_motion():
    trace = (View('a','1000',''), View('b','0010','FORWARD'))
    with pytest.raises(ValueError):
        integrate(trace+(View('a','1111','FORWARD'),))
    assert integrate(trace+(View('c','0010','BACK'),)) is None
    assert RegisteredMap([], [trace]).route(0,{0}) == ()


def test_pairing_requires_same_seeds():
    with pytest.raises(ValueError):
        paired({1:1}, {2:1})
    assert paired({1:1,2:0},{1:0,2:1})['delta']==0


@pytest.mark.parametrize('level',['L1','L2'])
def test_only_observed_edges_and_renaming(level):
    g = layout(41001)
    demos = support(g)
    ps = queries(g,demos,20)
    traces, prefixes = public(g,level,demos,ps,0.)
    _,tags = annotations(demos)
    reg = RegisteredMap(traces, prefixes)
    def rename(rows):
        return [tuple(v._replace(cue='new_'+v.cue) for v in row) for row in rows]
    other = RegisteredMap(rename(traces), rename(prefixes))
    for i,q in enumerate(ps):
        assert not reg.route(i,set())
        for ref in (q.left,q.right):
            ids = set(tags[ref[-1]])
            route = reg.route(i, ids)
            assert route == other.route(i, ids)
            assert rollout(g,q,route,ref[-1])[0]
    for group in reg.groups:
        assert group.edges == {(b,a) for a,b in group.edges}
        offset, expected = 0, set()
        for t in traces:
            if offset in group.visits:
                cells = [group.visits[offset+i][0] for i in range(len(t))]
                expected.update(zip(cells,cells[1:]))
            offset += len(t)
        assert group.edges == expected | {(b,a) for a,b in expected}


def test_soft_alignment_ignores_color_conflicts_and_uses_tags_only_for_search():
    from langgraph_agent.landmark_eval.validation.controls.robust import RobustMap
    g = layout(41001)
    demos = support(g)
    ps = queries(g, demos, 20)
    for noise in (0.,.05):
        t,q = public(g,'L1',demos,ps,noise)
        baseline = RobustMap(t, q, use_markers=False)
        soft = RobustMap(t, q)
        tag_ids = set(annotations(demos)[1][ps[0].left[-1]])
        if not noise:
            clean = baseline.route(0,tag_ids)
            assert rollout(g,ps[0],soft.route(0,tag_ids),ps[0].left[-1])[0]
        else:
            assert baseline.route(0,tag_ids)==clean
        assert not soft.route(0,set())


def test_history_pair_identifiability_and_noise_isolation():
    from langgraph_agent.landmark_eval.validation.tunnel.preflight import generate, Counts
    evidence, cases = generate(71001)
    noisy, other = generate(71001,error=.2)
    assert cases==other and evidence!=noisy
    model = Counts(evidence)
    for (x,y),(u,v) in cases:
        assert x.suffix()==u.suffix() and x.moves==u.moves and x.anchor!=u.anchor
        assert model.decide(x)==y and model.decide(u)==v and y!=v


def test_tunnel_phase_scoring_is_frozen_and_paired():
    from langgraph_agent.landmark_eval.validation.tunnel.phase import fit,compare
    from langgraph_agent.landmark_eval.validation.tunnel.preflight import generate
    evidence, cases = generate(71001)
    _,model,rows = next(fit(71001,evidence,'matrix'))
    before = model.state_digest()
    scores = list(compare(model,rows,cases,evidence))
    assert len(scores)==12 and model.state_digest()==before
    assert all(0<=r['both']<=r['correct']<=1 for r in scores)
