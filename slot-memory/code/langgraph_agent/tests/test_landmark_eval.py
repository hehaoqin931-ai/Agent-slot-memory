"""CPU tests for the new benchmark. No network or model weights."""
import json

import numpy as np
import pytest
import torch

from langgraph_agent.landmark_eval.__main__ import SEEDS, main
from langgraph_agent.landmark_eval.memory import Evidence, Search
from langgraph_agent.landmark_eval.report import load
from langgraph_agent.landmark_eval.score import decisions, moves, rollout, probes
from langgraph_agent.landmark_eval.symbolic import dataset, run
from langgraph_agent.landmark_eval.vision import Vision, actor_rows, text_memory
from langgraph_agent.landmark_eval.world import (
    layout, marks, min_demos, observe, pose_path, queries, routes, support,
)


@pytest.mark.parametrize('seed', SEEDS)
def test_design(seed):
    g = layout(seed)
    assert len(g.edges) == 71
    assert 12 <= sum(len(n) >= 3 for n in g.adjacency.values()) <= 20
    assert len(routes(g, (0, 0))[0]) == 64
    assert len(set(g.edges)) == 71
    demos = support(g)
    pairs = queries(g, demos, 20)
    assert len({q.prefix[-1] for q in pairs}) >= 5
    assert len({(q.prefix[-1], q.left[-1], q.right[-1]) for q in pairs}) == 20
    l1 = marks(g, 'L1')
    assert len({m['id'] for m in l1.values()}) == 10
    assert len({m['id'] for m in marks(g, 'L2').values()}) == 64
    assert marks(g, 'L0') == {}
    for q in pairs:
        j, h = pose_path(q.prefix)[-1]
        assert observe(g, l1, q.prefix)[-1].exits == '0111'
        assert any(x != j and len(g.adjacency[x]) == 3 and l1[x] == l1[j] for x in g.cells)
        paths, first = routes(g, j)
        for name, path in [('LEFT', q.left), ('RIGHT', q.right)]:
            assert 3 <= len(path)-1 <= 8
            assert len(first[path[-1]]) == 1
            assert len(paths[path[-1]]) == len(path)
            assert not any(j in d and path[-1] in d for d in demos)
            assert min_demos(demos, path) >= 2
            plan = moves(path, h)
            assert plan[0] == name
            assert rollout(g, q, plan, path[-1]) == (True, len(path)-1, 'success')


def fixture(level='L1'):
    g = layout(SEEDS[0])
    d = support(g)
    pairs = queries(g, d, 2)
    m = marks(g, level)
    traces = [observe(g, m, x) for x in d]
    prefix = [observe(g, m, q.prefix) for q in pairs]
    return g, d, pairs, traces, prefix


def test_causality_and_replay():
    g, d, pairs, traces, prefix = fixture()
    data = Evidence(traces, prefix)
    other = Evidence(traces, prefix[::-1])
    assert torch.equal(data.rows, other.rows)
    assert all(e.source < data.n and e.target < data.n for b in data.batches for e in b)
    hashes = []
    for arm, model, events in data.arms(9, [0, 1, 4], 'resample', 'cpu'):
        if not model:
            continue
        before = model.state_digest()
        rows = list(decisions(g, d, pairs, Search(data, arm, model)))
        assert rows[0]['answer'] != rows[1]['answer']
        assert list(probes(d, pairs, data, model))
        assert before == model.state_digest()
        hashes.append(before)
    assert len(set(hashes)) == 4
    assert len(events) == 20
    assert events[-1]['selected'] != events[-2]['selected']
    again = [m.state_digest() for a, m, _ in other.arms(9, [0, 1, 4], 'resample', 'cpu') if m]
    assert again == hashes


def test_controlled_actor_and_writer(monkeypatch, tmp_path):
    from langgraph_agent.landmark_eval import vision
    log = []
    class Mock:
        def actor(self, request):
            prompt = request['messages'][0]['content'][-1]['text']
            assert not any(x in prompt for x in ('label_order', 'layout_sha256', 'seed', 'pair_id'))
            log.append(prompt)
            if 'Identify' in prompt:
                return {'text': 'blue_circle'}
            return {'text': 'LEFT' if 'branch: LEFT' in prompt else 'RIGHT'}
    monkeypatch.setattr(vision, 'at', lambda *a: np.zeros((8, 8, 3), dtype=np.uint8))
    client = Vision(None, Mock(), tmp_path, ['fake'])
    assert client.write((0, 0), 1, 'gold_star') == 'blue_circle'
    assert not client.writes[(0, 0), 1]['correct']
    assert client.write((1, 1), 1, 'blue_circle') == 'blue_circle'
    assert len(log) == 1
    g, d, pairs, traces, prefix = fixture('L2')
    model = Search(Evidence(traces, prefix), 'graph', None)
    rows = list(decisions(g, d, pairs, model))
    assert all(r['success'] for r in rows)
    for arm, score in [('none', 2), ('oracle', 4), ('wrong', 0), ('text', 2), ('rag', 2)]:
        records = list(actor_rows(client, d, traces, prefix, pairs, rows, [arm]))
        assert sum(r['correct'] for r in records) == score
        assert (records[0]['key'] == records[1]['key']) == (arm == 'none')
    assert 'SUN' not in text_memory(traces[:1], prefix[0], [], [])


def test_symbolic():
    train, held = dataset(100)
    assert len(train) == 192 and len(held) == 64
    assert len({s for s, _, _ in train}) == 64
    assert not {(s, a) for s, a, _ in train} & {(s, a) for s, a, _ in held}
    assert not {(s, t) for s, _, t in train} & {(t, s) for s, _, t in held}
    for r in run(100, [0, 4], 'fixed', 'cpu'):
        assert r['factorized'] == 1 and r['exact_lookup'] == int(r['split'] == 'seen')


def test_resume_and_corruption(tmp_path):
    args = ['maze', '--seeds', '41001', '--pairs', '2', '--levels', 'L2',
            '--out', str(tmp_path), '--updates', '0', '1']
    main(args)
    out = tmp_path/'41001_L2'/'16.json'
    first = out.stat().st_mtime_ns
    assert len(load(out)['decisions']) == 20
    main(args)
    assert out.stat().st_mtime_ns == first
    with pytest.raises(ValueError, match='configuration'):
        main(args+['--sampler', 'fixed'])
    obj = json.loads(out.read_text())
    obj['data']['n'] = 2
    out.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match='corrupted'):
        main(args)
