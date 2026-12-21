import json

import pytest
import torch

from langgraph_agent import memory_benchmark
from langgraph_agent.navigation_slot_eval import _geometry
from langgraph_agent.eval_diagnostics import _moves
from langgraph_agent.slot_binding import MemoryEdge, MemoryNode, SlotBank
from langgraph_agent.stitched_map import stitched_route
from langgraph_agent.stitched_navigation import build_stitched_manifest, load_stitched_manifest, stitched_episodes


@pytest.fixture(scope='module')
def manifest():
    pytest.importorskip('minigrid')
    return build_stitched_manifest(trials_per_domain=4)


def test_stitched_manifest_has_oriented_overlap_and_isolated_streams(tmp_path, manifest):
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    for domain in ('minigrid', 'miniworld'):
        assert load_stitched_manifest(path, domain) == manifest
        graph, _, _ = _geometry(domain, manifest['layout_seed'])
        for trial in manifest['domains'][domain]['trials']:
            paths = []
            for demo in ('demo_1', 'demo_2'):
                row = trial[demo]
                pose = (tuple(row['start']), row['heading'])
                visited = [pose]
                for action in row['actions']:
                    pose = _moves(graph, domain, pose)[action]
                    visited.append(pose)
                assert pose[0] == tuple(row['goal'])
                assert len(row['actions']) >= 6
                paths.append(visited)
            j = tuple(trial['junction'])
            assert {pose for pose in paths[0] if pose[0] == j} & set(paths[1])
            assert tuple(trial['query']['goal']) not in {cell for cell, _ in paths[0]}
            assert tuple(trial['query']['start']) not in {cell for cell, _ in paths[1]}
        specs, _ = stitched_episodes(manifest, domain)
        assert [ep.options['stitched_role'] for ep in specs[:3]] == ['demo1', 'demo2', 'query']
        assert len({ep.memory_stream for ep in specs[:3]}) == 1
        assert specs[0].memory_stream != specs[3].memory_stream


def _map_bank():
    bank = SlotBank(updates=1, replay_capacity=32, replay_samples=8)
    keys = [('d1', 0), ('d1', 1), ('d1', 2), ('d2', 0), ('d2', 1), ('d2', 2)]
    vectors = {}
    for key, i in zip(keys, (0, 1, 2, 3, 1, 4), strict=True):
        vectors[key] = torch.eye(512)[i]
    nodes = {key: MemoryNode(torch.cat((vec, vec, vec)), vec, '', [], vec,
                             feedback='target_beacon' if key == ('d2', 2) else '')
             for key, vec in vectors.items()}
    edges = [MemoryEdge(keys[i], 'FORWARD' if i != 4 else 'LEFT', keys[i + 1]) for i in (0, 1, 3, 4)]
    bank.add({key: nodes[key] for key in keys[:3]}, edges[:2])
    bank.consolidate(edges[:2], replay_passes=0)
    bank.add({key: nodes[key] for key in keys[3:]}, edges[2:])
    bank.consolidate(edges[2:], replay_passes=4)
    return bank


def test_stitched_shortest_path_and_phase_rejection(monkeypatch):
    bank = _map_bank()
    route, audit = stitched_route(bank, 'query', 0, [('d1', 0)], read_phase=False)
    assert route['actions'] == ['FORWARD', 'LEFT']
    assert route['stitched_via'] == [{'from': ['d1', 1], 'to': ['d2', 1]}]
    assert audit['planned_route_hops'] == 2 and audit['cross_episode_stitch_used']
    keys, rows, phases, observations = bank.index()
    aliased = torch.zeros_like(phases)
    aliased[rows['d2', 1]] = torch.pi
    monkeypatch.setattr(bank, 'index', lambda: (keys, rows, aliased, observations))
    rejected, audit = stitched_route(bank, 'query', 0, [('d1', 0)], read_phase=True)
    assert rejected is None and not audit['planned_route_found']


@pytest.mark.parametrize('arm', ['structured', 'slot_continual_replay_4'])
def test_stitched_scripted_smoke_keeps_demos_out_of_scoring(tmp_path, monkeypatch, manifest, arm):
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    out = tmp_path / 'run'
    monkeypatch.setattr('sys.argv', ['memory_benchmark', 'run', '--suite', 'minigrid',
                                    '--navigation', 'stitched', '--stitched-manifest', str(path),
                                    '--arm', arm, '--scripted', '--limit', '2', '--output', str(out)])
    assert memory_benchmark.main() == 0
    summary = json.loads((out / 'benchmark_summary.json').read_text())
    assert summary['infra_errors'] == 0
    assert summary['success']['n'] == summary['success']['scored'] == 2
    assert summary['demonstrations']['success_rate'] == 1
    assert summary['demonstrations']['n'] == 4
    query = out / 'episodes' / 'minigrid-stitched-001__query'
    records = [json.loads(line) for line in (query / 'events.jsonl').read_text().splitlines()]
    if arm == 'structured':
        fetch = next(event for event in records if event['kind'] == 'memory_fetch')
        demos = fetch['context']['demonstrations']
        assert len(demos) == 2
        assert 'target_beacon' in demos[1]['endpoint_feedback']
    else:
        assert summary['slot_binding']['cross_episode_replayed_edges'] > 0
        assert 'cross_episode_stitch_used' in next(
            event['ranking'] for event in records if event['kind'] == 'memory_fetch')
    assert summary['mean_spl'] == 0 and summary['median_path_ratio'] > 1
