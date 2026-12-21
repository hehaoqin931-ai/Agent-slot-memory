import asyncio
from dataclasses import asdict, replace
import json

import pytest

from langgraph_agent.inference import ScriptedTransport
from langgraph_agent.navigation_slot_eval import (
    ARMS, DEFAULT_MANIFEST, arm_config, build_manifest, episodes_for, load_manifest,
    run_arm, score_results, scripted_reply,
)
from langgraph_agent.runtime import AgentRuntime


def test_pinned_manifest_has_two_fixed_reachable_long_horizon_suites():
    pytest.importorskip('minigrid')
    manifest = load_manifest(DEFAULT_MANIFEST)
    assert manifest == build_manifest()
    for domain in ('minigrid', 'miniworld'):
        episodes = episodes_for(manifest, domain)
        assert len(episodes) == 100
        assert len({spec.options['layout_sha256'] for spec in episodes}) == 1
        assert {spec.max_steps for spec in episodes} == {384}
        assert min(e['distance'] for e in manifest['domains'][domain]['episodes']) > 8
    assert [arm_config(arm, 'http://stub').slot_episode_replay_passes for arm in ARMS] == [
        None, 16, None, 0, None, None, None, 0, 0, 2, 4, 6, 8, 10, 16, 32,
        512, 0, 0, 0, 0]


@pytest.mark.parametrize('arm', [
    'structured', 'slot_schema_episode', 'slot_schema_continual',
    'slot_schema_graph_only', 'slot_schema_graph_continual',
])
def test_schema_and_structured_arm_configs_validate(arm):
    arm_config(arm, 'http://stub').validate()


@pytest.mark.parametrize('arm,older_updates,replay', [
    ('structured', 0, 0), ('slot_episode', 0, 0),
    ('slot_continual_once', 1, 0), ('slot_continual_replay_4', 1, 4),
])
def test_miniworld_arm_schedule_in_graph(tmp_path, arm, older_updates, replay):
    from langgraph_agent.config import Episode

    def reply(request):
        if request.purpose == 'slot_writer' and request.metadata['batch_range'] == [0, 2]:
            return json.dumps({
                'entities': [{'ref': 'obs_1', 'kind': 'observation', 'label': 'Observation 1',
                              'evidence': ['obs:1']}],
                'facts': [{'subject': 'obs_1', 'predicate': 'landmark_1',
                           'value': 'Movement feedback reports moved.', 'evidence': ['action:0']}],
                'uncertainties': [], 'attention': [],
            })
        return scripted_reply(request)

    async def run():
        cfg = replace(arm_config(arm, 'http://stub'), memory_batch=2)
        runtime = AgentRuntime(cfg, tmp_path, ScriptedTransport(reply))
        try:
            return await runtime.run([Episode(eid, 'fake_miniworld', max_steps=3)
                                      for eid in ('first', 'second')])
        finally:
            await runtime.close()

    result = asyncio.run(run())
    assert result['successes'] == 2, result['results']
    first, second = result['results']
    first_slot, second_slot = first.get('slot_binding', {}), second.get('slot_binding', {})
    assert second_slot.get('inherited_optimizer_steps', 0) == older_updates
    assert first_slot.get('replay_passes', 0) == 0
    assert second_slot.get('replay_passes', 0) == replay
    if older_updates:
        assert first_slot['fresh_optimizer_steps'] == second_slot['fresh_optimizer_steps'] == 1
        assert second_slot['optimizer_steps'] == 1 + replay
        assert second_slot['cross_episode_replayed_edges'] == 3 * replay
        root = tmp_path / 'episodes' / 'second'
        events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
        fetch = next(e for e in events if e['kind'] == 'memory_fetch')
        assert fetch['step'] == 0 and fetch['ranking']['optimizer_steps'] == 1
        assert fetch['ranking']['phase_used']
        assert all(m['episode_id'] == 'first' for m in fetch['context']['historical_matches'])
        assert all(e['binding']['optimizer_steps'] == 0 for e in events if e['kind'] == 'slot_write')
    if arm == 'structured':
        first_dir = tmp_path / 'episodes' / 'first'
        summary = json.loads((first_dir / 'landmark_summary.json').read_text())
        assert summary['landmarks']['1'][0]['evidence'] == ['action:0']
        assert 'slot_binding' not in first
    if arm == 'slot_episode':
        assert first_slot['optimizer_steps'] == second_slot['optimizer_steps'] == 2


def test_native_minigrid_reaches_goal_and_continual_cli_archives_updates(tmp_path):
    pytest.importorskip('minigrid')
    from langgraph_agent.minigrid import MiniGridAdapter
    from vlm_minigrid.environment import shortest_actions

    manifest = load_manifest(DEFAULT_MANIFEST)
    first, second = episodes_for(manifest, 'minigrid', 2)
    adapter = MiniGridAdapter(first.options)
    try:
        for spec in (first, second):
            reset = adapter.reset(asdict(spec))
            assert reset['public']['frame'].shape == (224, 224, 3)
            assert set(reset['public']) == {'frame', 'task'}
            actions = shortest_actions(adapter.env, tuple(spec.options['goal']))
            assert len(actions) > 8
            for action in actions:
                step = adapter.step(('LEFT', 'RIGHT', 'FORWARD')[action])
            assert step['audit']['success'] and step['terminated']
    finally:
        adapter.close()

    report = asyncio.run(run_arm(manifest, 'minigrid', 'slot_continual_replay_2', tmp_path,
                                 'http://stub', scripted=True, limit=2))
    assert report['infra_errors'] == 0
    assert report['slot_binding']['trained_edges'] == 16
    assert report['slot_binding']['fresh_optimizer_steps'] == 2
    assert report['slot_binding']['replay_passes'] == 2
    assert (tmp_path / 'learning_curve.csv').is_file()


def test_infra_error_has_no_scientific_success_rate():
    spec = {'episodes': [{'episode_id': 'a', 'distance': 9}, {'episode_id': 'b', 'distance': 10}]}
    records = [{'episode_id': 'a', 'success': True, 'end_reason': 'success'},
               {'episode_id': 'b', 'success': False, 'end_reason': 'infra_error'}]
    metrics, rows = score_results(spec, records)
    assert metrics['success_rate'] is None and metrics['infra_errors'] == 1
    assert [row['cumulative_success_rate'] for row in rows] == [1.0, None]
