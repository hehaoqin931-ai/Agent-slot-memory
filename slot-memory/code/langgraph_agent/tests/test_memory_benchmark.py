import asyncio
from dataclasses import asdict
import json
import sys
from types import ModuleType

import pytest

from langgraph_agent.inference import ScriptedTransport
from langgraph_agent.memory_benchmark import _smoke_reply
from langgraph_agent.memory_decision import build_episodes
from langgraph_agent.navigation_slot_eval import DEFAULT_MANIFEST, arm_config, episodes_for, load_manifest
from langgraph_agent.runtime import AgentRuntime


def test_color_probe_reports_held_out_and_matched_step_control():
    from langgraph_agent.color_animal_probe import run_probe

    past = run_probe(11, 4, 4)[-1]
    fresh = run_probe(11, 4, 4, repeat_fresh=True)[-1]
    assert past['optimizer_steps'] == fresh['optimizer_steps'] == 16
    assert past['split']['held_edge']['n'] > 0
    assert past['split']['held_target']['n'] > 0
    assert past['split']['held_edge']['exact_lookup_hits'] == 0
    assert past['split']['held_target']['exact_lookup_hits'] == 0


def test_miniworld_return_demonstrations_follow_the_pinned_topology():
    import math
    from langgraph_agent.return_navigation import room_actions
    from vlm_miniworld_lora_ppo.config import EnvConfig
    from vlm_miniworld_lora_ppo.junction_env import next_cell
    from vlm_miniworld_lora_ppo.maze import MazeGeometry

    manifest = load_manifest(DEFAULT_MANIFEST, domains=('miniworld',))
    for spec in episodes_for(manifest, 'miniworld'):
        cfg = EnvConfig(**spec.options['env_config'])
        geometry = MazeGeometry(cfg)
        cell, heading = tuple(spec.options['start']), spec.options['heading']
        forward = 0
        for action in room_actions(geometry, spec.options):
            if action == 'FORWARD':
                target = next_cell(cell, heading)
                assert target in geometry.adjacency[cell]
                cell = target
                forward += 1
            else:
                heading += math.pi / 2 if action == 'LEFT' else -math.pi / 2
        assert cell == tuple(spec.options['goal'])
        assert forward == geometry.bfs_distance(tuple(spec.options['start']), cell) > 8


def test_parallel_continual_streams_keep_order_and_isolate_knowledge(tmp_path):
    specs = build_episodes(streams=2, repetitions=2, seed=3)

    async def run():
        cfg = arm_config('slot_continual_replay_4', 'http://stub')
        cfg.environment_workers = 4
        cfg.action_mode = 'admissible_exact'
        transport = ScriptedTransport(_smoke_reply, delay_s=0.02)
        agent = AgentRuntime(cfg, tmp_path, transport)
        try:
            return await agent.run(specs)
        finally:
            await agent.close()

    report = asyncio.run(run())
    assert report['infra_errors'] == 0
    assert report['environment_workers'] == 4
    assert report['inference']['peak_inflight'] > 1
    assert report['inference']['purposes']['actor'] == len(specs)
    assert report['slot_binding']['fresh_optimizer_steps'] == len(specs)
    assert report['slot_binding']['replay_passes'] == 16
    by_id = {spec.episode_id: spec for spec in specs}
    for i, row in enumerate(report['results']):
        spec = specs[i]
        assert row['episode_id'] == spec.episode_id and row['step'] == spec.max_steps
        prior = int(i >= 4)
        assert row['slot_binding']['inherited_optimizer_steps'] == prior
        events = (tmp_path / 'episodes' / row['episode_id'] / 'events.jsonl').read_text().splitlines()
        reads = [event for line in events if (event := json.loads(line))['kind'] == 'memory_fetch']
        assert len(reads) == 1
        for match in reads[0]['context']['historical_matches']:
            assert by_id[match['episode_id']].memory_stream == spec.memory_stream
        actor = next(event for line in events if (event := json.loads(line))['kind'] == 'request'
                     and event['purpose'] == 'actor')
        assert 'Available commands:' in str(actor['messages'])


def test_minigrid_return_learns_from_actual_outbound_actions():
    pytest.importorskip('minigrid')
    from langgraph_agent.environments import create_adapter
    from vlm_minigrid.environment import shortest_actions

    spec = episodes_for(load_manifest(DEFAULT_MANIFEST, domains=('minigrid',)), 'minigrid', 1)[0]
    spec.options['navigation_protocol'] = 'return'
    env = create_adapter('minigrid', spec.options)
    try:
        packet = env.reset(asdict(spec))
        actions = 0
        while action := packet['public'].get('forced_action'):
            packet = env.step(action)
            actions += 1
        assert actions > 8
        assert packet['public']['navigation_phase'] == 'return'
        assert not packet['terminated'] and not packet['audit']['success']
        assert tuple(env.adapter.env.agent_pos) == tuple(spec.options['goal'])
        for code in shortest_actions(env.adapter.env, tuple(spec.options['start'])):
            packet = env.step(('LEFT', 'RIGHT', 'FORWARD')[code])
        assert packet['terminated'] and packet['audit']['success']
    finally:
        env.close()


def test_alfworld_pin_and_unbatch_native_api(tmp_path, monkeypatch):
    from text_agent.contracts import EpisodeSpec
    from text_agent.envs.alfworld_env import AlfWorldAdapter

    game = tmp_path / 'game.tw-pddl'
    game.write_text('test placeholder')
    config = tmp_path / 'alfworld.yaml'
    config.write_text('env:\n  type: AlfredTWEnv\n')

    class Gym:
        def reset(self):
            return ['Your task is to put an object away.'], {'extra.gamefile': [str(game)],
                                                            'admissible_commands': [['look']]}

        def step(self, commands):
            assert commands == ['look']
            return ['Nothing new.'], [0], [False], {'won': [False], 'admissible_commands': [['look']]}

    class Backend:
        game_files = ['other', str(game)]

        def init_env(self, batch_size):
            assert self.game_files == [str(game)] and batch_size == 1
            return Gym()

    module = ModuleType('alfworld.agents.environment')
    module.get_environment = lambda kind: lambda cfg, train_eval: Backend()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr('text_agent.envs.alfworld_env.alfworld_available', lambda: True)
    env = AlfWorldAdapter(str(config), 'eval_out_of_distribution')
    obs = env.reset(EpisodeSpec('test', 'alfworld', '', 0, 'dev', metadata={'game_files': [str(game)]}))
    assert obs.admissible_commands == ['look']
    assert env.step('look').success is False
    env.close()
