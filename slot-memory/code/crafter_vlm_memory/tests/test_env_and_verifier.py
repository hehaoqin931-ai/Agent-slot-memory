"""Phase 1 acceptance tests: verifier, env wrapper, policy, mock closed loop."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from crafter_vlm_memory.agent.orchestrator import AgentOrchestrator
from crafter_vlm_memory.core.config import load_config, package_config_dir
from crafter_vlm_memory.core.schemas import (
    CRAFTER_ACTIONS,
    ActionDecision,
    RecallResult,
    StepObservation,
)
from crafter_vlm_memory.core.verifier import GroundTruthVerifier, deterministic_importance
from crafter_vlm_memory.env.crafter_wrapper import CrafterEnvWrapper, crafter_score
from crafter_vlm_memory.env.fake_adapter import FakeCrafterAdapter, fake_adapter_factory
from crafter_vlm_memory.memory.embedder import Embedder
from crafter_vlm_memory.memory.factory import create_memory_backend
from crafter_vlm_memory.scripts.run_experiment import build_orchestrator, run_config
from crafter_vlm_memory.vlm.client import MockVLMClient
from crafter_vlm_memory.vlm.policy import VLMPolicy
from memory_helpers import (
    BASE_ACHIEVEMENTS,
    BASE_STATS,
    blocked_move_feedback,
    collect_wood_feedback,
    craft_pickaxe_feedback,
    damage_feedback,
    make_decision,
    make_feedback,
    make_obs,
)

VERIFIER = GroundTruthVerifier()


def test_move_blocked_and_success():
    blocked = blocked_move_feedback(step_id=1, action='move_left')
    assert blocked.pos_changed is False
    assert blocked.action_effective is False
    assert 'Blocked moving left at (32, 32)' in blocked.verified_event_summary

    moved = make_feedback(
        'move_right', prev_pos=(32, 32), next_pos=(33, 32),
        prev_inv={}, next_inv={}, prev_ach=BASE_ACHIEVEMENTS, next_ach=BASE_ACHIEVEMENTS,
        step_id=1,
    )
    assert moved.pos_changed is True
    assert moved.action_effective is True
    assert 'Moved right' in moved.verified_event_summary


def test_do_collect_success_and_failure():
    collected = collect_wood_feedback(step_id=1)
    assert collected.action_effective is True
    assert collected.inventory_delta == {'wood': 1}
    assert collected.new_achievements == ['collect_wood']
    assert 'Collected' in collected.verified_event_summary

    failed = make_feedback(
        'do', prev_pos=(32, 32), next_pos=(32, 32),
        prev_inv={'wood': 0}, next_inv={'wood': 0},
        prev_ach=BASE_ACHIEVEMENTS, next_ach=BASE_ACHIEVEMENTS, step_id=1,
    )
    assert failed.action_effective is False
    assert 'Failed do' in failed.verified_event_summary


def test_craft_success_and_failure():
    success = craft_pickaxe_feedback(step_id=1)
    assert success.action_effective is True
    assert success.inventory_delta.get('wood_pickaxe') == 1
    assert 'Crafted wood_pickaxe' in success.verified_event_summary

    failed = make_feedback(
        'make_wood_pickaxe', prev_pos=(32, 32), next_pos=(32, 32),
        prev_inv={'wood': 0}, next_inv={'wood': 0},
        prev_ach=BASE_ACHIEVEMENTS, next_ach=BASE_ACHIEVEMENTS, step_id=1,
    )
    assert failed.action_effective is False
    assert 'Failed make_wood_pickaxe' in failed.verified_event_summary


def test_place_success_and_failure():
    ach_next = dict(BASE_ACHIEVEMENTS)
    ach_next['place_table'] = 1
    placed = make_feedback(
        'place_table', prev_pos=(32, 32), next_pos=(32, 32),
        prev_inv={'wood': 2}, next_inv={'wood': 0},
        prev_ach=BASE_ACHIEVEMENTS, next_ach=ach_next, step_id=1,
    )
    assert placed.action_effective is True
    assert 'Placed table' in placed.verified_event_summary

    failed = make_feedback(
        'place_table', prev_pos=(32, 32), next_pos=(32, 32),
        prev_inv={'wood': 0}, next_inv={'wood': 0},
        prev_ach=BASE_ACHIEVEMENTS, next_ach=BASE_ACHIEVEMENTS, step_id=1,
    )
    assert failed.action_effective is False
    assert 'Failed place_table' in failed.verified_event_summary


def test_health_damage_and_death_importance():
    damaged = damage_feedback(step_id=1)
    assert damaged.stats_delta == {'health': -2}
    assert 'Took damage' in damaged.verified_event_summary
    assert deterministic_importance(damaged) == 8.0

    dead_stats = dict(BASE_STATS)
    dead_stats['health'] = 0
    dead = make_feedback(
        'noop', prev_pos=(32, 32), next_pos=(32, 32),
        prev_stats=BASE_STATS, next_stats=dead_stats,
        prev_inv={}, next_inv={}, prev_ach=BASE_ACHIEVEMENTS,
        next_ach=BASE_ACHIEVEMENTS, step_id=10, done=True,
    )
    assert deterministic_importance(dead) == 10.0
    achievement = collect_wood_feedback(step_id=1)
    assert deterministic_importance(achievement) == 10.0
    failed_craft = make_feedback(
        'make_wood_pickaxe', prev_inv={'wood': 0}, next_inv={'wood': 0},
        prev_ach=BASE_ACHIEVEMENTS, next_ach=BASE_ACHIEVEMENTS, step_id=1,
    )
    assert deterministic_importance(failed_craft) == 7.0


def test_crafter_wrapper_fake_adapter_images_and_trajectory(tmp_path):
    wrapper = CrafterEnvWrapper(max_steps=3, image_size=256, trajectory_dir=tmp_path / 'traj',
                                adapter_factory=fake_adapter_factory)
    obs = wrapper.reset(episode_id=0, seed=42)
    assert isinstance(obs, StepObservation)
    assert obs.stats == {'health': 9, 'food': 9, 'drink': 9, 'energy': 9}
    assert obs.inventory == {}
    assert obs.player_pos == (32, 32)
    assert obs.hud_summary.startswith('Pos: (32, 32)')
    raw = base64.b64decode(obs.image_b64)
    image = Image.open(io.BytesIO(raw))
    assert image.size == (256, 256) and image.format == 'PNG'
    assert acount_achievements(obs) == 22

    obs1, reward1, done1, info1 = wrapper.step(CRAFTER_ACTIONS.index('move_right'))
    assert obs1.player_pos == (33, 32)
    assert obs1.facing == (1, 0)
    assert done1 is False and info1['action_name'] == 'move_right'
    wrapper.record_action_effective(False)
    obs2, _r2, _d2, _i2 = wrapper.step(CRAFTER_ACTIONS.index('do'))
    assert obs2.step_id == 2
    wrapper.step(CRAFTER_ACTIONS.index('noop'))
    metrics = wrapper.get_episode_metrics()
    assert metrics['survival_steps'] == 3
    assert metrics['invalid_actions'] == 1
    assert metrics['crafter_score'] >= 0.0
    lines = (tmp_path / 'traj' / 'episode_0.jsonl').read_text().splitlines()
    records = [json.loads(line) for line in lines]
    assert records[0]['kind'] == 'reset'
    assert records[1]['action'] == 'move_right'
    assert len(records) == 4
    wrapper.close()


def acount_achievements(obs: StepObservation) -> int:
    return len(obs.achievements)


def test_crafter_score_formula():
    achievements = {name: 0 for name in BASE_ACHIEVEMENTS}
    achievements['collect_wood'] = 1
    score = crafter_score(achievements)
    assert score == pytest.approx((2.0 ** (1.0 / 22.0)) - 1.0)


class StubClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, messages, max_tokens=None, temperature=None, json_mode=False):
        self.calls += 1
        content = self.responses.pop(0) if self.responses else 'not json'
        return {'content': content, 'prompt_tokens': 10, 'completion_tokens': 5,
                'latency_ms': 1.0}


def test_policy_retry_then_success_and_fallback():
    good = json.dumps({
        'memory_check': 'none', 'precondition_check': 'ok',
        'current_subgoal': 'collect wood', 'reasoning': 'r', 'action_name': 'move_right',
    })
    obs = make_obs()
    empty = RecallResult(items=[], formatted_prompt_block='', token_estimate=0,
                         recall_latency_ms=0.0)
    client = StubClient(['not json', good])
    policy = VLMPolicy(client, {'max_retries': 2, 'temperature': 0.2, 'max_tokens': 100})
    decision = policy.decide(obs, empty, 'gather wood')
    assert decision.action_name == 'move_right'
    assert decision.action_id == CRAFTER_ACTIONS.index('move_right')
    assert decision.parse_error is False
    assert client.calls == 2

    client_bad = StubClient(['garbage', '{"action_name": "fly"}', 'still bad'])
    policy_bad = VLMPolicy(client_bad, {'max_retries': 2})
    fallback = policy_bad.decide(obs, empty, 'gather wood')
    assert fallback.action_name == 'noop'
    assert fallback.parse_error is True
    assert client_bad.calls == 3

    class FlakyClient:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, max_tokens=None, temperature=None, json_mode=False):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError('temporary vllm failure')
            return {'content': good, 'prompt_tokens': 10, 'completion_tokens': 5,
                    'latency_ms': 1.0}

    flaky = FlakyClient()
    recovered = VLMPolicy(flaky, {'max_retries': 2}).decide(obs, empty, 'gather wood')
    assert recovered.action_name == 'move_right'
    assert recovered.parse_error is False
    assert flaky.calls == 2


def test_mock_decision_injects_recall_block():
    client = MockVLMClient()
    previous = len(client.calls)
    obs = make_obs()
    from crafter_vlm_memory.core.schemas import MemoryCategory, MemoryItem, MemoryScope

    item = MemoryItem(
        memory_id='mem_1', content='Avoid moving left at (32, 32)',
        category=MemoryCategory.FAILURE_LESSON, scope=MemoryScope.SEMANTIC,
        episode_id=0, step_id=1,
    )
    from crafter_vlm_memory.vlm.prompts import format_memory_block

    block, kept, tokens = format_memory_block([item], [], 600)
    assert '[AVOID / LESSONS]' in block and kept == [item] and tokens > 0
    recall = RecallResult(items=kept, formatted_prompt_block=block,
                          token_estimate=tokens, recall_latency_ms=0.0)
    policy = VLMPolicy(client)
    decision = policy.decide(obs, recall, 'collect wood')
    assert decision.action_name in CRAFTER_ACTIONS
    assert decision.parse_error is False
    text = json.dumps(client.calls[-1]['messages'])
    assert '<RETRIEVED_MEMORY>' in text
    assert 'Avoid moving left at (32, 32)' in text
    assert 'memory_check' in text
    assert len(client.calls) > previous


def test_mock_vlm_two_episodes_none_and_incontext_rag(tmp_path):
    base = package_config_dir() / 'base.yaml'
    config = load_config(base, None, {
        'experiment': {'num_episodes': 2, 'max_steps_per_episode': 50,
                       'seeds': [42, 43], 'cross_episode_memory': True},
        'memory': {'backend': 'none', 'embedder_backend': 'hashing'},
    })
    out = tmp_path / 'none_run'
    report = run_config(config, out, mock=True, fake_env=True, run_name='none')
    assert report['episodes'] == 2
    assert report['parse_errors_total'] == 0
    assert all(row['steps'] == 50 for row in report['rows'])
    assert (out / 'results.json').exists()
    assert (out / 'trajectories' / 'episode_0.jsonl').exists()
    assert (out / 'trajectories' / 'episode_1.jsonl').exists()
    assert (out / 'episodes' / 'episode_0.jsonl').exists()
    assert (out / 'memory' / 'memory_snapshot_ep0.json').exists()
    assert (out / 'comparison.md').exists()
    for episode_id in (0, 1):
        records = [json.loads(line) for line in
                   (out / 'trajectories' / f'episode_{episode_id}.jsonl').read_text().splitlines()]
        assert len(records) == 51  # reset + 50 steps

    rag_config = load_config(base, package_config_dir() / 'memory' / 'incontext_rag.yaml', {
        'experiment': {'num_episodes': 1, 'max_steps_per_episode': 50, 'seeds': [42]},
        'memory': {'embedder_backend': 'hashing'},
    })
    rag_out = tmp_path / 'rag_run'
    rag_report = run_config(rag_config, rag_out, mock=True, fake_env=True, run_name='rag')
    assert rag_report['episodes'] == 1
    assert rag_report['parse_errors_total'] == 0
    assert rag_report['rows'][0]['steps'] == 50
    snapshot = json.loads((rag_out / 'memory' / 'memory_snapshot_ep0.json').read_text())
    assert snapshot['backend'] == 'incontext_rag'


def test_config_env_expansion():
    import os

    os.environ['VLM_TEST_URL'] = 'http://example.invalid/v1'
    base = package_config_dir() / 'base.yaml'
    config = load_config(base)
    assert config['vlm']['base_url'] == os.environ.get('VLM_BASE_URL', '')
    os.environ.pop('VLM_TEST_URL', None)


def test_real_crafter_wrapper_when_available(tmp_path):
    pytest.importorskip('crafter')
    wrapper = CrafterEnvWrapper(max_steps=3, trajectory_dir=tmp_path / 'traj')
    obs = wrapper.reset(episode_id=0, seed=100)
    assert obs.stats['health'] == 9
    assert abs(obs.player_pos[0]) <= 64 and abs(obs.player_pos[1]) <= 64
    obs2, reward, done, info = wrapper.step(CRAFTER_ACTIONS.index('move_right'))
    assert obs2.step_id == 1
    assert isinstance(reward, float)
    assert done is False
    wrapper.close()
