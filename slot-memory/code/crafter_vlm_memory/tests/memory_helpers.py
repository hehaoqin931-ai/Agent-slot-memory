"""Shared fixture builders for memory backend contract tests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from crafter_vlm_memory.core.schemas import (
    CRAFTER_ACTIONS,
    ActionDecision,
    StepFeedback,
    StepObservation,
)
from crafter_vlm_memory.core.verifier import GroundTruthVerifier

VERIFIER = GroundTruthVerifier()
BASE_STATS = {'health': 9, 'food': 9, 'drink': 9, 'energy': 9}
BASE_ACHIEVEMENTS = {
    'collect_coal': 0, 'collect_diamond': 0, 'collect_drink': 0, 'collect_iron': 0,
    'collect_sapling': 0, 'collect_stone': 0, 'collect_wood': 0,
    'defeat_skeleton': 0, 'defeat_zombie': 0, 'eat_cow': 0, 'eat_plant': 0,
    'make_iron_pickaxe': 0, 'make_iron_sword': 0, 'make_stone_pickaxe': 0,
    'make_stone_sword': 0, 'make_wood_pickaxe': 0, 'make_wood_sword': 0,
    'place_furnace': 0, 'place_plant': 0, 'place_stone': 0, 'place_table': 0,
    'wake_up': 0,
}


def make_obs(
    pos=(32, 32),
    stats: Optional[Dict[str, int]] = None,
    inventory: Optional[Dict[str, int]] = None,
    achievements: Optional[Dict[str, int]] = None,
    step_id: int = 0,
    episode_id: int = 0,
    facing=(0, 1),
) -> StepObservation:
    return StepObservation(
        episode_id=episode_id,
        step_id=step_id,
        image_b64='',
        player_pos=tuple(pos),
        facing=tuple(facing),
        stats=dict(BASE_STATS if stats is None else stats),
        inventory=dict(inventory or {}),
        achievements=dict(BASE_ACHIEVEMENTS if achievements is None else achievements),
        hud_summary='',
    )


def make_decision(action: str, subgoal: str = 'Collect wood') -> ActionDecision:
    return ActionDecision(
        action_name=action,
        action_id=CRAFTER_ACTIONS.index(action),
        current_subgoal=subgoal,
        memory_check='none',
        precondition_check='ok',
        reasoning='test',
        raw_response='{}',
    )


def make_feedback(
    action: str,
    *,
    prev_pos=(32, 32),
    next_pos=None,
    prev_stats: Optional[Dict[str, int]] = None,
    next_stats: Optional[Dict[str, int]] = None,
    prev_inv: Optional[Dict[str, int]] = None,
    next_inv: Optional[Dict[str, int]] = None,
    prev_ach: Optional[Dict[str, int]] = None,
    next_ach: Optional[Dict[str, int]] = None,
    step_id: int = 1,
    episode_id: int = 0,
    reward: float = 0.0,
    done: bool = False,
    subgoal: str = 'Collect wood',
) -> StepFeedback:
    prev_obs = make_obs(prev_pos, prev_stats, prev_inv, prev_ach, step_id - 1, episode_id)
    next_obs = make_obs(next_pos if next_pos is not None else prev_pos,
                        next_stats, next_inv, next_ach, step_id, episode_id)
    return VERIFIER.verify(prev_obs, make_decision(action, subgoal), next_obs, reward, done)


def collect_wood_feedback(step_id: int = 1, pos=(32, 32), episode_id: int = 0) -> StepFeedback:
    prev_ach = dict(BASE_ACHIEVEMENTS)
    next_ach = dict(BASE_ACHIEVEMENTS)
    next_ach['collect_wood'] = 1
    return make_feedback(
        'do', prev_pos=pos, next_pos=pos,
        prev_inv={'wood': 0}, next_inv={'wood': 1},
        prev_ach=prev_ach, next_ach=next_ach,
        step_id=step_id, episode_id=episode_id, reward=1.0,
    )


def craft_pickaxe_feedback(step_id: int = 2, pos=(32, 32), episode_id: int = 0) -> StepFeedback:
    prev_inv = {'wood': 1, 'wood_pickaxe': 0}
    next_inv = {'wood': 0, 'wood_pickaxe': 1}
    prev_ach = dict(BASE_ACHIEVEMENTS)
    next_ach = dict(BASE_ACHIEVEMENTS)
    next_ach['make_wood_pickaxe'] = 1
    return make_feedback(
        'make_wood_pickaxe', prev_pos=pos, next_pos=pos,
        prev_inv=prev_inv, next_inv=next_inv,
        prev_ach=prev_ach, next_ach=next_ach,
        step_id=step_id, episode_id=episode_id, reward=1.0,
    )


def blocked_move_feedback(step_id: int = 1, pos=(32, 32), action='move_left',
                          episode_id: int = 0) -> StepFeedback:
    return make_feedback(
        action, prev_pos=pos, next_pos=pos,
        prev_inv={'wood': 0}, next_inv={'wood': 0},
        prev_ach=dict(BASE_ACHIEVEMENTS), next_ach=dict(BASE_ACHIEVEMENTS),
        step_id=step_id, episode_id=episode_id,
    )


def damage_feedback(step_id: int = 1, pos=(32, 32), episode_id: int = 0) -> StepFeedback:
    prev_stats = dict(BASE_STATS)
    next_stats = dict(BASE_STATS)
    next_stats['health'] = 7
    return make_feedback(
        'do', prev_pos=pos, next_pos=pos,
        prev_stats=prev_stats, next_stats=next_stats,
        prev_inv={'wood': 0}, next_inv={'wood': 0},
        prev_ach=dict(BASE_ACHIEVEMENTS), next_ach=dict(BASE_ACHIEVEMENTS),
        step_id=step_id, episode_id=episode_id,
    )


def make_trajectory(length: int = 50, episode_id: int = 0) -> List[StepFeedback]:
    trajectory: List[StepFeedback] = []
    pos_x = 32
    wood = 0
    tools = 0
    for step in range(1, length + 1):
        bucket = step % 10
        if bucket == 1:
            nxt = (pos_x + 1, 32)
            fb = make_feedback('move_right', prev_pos=(pos_x, 32), next_pos=nxt,
                               prev_inv={'wood': wood, 'wood_pickaxe': tools},
                               next_inv={'wood': wood, 'wood_pickaxe': tools},
                               prev_ach=dict(BASE_ACHIEVEMENTS),
                               next_ach=dict(BASE_ACHIEVEMENTS),
                               step_id=step, episode_id=episode_id)
            pos_x += 1
        elif bucket == 2:
            fb = blocked_move_feedback(step, (pos_x, 32), 'move_up', episode_id)
        elif bucket == 3:
            wood += 1
            ach = dict(BASE_ACHIEVEMENTS)
            ach['collect_wood'] = 1
            fb = make_feedback('do', prev_pos=(pos_x, 32), next_pos=(pos_x, 32),
                               prev_inv={'wood': wood - 1, 'wood_pickaxe': tools},
                               next_inv={'wood': wood, 'wood_pickaxe': tools},
                               prev_ach=dict(BASE_ACHIEVEMENTS), next_ach=ach,
                               step_id=step, episode_id=episode_id, reward=1.0)
        elif bucket == 4:
            fb = damage_feedback(step, (pos_x, 32), episode_id)
        elif bucket == 5 and wood >= 1:
            wood -= 1
            tools += 1
            ach = dict(BASE_ACHIEVEMENTS)
            ach['make_wood_pickaxe'] = 1
            fb = make_feedback('make_wood_pickaxe', prev_pos=(pos_x, 32),
                               next_pos=(pos_x, 32),
                               prev_inv={'wood': wood + 1, 'wood_pickaxe': tools - 1},
                               next_inv={'wood': wood, 'wood_pickaxe': tools},
                               prev_ach=dict(BASE_ACHIEVEMENTS), next_ach=ach,
                               step_id=step, episode_id=episode_id, reward=1.0)
        elif bucket == 6:
            fb = make_feedback('make_stone_pickaxe', prev_pos=(pos_x, 32),
                               next_pos=(pos_x, 32),
                               prev_inv={'wood': wood, 'wood_pickaxe': tools},
                               next_inv={'wood': wood, 'wood_pickaxe': tools},
                               prev_ach=dict(BASE_ACHIEVEMENTS),
                               next_ach=dict(BASE_ACHIEVEMENTS),
                               step_id=step, episode_id=episode_id)
        elif bucket == 7:
            fb = make_feedback('move_down', prev_pos=(pos_x, 32),
                               next_pos=(pos_x, 33),
                               prev_inv={'wood': wood, 'wood_pickaxe': tools},
                               next_inv={'wood': wood, 'wood_pickaxe': tools},
                               prev_ach=dict(BASE_ACHIEVEMENTS),
                               next_ach=dict(BASE_ACHIEVEMENTS),
                               step_id=step, episode_id=episode_id)
        else:
            fb = make_feedback('noop', prev_pos=(pos_x, 32), next_pos=(pos_x, 32),
                               prev_inv={'wood': wood, 'wood_pickaxe': tools},
                               next_inv={'wood': wood, 'wood_pickaxe': tools},
                               prev_ach=dict(BASE_ACHIEVEMENTS),
                               next_ach=dict(BASE_ACHIEVEMENTS),
                               step_id=step, episode_id=episode_id)
        trajectory.append(fb)
    return trajectory


def make_backend(name: str, **overrides):
    from crafter_vlm_memory.memory.embedder import Embedder
    from crafter_vlm_memory.memory.factory import create_memory_backend
    from crafter_vlm_memory.vlm.client import MockVLMClient

    config = {
        'backend': name,
        'max_memory_tokens': 600,
        'top_k': 6,
        'max_items': 200,
        'enable_maintenance': True,
        'enable_recall': True,
        'embedder_backend': 'hashing',
        'dedup_threshold': 0.88,
        'recent_window': 5,
        'include_recent_history': True,
        'memorybank_summary_every': 25,
        'memorybank_tau': 50.0,
        'memorybank_retention_threshold': 0.15,
        'reflexion_max_rules': 15,
        'reflexion_ineffective_trigger': 5,
    }
    config.update(overrides)
    embedder = Embedder(backend='hashing')
    client = MockVLMClient()
    backend = create_memory_backend(config, client, embedder)
    backend._test_client = client
    return backend
