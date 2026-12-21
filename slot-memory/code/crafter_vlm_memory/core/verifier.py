"""Deterministic ground-truth verifier: converts raw env feedback into facts.

No VLM output is trusted here. Only state deltas confirmed by the environment
are summarized, and those summaries are the only events allowed into memory.
"""

from __future__ import annotations

from typing import Dict, Tuple

from .schemas import (
    CRAFTER_ACTIONS,
    VITAL_STATS,
    ActionDecision,
    StepFeedback,
    StepObservation,
)

MOVE_DIRECTIONS = {
    'move_left': 'left',
    'move_right': 'right',
    'move_up': 'up',
    'move_down': 'down',
}

PLACE_MATERIAL = {
    'place_stone': 'stone',
    'place_table': 'wood',
    'place_furnace': 'stone',
    'place_plant': 'sapling',
}

WARDROBE_LOW_THRESHOLD = 3


def _delta(prev: Dict[str, int], nxt: Dict[str, int], keys) -> Dict[str, int]:
    out = {}
    for key in keys:
        a = int(prev.get(key, 0) or 0)
        b = int(nxt.get(key, 0) or 0)
        if b != a:
            out[key] = b - a
    return out


def _format_delta(delta: Dict[str, int]) -> str:
    return ', '.join(f'{k}{v:+d}' for k, v in sorted(delta.items()))


class GroundTruthVerifier:
    def verify(
        self,
        prev_obs: StepObservation,
        decision: ActionDecision,
        next_obs: StepObservation,
        reward: float,
        done: bool,
    ) -> StepFeedback:
        action = decision.action_name
        if action not in CRAFTER_ACTIONS:
            action = 'noop'

        pos_changed = tuple(prev_obs.player_pos) != tuple(next_obs.player_pos)
        stats_delta = _delta(prev_obs.stats, next_obs.stats, VITAL_STATS)
        all_item_keys = sorted(set(prev_obs.inventory) | set(next_obs.inventory))
        inventory_delta = _delta(prev_obs.inventory, next_obs.inventory, all_item_keys)
        ach_keys = sorted(set(prev_obs.achievements) | set(next_obs.achievements))
        new_achievements = [
            name for name in ach_keys
            if int(next_obs.achievements.get(name, 0) or 0)
            > int(prev_obs.achievements.get(name, 0) or 0)
        ]

        effective = self._is_effective(
            action, pos_changed, stats_delta, inventory_delta, new_achievements, next_obs
        )
        summary = self._summarize(
            action, prev_obs, next_obs, effective, pos_changed,
            stats_delta, inventory_delta, new_achievements,
        )
        return StepFeedback(
            prev_obs=prev_obs,
            decision=decision,
            next_obs=next_obs,
            reward=float(reward),
            done=bool(done),
            pos_changed=pos_changed,
            stats_delta=stats_delta,
            inventory_delta=inventory_delta,
            new_achievements=new_achievements,
            action_effective=effective,
            verified_event_summary=summary,
        )

    @staticmethod
    def _is_effective(
        action: str,
        pos_changed: bool,
        stats_delta: Dict[str, int],
        inventory_delta: Dict[str, int],
        new_achievements,
        next_obs: StepObservation,
    ) -> bool:
        if action.startswith('move_'):
            return pos_changed
        if action == 'do':
            positive_stats = any(v > 0 for v in stats_delta.values())
            has_positive_inv = any(v > 0 for v in inventory_delta.values())
            return has_positive_inv or positive_stats
        if action.startswith('make_'):
            item = action[len('make_'):]
            return inventory_delta.get(item, 0) > 0
        if action.startswith('place_'):
            material = PLACE_MATERIAL.get(action)
            unlocked = action in new_achievements
            consumed = material is not None and inventory_delta.get(material, 0) < 0
            return unlocked or consumed
        if action == 'sleep':
            return bool(stats_delta) or bool(new_achievements)
        # noop: effective only when the world changed anyway.
        return bool(stats_delta) or bool(inventory_delta) or bool(new_achievements)

    @staticmethod
    def _summarize(
        action: str,
        prev_obs: StepObservation,
        next_obs: StepObservation,
        effective: bool,
        pos_changed: bool,
        stats_delta: Dict[str, int],
        inventory_delta: Dict[str, int],
        new_achievements,
    ) -> str:
        parts = []
        pos = tuple(prev_obs.player_pos)
        if action.startswith('move_'):
            direction = MOVE_DIRECTIONS[action]
            if pos_changed:
                parts.append(f'Moved {direction} from {pos} to {tuple(next_obs.player_pos)}')
            else:
                parts.append(f'Blocked moving {direction} at {pos}')
        elif action == 'do':
            if effective:
                gains = {k: v for k, v in inventory_delta.items() if v > 0}
                if gains:
                    parts.append(f'Collected {_format_delta(gains)} at {pos}')
                else:
                    recovery = {k: v for k, v in stats_delta.items() if v > 0}
                    parts.append(f'Interacted at {pos} ({_format_delta(recovery)})')
            else:
                parts.append(f'Failed do at {pos}: no effect')
        elif action.startswith('make_'):
            item = action[len('make_'):]
            if effective:
                parts.append(f'Crafted {item} (inventory {_format_delta({item: inventory_delta.get(item, 0)})})')
            else:
                parts.append(f'Failed {action}: missing prerequisites or table/furnace')
        elif action.startswith('place_'):
            thing = action[len('place_'):]
            if effective:
                parts.append(f'Placed {thing} at {pos}')
            else:
                parts.append(f'Failed {action}: missing materials or invalid ground')
        elif action == 'sleep':
            if effective:
                parts.append(f'Slept at {pos} ({_format_delta(stats_delta)})')
            else:
                parts.append(f'Sleep had no effect at {pos}')
        elif action == 'noop':
            parts.append('Noop')
        else:
            parts.append(f'Action {action} effective={effective}')

        health_delta = stats_delta.get('health', 0)
        if health_delta < 0:
            parts.append(
                f'Took damage: health {health_delta:+d} (health={next_obs.stats.get("health")})'
            )
        other_stats = {k: v for k, v in stats_delta.items() if k != 'health' and v != 0}
        if other_stats:
            parts.append(f'Vitals changed: {_format_delta(other_stats)}')
        if new_achievements:
            parts.append('Unlocked: ' + ', '.join(sorted(new_achievements)))
        if not parts:
            parts.append(f'Action {action} no observable change')
        return '; '.join(parts)


def deterministic_importance(feedback: StepFeedback) -> float:
    """Importance assignment shared by MemoryBank and other backends."""
    health_delta = feedback.stats_delta.get('health', 0)
    action = feedback.decision.action_name
    if feedback.new_achievements:
        return 10.0
    if feedback.done and int(feedback.next_obs.stats.get('health', 1) or 0) <= 0:
        return 10.0
    if health_delta < 0:
        return 8.0
    if action.startswith('make_') and feedback.action_effective:
        return 8.0
    if action.startswith('place_') and feedback.action_effective:
        return 8.0
    if any(v > 0 for v in feedback.inventory_delta.values()):
        return 5.0
    if not feedback.action_effective:
        return 7.0
    return 2.0


def event_category(feedback: StepFeedback):
    """Deterministic MemoryCategory for a verified event."""
    from .schemas import MemoryCategory

    action = feedback.decision.action_name
    if feedback.stats_delta.get('health', 0) < 0:
        return MemoryCategory.FAILURE_LESSON
    if not feedback.action_effective:
        return MemoryCategory.FAILURE_LESSON
    if action.startswith('make_') or action.startswith('place_'):
        return MemoryCategory.CRAFTING_RULE
    if any(v > 0 for v in feedback.inventory_delta.values()):
        return MemoryCategory.SPATIAL_RESOURCE
    if feedback.new_achievements:
        return MemoryCategory.GOAL_STATE
    return MemoryCategory.GOAL_STATE


def event_scope(category) -> 'MemoryScope':
    from .schemas import MemoryCategory, MemoryScope

    if category in (MemoryCategory.SPATIAL_RESOURCE, MemoryCategory.GOAL_STATE):
        return MemoryScope.EPISODIC
    return MemoryScope.SEMANTIC
