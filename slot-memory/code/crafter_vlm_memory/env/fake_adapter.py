"""Deterministic fake Crafter adapter matching langgraph_agent.crafter_env.CrafterAdapter."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..core.schemas import ACHIEVEMENT_NAMES, CRAFTER_ACTIONS

DEFAULT_INVENTORY_ITEMS = {
    'coal': 0, 'diamond': 0, 'iron': 0, 'sapling': 0, 'stone': 0, 'wood': 0,
    'wood_pickaxe': 0, 'stone_pickaxe': 0, 'iron_pickaxe': 0,
    'wood_sword': 0, 'stone_sword': 0, 'iron_sword': 0,
}


class FakeCrafterAdapter:
    def __init__(self, options: Dict[str, Any] | None = None):
        options = options or {}
        self.default_horizon = int(options.get('horizon', 512) or 512)
        self.horizon = self.default_horizon
        self.step_count = 0
        self.pos = [32, 32]
        self.inventory: Dict[str, int] = {}
        self.achievements: Dict[str, int] = {}
        self._reset_state()

    def _reset_state(self) -> None:
        self.step_count = 0
        self.pos = [32, 32]
        self.inventory = {'health': 9, 'food': 9, 'drink': 9, 'energy': 9}
        self.inventory.update(DEFAULT_INVENTORY_ITEMS)
        self.achievements = {name: 0 for name in ACHIEVEMENT_NAMES}

    def _audit(self) -> Dict[str, Any]:
        return {
            'success': False,
            'score': sum(1 for value in self.achievements.values() if value > 0),
            'unlocked': sum(1 for value in self.achievements.values() if value > 0),
            'achievements': dict(self.achievements),
            'inventory': dict(self.inventory),
            'health': self.inventory.get('health'),
            'player_pos': list(self.pos),
            'discount': 1.0,
        }

    def _frame(self) -> np.ndarray:
        seed = (self.pos[0] * 7 + self.pos[1] * 13 + self.step_count * 3) % 256
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[..., 0] = seed
        frame[..., 1] = (seed * 3) % 256
        frame[..., 2] = (seed * 7) % 256
        return frame

    def reset(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        options = spec.get('options') or {}
        self.horizon = int(options.get('horizon', spec.get('max_steps', self.default_horizon)))
        self._reset_state()
        return {
            'public': {'frame': self._frame(),
                       'task': spec.get('task') or 'Survive in Crafter and unlock as many achievements as possible.'},
            'audit': self._audit(),
            'terminated': False,
            'truncated': False,
            'reward': 0.0,
        }

    def step(self, action: str) -> Dict[str, Any]:
        if action not in CRAFTER_ACTIONS:
            raise ValueError(f'unknown Crafter action {action!r}')
        self.step_count += 1
        reward = 0.0
        before_unlocked = sum(1 for v in self.achievements.values() if v > 0)
        if action == 'move_right':
            if self.pos[0] < 35:
                self.pos[0] += 1
        elif action == 'move_left':
            if self.pos[0] > 29:
                self.pos[0] -= 1
        elif action == 'move_up':
            if self.pos[1] > 29:
                self.pos[1] -= 1
        elif action == 'move_down':
            if self.pos[1] < 35:
                self.pos[1] += 1
        elif action == 'do':
            if (self.pos[0] + self.pos[1] + self.step_count) % 3 == 0:
                self.inventory['wood'] += 1
                self.achievements['collect_wood'] = max(1, self.achievements['collect_wood'])
        elif action == 'sleep':
            self.inventory['energy'] = min(9, self.inventory['energy'] + 1)
        elif action == 'make_wood_pickaxe':
            if self.inventory['wood'] >= 1:
                self.inventory['wood'] -= 1
                self.inventory['wood_pickaxe'] += 1
                self.achievements['make_wood_pickaxe'] = 1
        elif action == 'make_stone_pickaxe':
            if self.inventory['wood'] >= 1 and self.inventory['stone'] >= 1:
                self.inventory['wood'] -= 1
                self.inventory['stone'] -= 1
                self.inventory['stone_pickaxe'] += 1
                self.achievements['make_stone_pickaxe'] = 1
        elif action == 'place_table':
            if self.inventory['wood'] >= 2:
                self.inventory['wood'] -= 2
                self.achievements['place_table'] = 1
        elif action == 'place_stone':
            if self.inventory['stone'] >= 1:
                self.inventory['stone'] -= 1
                self.achievements['place_stone'] = 1
        after_unlocked = sum(1 for v in self.achievements.values() if v > 0)
        if after_unlocked > before_unlocked:
            reward += 1.0
        truncated = self.step_count >= self.horizon
        return {
            'public': {'frame': self._frame()},
            'audit': self._audit(),
            'terminated': False,
            'truncated': bool(truncated),
            'reward': float(reward),
        }

    def close(self) -> None:
        return None


def fake_adapter_factory(options: Dict[str, Any] | None = None) -> FakeCrafterAdapter:
    return FakeCrafterAdapter(options)
