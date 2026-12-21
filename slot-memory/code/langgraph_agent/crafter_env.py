"""Crafter env adapter for the short-window VLM evaluation."""
from __future__ import annotations

ACTIONS = (
    'noop',
    'move_left',
    'move_right',
    'move_up',
    'move_down',
    'do',
    'sleep',
    'place_stone',
    'place_table',
    'place_furnace',
    'place_plant',
    'make_wood_pickaxe',
    'make_stone_pickaxe',
    'make_iron_pickaxe',
    'make_wood_sword',
    'make_stone_sword',
    'make_iron_sword',
)
ACTION_INDEX = {name: index for index, name in enumerate(ACTIONS)}

TASK = 'Survive in Crafter and unlock as many achievements as possible.'


def _audit(achievements, inventory, player_pos, discount=1.0):
    achievements = {str(k): int(v) for k, v in achievements.items()}
    inventory = {str(k): int(v) for k, v in inventory.items()}
    return {
        'success': False,
        'score': sum(1 for value in achievements.values() if value > 0),
        'unlocked': sum(1 for value in achievements.values() if value > 0),
        'achievements': achievements,
        'inventory': inventory,
        'health': inventory.get('health'),
        'player_pos': [int(x) for x in player_pos],
        'discount': float(discount),
    }


class CrafterAdapter:
    def __init__(self, options):
        self.options = options
        self.env = None

    def _close_env(self):
        if self.env is not None:
            close = getattr(self.env, 'close', None)
            if close is not None:
                close()
            self.env = None

    def reset(self, spec):
        import crafter

        self._close_env()
        options = spec.get('options') or {}
        horizon = int(options.get('horizon', spec.get('max_steps', 512)))
        env = crafter.Env(seed=int(spec['seed']), reward=True, length=horizon)
        self.env = env
        frame = env.reset()
        names = tuple(env.action_names)
        if names != ACTIONS:
            raise ValueError(f'Crafter action list mismatch: {names!r}')
        player = env._player
        audit = _audit(player.achievements, player.inventory, player.pos)
        return {'public': {'frame': frame, 'task': spec.get('task') or TASK},
                'audit': audit, 'terminated': False, 'truncated': False, 'reward': 0.0}

    def step(self, action):
        if action not in ACTION_INDEX:
            raise ValueError(f'unknown Crafter action {action!r}')
        frame, reward, done, info = self.env.step(ACTION_INDEX[action])
        dead = bool(done and float(info.get('discount', 1.0)) == 0.0)
        audit = _audit(info['achievements'], info['inventory'], info['player_pos'],
                       info.get('discount', 1.0))
        return {'public': {'frame': frame},
                'audit': audit,
                'terminated': dead,
                'truncated': bool(done and not dead),
                'reward': float(reward)}

    def close(self):
        self._close_env()
