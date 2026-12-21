"""Crafter environment wrapper.

Wraps the existing ``langgraph_agent.crafter_env.CrafterAdapter`` so the
benchmark shares one Crafter binding with the rest of AgileCode.
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from ..core.schemas import (
    ACHIEVEMENT_NAMES,
    CRAFTER_ACTIONS,
    VITAL_STATS,
    StepObservation,
)
from ..core.verifier import MOVE_DIRECTIONS

_DX_DY = {'left': (-1, 0), 'right': (1, 0), 'up': (0, -1), 'down': (0, 1)}


def default_adapter_factory(options: Dict[str, Any]):
    from langgraph_agent.crafter_env import CrafterAdapter

    return CrafterAdapter(options)


def crafter_score(achievements: Dict[str, int]) -> float:
    values = [1.0 + float(achievements.get(name, 0) or 0) for name in ACHIEVEMENT_NAMES]
    score = math.exp(sum(math.log(v) for v in values) / len(values)) - 1.0
    return score


class CrafterEnvWrapper:
    def __init__(
        self,
        max_steps: int = 200,
        image_size: int = 256,
        include_hud_summary: bool = True,
        trajectory_dir: Optional[Path] = None,
        adapter_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ):
        self.max_steps = int(max_steps)
        self.image_size = int(image_size)
        self.include_hud_summary = bool(include_hud_summary)
        self.trajectory_dir = Path(trajectory_dir) if trajectory_dir is not None else None
        self.adapter_factory = adapter_factory or default_adapter_factory
        self.adapter = None
        self.current_episode_id: Optional[int] = None
        self._step_count = 0
        self._facing: Tuple[int, int] = (0, 1)
        self._last_audit: Dict[str, Any] = {}
        self._last_out: Dict[str, Any] = {}
        self._invalid_actions = 0
        self._trajectory_path: Optional[Path] = None

    # ------------------------------------------------------------------ env API
    def reset(self, episode_id: int, seed: Optional[int] = None) -> StepObservation:
        if self.adapter is None:
            self.adapter = self.adapter_factory({'horizon': self.max_steps})
        spec = {
            'seed': int(seed if seed is not None else episode_id),
            'max_steps': self.max_steps,
            'task': 'Survive in Crafter and unlock as many achievements as possible.',
            'options': {'horizon': self.max_steps},
        }
        out = self.adapter.reset(spec)
        self.current_episode_id = int(episode_id)
        self._step_count = 0
        self._invalid_actions = 0
        self._facing = (0, 1)
        self._last_out = out
        self._last_audit = out.get('audit') or {}
        self._open_trajectory(episode_id)
        obs = self._to_observation(out)
        self._write_trajectory({'kind': 'reset', 'episode_id': episode_id, 'step_id': 0,
                                'player_pos': list(obs.player_pos), 'facing': list(obs.facing),
                                'stats': obs.stats, 'inventory': obs.inventory})
        return obs

    def step(self, action_id: int) -> Tuple[StepObservation, float, bool, Dict[str, Any]]:
        if self.adapter is None:
            raise RuntimeError('reset() must be called before step()')
        if isinstance(action_id, str):
            action_name = action_id
            action_id = CRAFTER_ACTIONS.index(action_name)
        else:
            action_id = int(action_id)
            action_name = CRAFTER_ACTIONS[action_id]
        if action_name in MOVE_DIRECTIONS:
            direction = MOVE_DIRECTIONS[action_name]
            self._facing = _DX_DY[direction]
        out = self.adapter.step(action_name)
        self._step_count += 1
        self._last_out = out
        self._last_audit = out.get('audit') or {}
        obs = self._to_observation(out)
        reward = float(out.get('reward', 0.0))
        terminated = bool(out.get('terminated', False))
        truncated = bool(out.get('truncated', False))
        done = terminated or truncated
        info = {'terminated': terminated, 'truncated': truncated,
                'audit': self._last_audit, 'action_name': action_name}
        self._write_trajectory({
            'kind': 'step', 'episode_id': self.current_episode_id,
            'step_id': self._step_count, 'action': action_name, 'action_id': action_id,
            'reward': reward, 'done': done, 'player_pos': list(obs.player_pos),
            'facing': list(obs.facing), 'stats': obs.stats,
            'inventory': obs.inventory,
            'achievements': {k: v for k, v in obs.achievements.items() if v},
        })
        return obs, reward, done, info

    def record_action_effective(self, effective: bool) -> None:
        if not effective:
            self._invalid_actions += 1

    def get_episode_metrics(self) -> Dict[str, Any]:
        audit = self._last_audit or {}
        achievements = {str(k): int(v) for k, v in (audit.get('achievements') or {}).items()}
        unlocked = [name for name, count in achievements.items() if count > 0]
        terminated = bool(self._last_out.get('terminated', False))
        return {
            'episode_id': self.current_episode_id,
            'survival_steps': self._step_count,
            'achievements': achievements,
            'achievements_unlocked': len(unlocked),
            'unlocked_names': sorted(unlocked),
            'crafter_score': crafter_score(achievements),
            'invalid_actions': self._invalid_actions,
            'terminated': terminated,
            'truncated': bool(self._last_out.get('truncated', False)),
            'health': int((audit.get('inventory') or {}).get('health', 0) or 0),
        }

    def close(self) -> None:
        if self.adapter is not None and hasattr(self.adapter, 'close'):
            self.adapter.close()

    # -------------------------------------------------------------- conversions
    def _facing_from_env(self) -> Tuple[int, int]:
        env = getattr(self.adapter, 'env', None)
        player = getattr(env, '_player', None) if env is not None else None
        facing = getattr(player, 'facing', None) if player is not None else None
        if facing is not None:
            try:
                return (int(facing[0]), int(facing[1]))
            except Exception:
                pass
        return self._facing

    def _encode_image(self, frame) -> str:
        arr = frame
        try:
            image = Image.fromarray(arr.astype('uint8'), mode='RGB')
        except Exception:
            image = Image.fromarray(arr)
        if image.size != (self.image_size, self.image_size):
            image = image.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('ascii')

    def _to_observation(self, out: Dict[str, Any]) -> StepObservation:
        audit = out.get('audit') or {}
        inventory_full = audit.get('inventory') or {}
        stats = {key: int(inventory_full.get(key, 0) or 0) for key in VITAL_STATS}
        inventory = {
            str(k): int(v) for k, v in inventory_full.items()
            if k not in VITAL_STATS and int(v or 0) != 0
        }
        achievements = {str(k): int(v) for k, v in (audit.get('achievements') or {}).items()}
        pos_raw = audit.get('player_pos') or (0, 0)
        player_pos = (int(pos_raw[0]), int(pos_raw[1]))
        facing = tuple(self._facing_from_env())
        frame = (out.get('public') or {}).get('frame')
        image_b64 = self._encode_image(frame) if frame is not None else ''
        obs = StepObservation(
            episode_id=int(self.current_episode_id or 0),
            step_id=int(self._step_count),
            image_b64=image_b64,
            player_pos=player_pos,
            facing=(int(facing[0]), int(facing[1])),
            stats=stats,
            inventory=inventory,
            achievements=achievements,
            hud_summary='',
        )
        if self.include_hud_summary:
            obs.hud_summary = self._hud_summary(obs)
        return obs

    @staticmethod
    def _hud_summary(obs: StepObservation) -> str:
        lines = [
            f'Pos: {tuple(obs.player_pos)} | Facing: {tuple(obs.facing)}',
            ('Vitals: ' + ' '.join(
                f'{key}={obs.stats.get(key, 0)}/9' for key in VITAL_STATS)),
            'Inventory: ' + (
                ', '.join(f'{k}={v}' for k, v in sorted(obs.inventory.items())) or 'empty'),
        ]
        unlocked = sorted(name for name, count in obs.achievements.items() if count > 0)
        total = len(obs.achievements) or len(ACHIEVEMENT_NAMES)
        lines.append(f'Achievements ({len(unlocked)}/{total}): ' + (
            ', '.join(f'{name}={obs.achievements[name]}' for name in unlocked) or 'none'))
        return '\n'.join(lines)

    # --------------------------------------------------------------- trajectory
    def _open_trajectory(self, episode_id: int) -> None:
        self._trajectory_path = None
        if self.trajectory_dir is None:
            return
        self.trajectory_dir.mkdir(parents=True, exist_ok=True)
        self._trajectory_path = self.trajectory_dir / f'episode_{episode_id}.jsonl'
        if self._trajectory_path.exists():
            self._trajectory_path.unlink()

    def _write_trajectory(self, record: Dict[str, Any]) -> None:
        if self._trajectory_path is None:
            return
        with open(self._trajectory_path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
