"""Evaluation metrics: Crafter Score, invalid rate, learning curve, cost."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.schemas import ACHIEVEMENT_NAMES

STAT_KEYS = (
    'mean_steps', 'mean_return', 'mean_achievements', 'mean_crafter_score',
    'invalid_action_rate', 'avg_memory_tokens', 'avg_memory_latency_ms',
    'avg_decision_latency_ms',
)


def crafter_score(achievements: Dict[str, int]) -> float:
    values = [1.0 + float((achievements or {}).get(name, 0) or 0) for name in ACHIEVEMENT_NAMES]
    return math.exp(sum(math.log(v) for v in values) / len(values)) - 1.0


def linear_slope(values: List[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mean_x = sum(xs) / n
    mean_y = sum(values) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, values)) / denom


def _mean(values: List[float]) -> Optional[float]:
    return (sum(values) / len(values)) if values else None


def summarize_experiment(episode_results: List[Dict[str, Any]],
                         config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rows = list(episode_results)
    steps = [float(r.get('steps', 0) or 0) for r in rows]
    total_steps = int(sum(steps))
    total_invalid = int(sum(int(r.get('invalid_actions', 0) or 0) for r in rows))
    unlocked_series = [float(r.get('achievements_unlocked', 0) or 0) for r in rows]
    steps_series = steps
    achievements = [float(r.get('achievements_unlocked', 0) or 0) for r in rows]
    scores = [float(r.get('crafter_score', 0.0) or 0.0) for r in rows]
    returns = [float(r.get('total_reward', 0.0) or 0.0) for r in rows]
    memory_tokens = [float(r.get('avg_memory_tokens', 0.0) or 0.0) for r in rows]
    memory_latency = [float(r.get('avg_memory_latency_ms', 0.0) or 0.0) for r in rows]
    decision_latency = [float(r.get('avg_decision_latency_ms', 0.0) or 0.0) for r in rows]
    report = {
        'backend': ((config or {}).get('memory', {}) or {}).get('backend'),
        'episodes': len(rows),
        'mean_steps': _mean(steps),
        'mean_return': _mean(returns),
        'mean_achievements': _mean(achievements),
        'mean_crafter_score': _mean(scores),
        'total_achievements': sum(int(r.get('achievements_unlocked', 0) or 0) for r in rows),
        'invalid_actions_total': total_invalid,
        'invalid_action_rate': (total_invalid / total_steps) if total_steps else 0.0,
        'cross_episode_slope_achievements': linear_slope(unlocked_series),
        'cross_episode_slope_steps': linear_slope(steps_series),
        'avg_memory_tokens': _mean(memory_tokens),
        'avg_memory_latency_ms': _mean(memory_latency),
        'avg_decision_latency_ms': _mean(decision_latency),
        'parse_errors_total': sum(int(r.get('parse_errors', 0) or 0) for r in rows),
        'total_prompt_tokens': sum(int(r.get('prompt_tokens', 0) or 0) for r in rows),
        'total_completion_tokens': sum(int(r.get('completion_tokens', 0) or 0) for r in rows),
        'total_requests': sum(int(r.get('requests', 0) or 0) for r in rows),
        'rows': rows,
    }
    if config:
        report['config'] = {
            'experiment': config.get('experiment'),
            'memory': config.get('memory'),
            'vlm': {k: v for k, v in (config.get('vlm') or {}).items() if k != 'api_key'},
        }
    return report


def write_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
