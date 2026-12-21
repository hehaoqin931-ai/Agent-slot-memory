"""Single-step 4-stage closed loop and cross-episode scheduler."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.schemas import StepFeedback
from ..core.verifier import GroundTruthVerifier
from ..eval.metrics import summarize_experiment
from ..vlm.prompts import EMPTY_MEMORY_TEXT

LOOP_WARNING = (
    '[SYSTEM WARNING: Last 3 actions had NO EFFECT. '
    'You MUST change direction or action.]'
)
INITIAL_SUBGOAL = 'Explore and gather basic resources to survive.'


class AgentOrchestrator:
    def __init__(
        self,
        env,
        policy,
        memory,
        verifier: Optional[GroundTruthVerifier] = None,
        config: Optional[Dict[str, Any]] = None,
        output_dir: Optional[Path] = None,
    ):
        self.env = env
        self.policy = policy
        self.memory = memory
        self.verifier = verifier or GroundTruthVerifier()
        self.config = dict(config or {})
        experiment = self.config.get('experiment', {}) or {}
        self.max_steps = int(experiment.get('max_steps_per_episode', 200) or 200)
        self.cross_episode_memory = bool(experiment.get('cross_episode_memory', True))
        self.top_k = int((self.config.get('memory', {}) or {}).get('top_k', 6) or 6)
        self.output_dir = Path(output_dir) if output_dir is not None else None

    # --------------------------------------------------------------- main loop
    def run_episode(self, episode_id: int, seed: int) -> Dict[str, Any]:
        wall_start = time.perf_counter()
        obs = self.env.reset(episode_id, seed)
        subgoal = INITIAL_SUBGOAL
        prev_subgoal = INITIAL_SUBGOAL
        trajectory: List[StepFeedback] = []
        recent_actions: deque = deque(maxlen=3)
        recent_effective: deque = deque(maxlen=3)

        total_reward = 0.0
        terminated = False
        truncated = False
        prompt_tokens = 0
        completion_tokens = 0
        parse_errors = 0
        memory_tokens_total = 0
        recall_latency_total = 0.0
        decision_latency_total = 0.0
        memory_stats_totals: Dict[str, float] = {}
        invalid_actions = 0
        feedback_file = None
        if self.output_dir is not None:
            episodes_dir = self.output_dir / 'episodes'
            episodes_dir.mkdir(parents=True, exist_ok=True)
            feedback_file = open(episodes_dir / f'episode_{episode_id}.jsonl', 'w',
                                 encoding='utf-8')

        try:
            for _ in range(self.max_steps):
                loop_detected = (
                    len(recent_actions) == 3
                    and len(set(recent_actions)) == 1
                    and not any(recent_effective)
                )
                obs_for_policy = obs
                if loop_detected and LOOP_WARNING not in (obs.hud_summary or ''):
                    hud = obs.hud_summary or ''
                    obs_for_policy = obs.model_copy(
                        update={'hud_summary': (hud + '\n' + LOOP_WARNING).strip()}
                    )
                recall = self.memory.recall(obs_for_policy, subgoal, top_k=self.top_k)
                decision = self.policy.decide(obs_for_policy, recall, prev_subgoal)
                next_obs, reward, done, info = self.env.step(decision.action_id)
                feedback = self.verifier.verify(
                    obs, decision, next_obs, float(reward), bool(done)
                )
                write_stats = self.memory.write_and_maintain(feedback) or {}
                if hasattr(self.env, 'record_action_effective'):
                    self.env.record_action_effective(feedback.action_effective)

                trajectory.append(feedback)
                total_reward += float(reward)
                if not feedback.action_effective:
                    invalid_actions += 1
                prompt_tokens += int(decision.prompt_tokens or 0)
                completion_tokens += int(decision.completion_tokens or 0)
                if decision.parse_error:
                    parse_errors += 1
                memory_tokens_total += int(getattr(recall, 'token_estimate', 0) or 0)
                recall_latency_total += float(getattr(recall, 'recall_latency_ms', 0.0) or 0.0)
                decision_latency_total += float(getattr(decision, 'latency_ms', 0.0) or 0.0)
                for key, value in write_stats.items():
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        continue
                    if key == 'backend':
                        continue
                    memory_stats_totals[key] = memory_stats_totals.get(key, 0) + float(value)
                if feedback_file is not None:
                    record = {
                        'episode_id': episode_id,
                        'step_id': next_obs.step_id,
                        'action': decision.action_name,
                        'reward': float(reward),
                        'done': bool(done),
                        'decision': decision.model_dump(mode='json'),
                        'feedback': {
                            'pos_changed': feedback.pos_changed,
                            'stats_delta': feedback.stats_delta,
                            'inventory_delta': feedback.inventory_delta,
                            'new_achievements': feedback.new_achievements,
                            'action_effective': feedback.action_effective,
                            'verified_event_summary': feedback.verified_event_summary,
                        },
                        'recall_ids': [it.memory_id for it in recall.items],
                        'recall_tokens': int(recall.token_estimate or 0),
                    }
                    feedback_file.write(json.dumps(record, ensure_ascii=False) + '\n')

                recent_actions.append(decision.action_name)
                recent_effective.append(feedback.action_effective)
                if done:
                    terminated = bool(info.get('terminated', False))
                    truncated = bool(info.get('truncated', False))
                    break
                prev_subgoal = decision.current_subgoal or prev_subgoal
                subgoal = prev_subgoal
                obs = next_obs
        finally:
            if feedback_file is not None:
                feedback_file.close()

        if hasattr(self.env, 'get_episode_metrics'):
            final_metrics = self.env.get_episode_metrics() or {}
        else:
            final_metrics = {}
        self.memory.on_episode_end(episode_id, trajectory, final_metrics)
        if self.output_dir is not None:
            self.memory.save(self.output_dir / 'memory' / f'memory_snapshot_ep{episode_id}.json')
        self.memory.reset(clear_semantic=not self.cross_episode_memory)

        steps = len(trajectory)
        wall_sec = time.perf_counter() - wall_start
        achievements = final_metrics.get('achievements') or {}
        unlocked_names = final_metrics.get('unlocked_names') or sorted(
            name for name, count in achievements.items() if count > 0
        )
        return {
            'episode_id': episode_id,
            'seed': seed,
            'steps': steps,
            'total_reward': total_reward,
            'done': terminated or truncated,
            'terminated': terminated,
            'truncated': truncated,
            'achievements': achievements,
            'achievements_unlocked': len(unlocked_names),
            'unlocked_names': unlocked_names,
            'crafter_score': final_metrics.get('crafter_score', 0.0),
            'invalid_actions': invalid_actions,
            'invalid_action_rate': (invalid_actions / steps) if steps else 0.0,
            'parse_errors': parse_errors,
            'requests': steps,
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
            'avg_memory_tokens': (memory_tokens_total / steps) if steps else 0.0,
            'avg_memory_latency_ms': (recall_latency_total / steps) if steps else 0.0,
            'avg_decision_latency_ms': (decision_latency_total / steps) if steps else 0.0,
            'memory_stats': memory_stats_totals,
            'wall_sec': wall_sec,
            'health': final_metrics.get('health'),
        }

    def run(
        self,
        seeds: List[int],
        num_episodes: int,
        initial_rows: Optional[List[Dict[str, Any]]] = None,
        start_episode: int = 0,
        resume_memory: bool = False,
        on_episode=None,
    ) -> Dict[str, Any]:
        if not seeds:
            raise ValueError('seeds must not be empty')
        results = list(initial_rows or [])
        start_episode = int(start_episode)
        if resume_memory and start_episode > 0 and self.output_dir is not None:
            snapshot = self.output_dir / 'memory' / f'memory_snapshot_ep{start_episode - 1}.json'
            if not snapshot.exists():
                raise FileNotFoundError(f'resume snapshot missing: {snapshot}')
            self.memory.load(str(snapshot))
            self.memory.reset(clear_semantic=not self.cross_episode_memory)
        for index in range(start_episode, int(num_episodes)):
            seed = int(seeds[index % len(seeds)])
            row = self.run_episode(index, seed)
            results.append(row)
            if on_episode is not None:
                on_episode(index, row)
        report = summarize_experiment(results, self.config)
        return report

    def close(self) -> None:
        if hasattr(self.env, 'close'):
            self.env.close()
