"""B0: No-memory baseline."""

from __future__ import annotations

from typing import Any, Dict, List

from ..core.schemas import RecallResult, StepFeedback, StepObservation
from .base import MemoryBackend


class NoMemoryBackend(MemoryBackend):
    backend_name = 'none'

    def recall(self, obs: StepObservation, current_subgoal: str, top_k: int = 6) -> RecallResult:
        return self._empty_recall()

    def write_and_maintain(self, feedback: StepFeedback) -> Dict[str, Any]:
        self._process_feedback(feedback)
        return {'persisted': False, 'backend': self.backend_name}

    def on_episode_end(self, episode_id: int, trajectory: List[StepFeedback],
                       final_metrics: Dict[str, Any]) -> None:
        return None

    def reset(self, clear_semantic: bool = False) -> None:
        self.recent_history.clear()
        self._ineffective_streak = 0

    def _all_items(self) -> List:
        return []

    def _restore_items(self, items) -> None:
        return None
