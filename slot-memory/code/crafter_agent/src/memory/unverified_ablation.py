"""Isolated S6 control: actor self-reports enter the semantic store as unverified."""
from ..core.schemas import MemoryCategory, MemoryItem, MemoryScope
from .slot_memory_backend import SlotMemoryBackend


class UnverifiedSemanticAblation(SlotMemoryBackend):
    def write_and_maintain(self, feedback):
        stats = super().write_and_maintain(feedback)
        description = feedback.decision.reasoning.strip()
        if description and not feedback.decision.parse_error and not stats.get("duplicate_write"):
            obs = feedback.next_obs
            self.rules.insert(MemoryItem(
                memory_id=f"unverified:{obs.episode_id}:{obs.step_id}",
                content=description, category=MemoryCategory.FAILURE_LESSON, scope=MemoryScope.SEMANTIC,
                episode_id=obs.episode_id, step_id=obs.step_id, importance=5,
                confidence=0, verified_count=0,
                metadata={"unverified_ablation": True, "action": feedback.decision.action_name},
            ))
        return stats
