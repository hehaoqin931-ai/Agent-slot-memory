"""Project existing Crafter receipts into public and offline-only views."""
from collections import deque

from .crafter_wrapper import CrafterEnvWrapper
from ..core.perception_and_memory_api import ActorObservation, AuditRecord, Frame
from ..core.schemas import ActionDecision, CRAFTER_ACTIONS
from ..core.verifier import GroundTruthVerifier


class UnifiedCrafterEnv:
    def __init__(self, horizon):
        self.env = CrafterEnvWrapper(horizon)
        self.verifier = GroundTruthVerifier()
        self.frames = deque(maxlen=4)

    def _public(self):
        row = self.raw
        return ActorObservation(row.episode_id, row.step_id, tuple(self.frames),
                                dict(row.stats), dict(row.inventory),
                                {key: value for key, value in row.achievements.items() if value})

    def reset(self, episode_id, seed):
        self.seed = seed
        self.raw = self.env.reset(episode_id, seed)
        self.frames.clear()
        # Keep the four-image prompt contract even at the start of a trajectory.
        self.frames.extend(Frame(self.raw.image_b64) for _ in range(4))
        return self._public(), AuditRecord(episode_id, 0, seed, self.raw.player_pos)

    def step(self, action):
        index = CRAFTER_ACTIONS.index(action)
        decision = ActionDecision(action_name=action, action_id=index, current_subgoal="",
                                  memory_check="", precondition_check="", reasoning="", raw_response="")
        nxt, reward, done, info = self.env.step(index)
        feedback = self.verifier.verify(self.raw, decision, nxt, reward, done)
        self.raw = nxt
        self.frames.append(Frame(nxt.image_b64, action, feedback.verified_event_summary))
        audit = AuditRecord(nxt.episode_id, nxt.step_id, self.seed, nxt.player_pos,
                            feedback.action_effective)
        return self._public(), audit, reward, done, {
            "verified_summary": feedback.verified_event_summary,
            "action_effective": feedback.action_effective,
            "stats_delta": feedback.stats_delta, "inventory_delta": feedback.inventory_delta,
            "new_achievements": tuple(feedback.new_achievements),
        }

    def close(self):
        self.env.close()
