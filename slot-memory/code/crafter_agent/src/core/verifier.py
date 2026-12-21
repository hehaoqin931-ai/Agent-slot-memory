"""Derive memory evidence from executed actions and environment receipts."""
from .schemas import ActionDecision, StepFeedback, StepObservation


def _delta(before, after):
    return {key: after.get(key, 0) - before.get(key, 0)
            for key in sorted(before.keys() | after.keys())
            if before.get(key, 0) != after.get(key, 0)}


class GroundTruthVerifier:
    def verify(self, prev: StepObservation, decision: ActionDecision,
               nxt: StepObservation, reward: float, done: bool, *,
               public_effect: bool | None = None) -> StepFeedback:
        if prev.episode_id != nxt.episode_id or nxt.step_id != prev.step_id + 1:
            raise ValueError("Feedback must describe one consecutive environment step")
        action = decision.action_name
        if prev.legal_actions is not None and action not in prev.legal_actions:
            raise ValueError("Action was outside the legal menu for this receipt")
        moved = prev.player_pos != nxt.player_pos
        stats, inv = _delta(prev.stats, nxt.stats), _delta(prev.inventory, nxt.inventory)
        achievements = [key for key, val in sorted(nxt.achievements.items())
                        if val > prev.achievements.get(key, 0)]
        effects = [f"{key} {value:+d}" for key, value in (stats | inv).items()]
        effects.extend(f"achievement {key}" for key in achievements)
        if action.startswith("move_"):
            effective = moved
        elif action.startswith("make_"):
            effective = inv.get(action.removeprefix("make_"), 0) > 0
        elif action.startswith("place_"):
            effective = action in achievements
        elif action == "sleep":
            effective = nxt.sleeping or stats.get("energy", 0) > 0
        elif action == "do":
            effective = bool(inv or achievements or any(value > 0 for value in stats.values()))
        else:
            effective = bool(public_effect) if public_effect is not None else False
        if public_effect is not None:
            effective = public_effect
        status = "effective" if effective else "ineffective"
        if action.startswith("move_") and not effective:
            status = "blocked"
        if moved:
            effects.insert(0, "position changed")
        if public_effect is not None and nxt.public_text != prev.public_text and nxt.public_text:
            effects.append(nxt.public_text[:320])
        summary = f"{action}: {status}" + (f" ({', '.join(effects)})" if effects else "")
        importance = 9.0 if stats.get("health", 0) < 0 else (8.0 if achievements else 5.0)
        return StepFeedback(prev_obs=prev, decision=decision, next_obs=nxt, reward=reward,
                            done=done, pos_changed=moved, stats_delta=stats, inventory_delta=inv,
                            new_achievements=achievements, action_effective=effective,
                            verified_event_summary=summary, importance=importance, public_effect=public_effect)

    def validate(self, feedback: StepFeedback) -> None:
        # Generic adapters mark a public receipt, together with the effect derived from it.
        expected = self.verify(feedback.prev_obs, feedback.decision, feedback.next_obs,
                               feedback.reward, feedback.done, public_effect=feedback.public_effect)
        if feedback != expected:
            raise ValueError("Memory writes require matching deterministic environment feedback")
