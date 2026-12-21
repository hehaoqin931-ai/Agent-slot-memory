"""Rules and episodes derived from verifiable receipts."""
from collections import defaultdict
from math import exp

from ..core.schemas import MemoryCategory as Category, MemoryItem, MemoryScope as Scope


class VerifiedRules:
    def __init__(self, embedder, config):
        self.embed = embedder
        self.cfg = config
        self.items = []

    def reset(self, clear):
        self.items = [] if clear else [item for item in self.items if (
            item.scope == Scope.SEMANTIC or self.cfg.layout_persistent
        )]

    def record(self, feedback, streak):
        obs = feedback.next_obs
        action = feedback.decision.action_name
        significant = (any(abs(amount) >= 2 for amount in feedback.stats_delta.values())
                       or any(obs.stats.get(key, 9) <= 3 for key in feedback.stats_delta)
                       or feedback.stats_delta.get("health", 0) < 0)
        event = significant or bool(feedback.inventory_delta or feedback.new_achievements) or streak == 3
        if not event:
            return False
        if significant or streak == 3:
            self.add(feedback, Category.FAILURE_LESSON if (
                not feedback.action_effective or feedback.stats_delta.get("health", 0) < 0
            ) else Category.GOAL_STATE, Scope.EPISODIC)
        if feedback.inventory_delta or feedback.new_achievements:
            crafting = action.startswith(("make_", "place_")) and feedback.action_effective
            if crafting:
                self.add(feedback, Category.CRAFTING_RULE, Scope.SEMANTIC)
            elif feedback.inventory_delta and feedback.action_effective and obs.stats:
                resource = next(iter(feedback.inventory_delta))
                self.add(feedback, Category.SPATIAL_RESOURCE, Scope.EPISODIC, resource=resource)
            else:
                self.add(feedback, Category.GOAL_STATE, Scope.EPISODIC)
        if action.startswith(("make_", "place_")) and not feedback.action_effective and streak == 3:
            self.add(feedback, Category.CRAFTING_RULE, Scope.SEMANTIC)
        return True

    def add(self, feedback, category, scope, *, resource=None, content=None):
        prev, obs = feedback.prev_obs, feedback.next_obs
        action = feedback.decision.action_name
        condition = sorted((key, value) for key, value in prev.inventory.items() if value)
        if content is None:
            content = feedback.verified_event_summary
            if scope == Scope.SEMANTIC and category == Category.CRAFTING_RULE:
                content += f"; observed with inventory {dict(condition)}"
            if resource is not None and self.cfg.use_coordinates:
                content += f" near {obs.player_pos}"
        item = MemoryItem(
            memory_id=f"{obs.episode_id}:{obs.step_id}:{category.value}:{scope.value}", content=content, category=category, scope=scope,
            episode_id=obs.episode_id, step_id=obs.step_id, importance=feedback.importance,
            metadata={"action": action, "condition": dict(condition),
                      "effective": feedback.action_effective, "resource": resource,
                      "pos": list(obs.player_pos) if resource is not None and self.cfg.use_coordinates else None},
        )
        self.insert(item)

    def insert(self, item):
        active = [old for old in self.items if not old.superseded and (
            old.category, old.scope) == (item.category, item.scope)]
        if not self.cfg.enable_maintenance:
            self.items.append(item)
            return
        for old in active:
            conflicting = (old.category in {Category.CRAFTING_RULE, Category.FAILURE_LESSON}
                           and old.metadata.get("action") == item.metadata.get("action")
                           and old.metadata.get("condition") == item.metadata.get("condition")
                           and old.metadata.get("effective") != item.metadata.get("effective"))
            spatial = old.metadata.get("pos") and item.metadata.get("pos")
            spatial = (spatial and old.episode_id == item.episode_id
                       and old.metadata.get("resource") == item.metadata.get("resource")
                       and sum(abs(a - b) for a, b in zip(old.metadata["pos"], item.metadata["pos"]))
                       <= self.cfg.spatial_stale_manhattan)
            if conflicting or spatial or old.category == Category.GOAL_STATE:
                old.superseded = True
        active = [old for old in active if not old.superseded and (
            old.scope == Scope.SEMANTIC or old.episode_id == item.episode_id)]
        if active:
            scores = self.embed([old.content for old in active]) @ self.embed([item.content])[0]
            index = int(scores.argmax())
            if float(scores[index]) > self.cfg.dedup_cosine_threshold:
                old = active[index]
                item.verified_count = old.verified_count + 1
                item.access_count = old.access_count + 1
                old.superseded = True
        self.items.append(item)
        visible = [old for old in self.items if not old.superseded and old.category == item.category]
        if len(visible) > self.cfg.max_items_per_category:
            victim = min(visible, key=lambda old: (
                old.scope == Scope.SEMANTIC and old.importance >= 8,
                old.importance * self._recency(item.episode_id, item.step_id, old),
            ))
            victim.superseded = True
        # Superseded entries are excluded from reads and removed after maintenance.
        self.items = [old for old in self.items if not old.superseded]

    @staticmethod
    def _recency(episode, step, item):
        age = max(0, step - item.step_id) if episode == item.episode_id else 100 * (episode - item.episode_id) + step
        return exp(-age / 100.0)

    def search(self, obs, query, category="all", top_k=4):
        visible = [item for item in self.items if not item.superseded and (
            category == "all" or item.category == category) and
            (item.episode_id, item.step_id) <= (obs.episode_id, obs.step_id)]
        if not visible:
            return []
        scores = self.embed([item.content for item in visible]) @ self.embed([query])[0]
        ranked = sorted(zip(scores.tolist(), visible), key=lambda pair: (
            0.6 * pair[0] + 0.25 * pair[1].importance / 10.0
            + 0.15 * self._recency(obs.episode_id, obs.step_id, pair[1])
            + 0.05 * (pair[1].scope == Scope.SEMANTIC)
        ), reverse=True)
        return [item.model_copy(deep=True) for _, item in ranked[:top_k]]

    def end_episode(self, trajectory):
        if not trajectory:
            return
        damage = defaultdict(int)
        for feedback in trajectory:
            damage[feedback.decision.action_name] += min(0, feedback.stats_delta.get("health", 0))
        end = trajectory[-1]
        if damage and min(damage.values()) < 0:
            action = min(damage, key=damage.get)
            content = f"Observed total health delta {damage[action]:+d} on steps executing {action}."
            self.add(end, Category.FAILURE_LESSON, Scope.SEMANTIC, content=content)
