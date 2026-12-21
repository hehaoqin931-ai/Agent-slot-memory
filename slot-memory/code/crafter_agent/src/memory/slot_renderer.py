"""Render evidence within a common recall budget without action prescriptions."""
import re
from time import perf_counter

from ..core.schemas import BANNED_PRESCRIPTIVE_KEYS, CRAFTER_ACTIONS, RecallResult
from .base import count_tokens, fit_lines

_FORBIDDEN = re.compile(
    r"\b(?:suggested action\s*:|recommended action\s*:|recommended next|"
    r"you should execute|best action\s*:|" + "|".join(sorted(BANNED_PRESCRIPTIVE_KEYS)) + r")",
    re.IGNORECASE,
)


def safe_text(text):
    return _FORBIDDEN.sub("[redacted]", str(text))


def sanitize(value):
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items() if not _FORBIDDEN.search(str(key))}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return safe_text(value) if isinstance(value, str) else value


def outcome_text(item):
    if item.evidence_type == "observed":
        tag = f"OBS x{item.observed_count}"
        details = f"{item.verified_delta_summary} | effective={item.effective_rate:.0%}"
    elif item.evidence_type == "inferred":
        p = item.provenance
        tag = f"INF d={p.chord_distance:.2f} m={p.margin_ratio:.2f}"
        details = item.verified_delta_summary
    else:
        tag, details = "UNCERTAIN", ""
    p = item.provenance
    suffix = f" ep={p.episode_id}@{p.step_id}" if item.evidence_type != "uncertain" else ""
    return f"{item.action_name}:[{tag}{suffix}] {details}".rstrip()


def rule_text(item):
    tag = "UNVERIFIED" if item.verified_count == 0 else f"VERIFIED x{item.verified_count}"
    return f"[{tag} | {item.scope.value} ep={item.episode_id}@{item.step_id}] {item.content}"


class SlotRenderer:
    def __init__(self, backend):
        self.slot = backend
        self.count = backend.counter or count_tokens

    def recall(self, obs, subgoal, top_k, *, compact=False, legacy=False):
        started = perf_counter()
        matches = self.slot.locate_state(obs, subgoal, top_k=2 if compact else 3, audit=True)
        query = f"{subgoal} {obs.public_text} inventory={obs.inventory}"
        rules = self.slot.search_rules(obs, query, top_k=min(top_k, 3) if compact else top_k)
        source = self.slot._source_state(obs)
        edges = self.slot.visible_edges(obs)
        here = [edge for edge in edges if edge.from_state == source]
        tried = list(dict.fromkeys(edge.action for edge in reversed(here)))
        legal = CRAFTER_ACTIONS if obs.legal_actions is None else obs.legal_actions
        candidates = list(dict.fromkeys([*(action for action in tried if action in legal),
                                       *(action for action in ("do", "make_wood_pickaxe") if action in legal),
                                       *legal]))
        outcomes = self.slot.query_action_outcomes(obs, candidates[:6 if compact else 4], audit=True)
        blocked = [f"{item.action_name}(x{item.observed_count})" for item in outcomes if item.blocked]
        streak = self.slot.streak if (obs.episode_id, obs.step_id) == self.slot.latest else 0
        warning = f"blocked_here=[{', '.join(blocked)}]; streak_no_effect={streak}"
        evidence = [outcome_text(item) for item in outcomes]
        positions = [
            f"[PHASE {match.origin} ep={match.episode_id}@{match.step_id} "
            f"sim={match.combined_score:.2f}{f' pos={match.pos}' if match.pos is not None else ''}] "
            f"{' '.join(match.cues)}"
            for match in matches
        ]
        lessons = [rule_text(item) for item in rules if item.category == "failure_lesson"]
        if compact:
            lines = []
            if blocked or streak:
                lines.append(f"[WARN] {warning}")
            lines.extend(f"[OUTCOMES] {outcome}" for outcome in evidence)
            lines.extend(f"[RULES] R{i}: {rule_text(item)}" for i, item in enumerate(rules, 1))
            lines.extend(f"[PHASE_LOC] {position}" for position in positions)
        else:
            lines = [f"[AVOID / LESSONS] {warning}"] if blocked or streak else []
            lines.extend(f"[AVOID / LESSONS] {lesson}" for lesson in lessons)
            lines.extend(f"[CRAFTING RULES & ACTION EVIDENCE] {rule_text(item)}"
                         for item in rules if item.category != "failure_lesson")
            lines.extend(f"[CRAFTING RULES & ACTION EVIDENCE] {outcome}" for outcome in evidence)
            lines.extend(f"[SPATIAL / PHASE MATCHES] {position}" for position in positions)
            lines.extend(f"[RECENT HISTORY] ep={edge.episode}@{edge.step} {edge.summary}"
                         for edge in reversed(edges[-4:]) if edge.episode == obs.episode_id)
        budget = min(self.slot.token_budget, 450 if compact else 600)
        lines = list(map(safe_text, lines))
        if legacy:
            observed = [item for item in outcomes if item.evidence_type == "observed" and item.effective_rate]
            best = max(observed, key=lambda item: (item.effective_rate, item.observed_count), default=None)
            lines.insert(0, "Suggested action: " + (best.action_name if best else "unavailable"))
        text = fit_lines(lines, budget, self.count)
        return RecallResult(
            items=[type(item).model_validate(sanitize(item.model_dump(mode="json"))) for item in rules],
            formatted_prompt_block=text, token_estimate=self.count(text),
            recall_latency_ms=(perf_counter() - started) * 1000,
            debug_info={"matches": sanitize([match.model_dump() for match in matches])},
        )
