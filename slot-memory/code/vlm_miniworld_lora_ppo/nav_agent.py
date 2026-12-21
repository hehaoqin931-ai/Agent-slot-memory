"""Actor and summariser clients over one frozen backend (spec §3, §4).

Both clients share one generation backend but never share a conversation: every
request is rebuilt from the current window, the committed snapshot and the
schema. An invalid actor reply gets exactly one repair call; a reply that is
still truncated after the repair falls back to FORWARD so one long generation
cannot end the episode. A rejected patch is retried once against the same batch
and snapshot, then skipped.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Protocol, Sequence

import numpy as np

from .nav_history import History, Window
from .nav_memory import Batch, MemoryStore, NavMemoryConfig, PatchError
from .nav_prompts import (ACTION_PREFILL, ACTOR_MODES, DECISION_PROMPTS,
                          DEFAULT_TARGET, EVENT_TYPES, PHASES,
                          build_actor_messages, build_summarizer_messages,
                          build_summary_messages)
from .nav_summary import SummaryError, SummaryStore

ACTION_ENUM = {"LEFT": 0, "RIGHT": 1, "FORWARD": 2}
THINK_MARKERS = ("<｜end▁of▁thinking｜>", "</think>", "<|end_of_thinking|>")
SUBGOAL_STATUSES = ("continue", "new", "done")


class Backend(Protocol):
    def generate_batch(self, batch: Sequence[tuple[list[dict], list[np.ndarray]]],
                       max_new_tokens: int): ...

    def count_tokens(self, text: str) -> int: ...


def _iter_json_objects(text: str):
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        payload = json.loads(text[start:index + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(payload, dict):
                        yield payload
                    break
        start = text.find("{", start + 1)


def extract_json(text: str) -> dict | None:
    """Return the first balanced JSON object in ``text`` (fences tolerated)."""
    return next(_iter_json_objects(text), None)


def extract_last_json(text: str, require_action: bool = False) -> dict | None:
    """Return the last JSON object; prefer the last one carrying an action key."""
    last_any = last_action = None
    for payload in _iter_json_objects(text):
        last_any = payload
        if "action" in payload:
            last_action = payload
    if require_action:
        return last_action or last_any
    return last_any or last_action


def split_thinking(text: str) -> tuple[str, str]:
    """Split a native reasoning region from the final answer.

    Returns ``("", text)`` when the reply carries no closing marker, so the
    caller can still try to parse the whole reply.
    """
    best_pos, best_len = -1, 0
    for marker in THINK_MARKERS:
        position = text.rfind(marker)
        if position > best_pos:
            best_pos, best_len = position, len(marker)
    if best_pos < 0:
        return "", text
    return text[:best_pos], text[best_pos + best_len:]


@dataclass
class ActorDecision:
    raw: str
    payload: dict | None
    action: int | None
    action_name: str | None
    invalid: bool
    repaired: bool
    events: tuple[dict, ...] = ()
    problems: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    answer: str = ""
    thinking: str = ""
    phase: str | None = None
    subgoal: dict | None = None
    thinking_tokens: int = 0
    answer_tokens: int = 0
    hit_token_limit: bool = False
    thinking_closed: bool = False
    fallback: bool = False
    action_probs: dict | None = None
    action_logprobs: dict | None = None
    candidate_tokens: dict | None = None

    @property
    def texts(self) -> dict:
        payload = self.payload or {}
        return {key: payload.get(key, "")
                for key in ("observation", "belief_update", "decision_note")}


def _parse_subgoal(value, problems: list[str]) -> dict | None:
    if not isinstance(value, dict):
        problems.append("subgoal is missing or not an object")
        return None
    ok = True
    status = value.get("status")
    if status not in SUBGOAL_STATUSES:
        problems.append(f"subgoal.status {status!r} is not one of {SUBGOAL_STATUSES}")
        ok = False
    record: dict = {"status": status}
    for key in ("target_cue", "completion_condition", "expected_change"):
        text = value.get(key, "")
        if not isinstance(text, str):
            problems.append(f"subgoal.{key} is not a string")
            ok = False
            continue
        record[key] = text.strip()[:120]
    ref = value.get("ref_frame")
    if not (isinstance(ref, int) and not isinstance(ref, bool) and ref >= 0):
        problems.append(f"subgoal.ref_frame {ref!r} is not a non-negative integer")
        ok = False
    else:
        record["ref_frame"] = ref
    return record if ok else None


def parse_actor_reply(raw: str, events_enabled: bool = False,
                      decomposed: bool = False,
                      execution_state: bool = False,
                      single_line: bool = False) -> tuple[dict | None, int | None,
                                                          str | None, list[str],
                                                          list[dict],
                                                          str | None, dict | None]:
    problems: list[str] = []
    if single_line:
        stripped = raw.strip()
        if "\n" in stripped:
            problems.append("reply is not a single line")
        payload = next(_iter_json_objects(stripped), None)
    else:
        payload = extract_last_json(raw, require_action=True)
    if payload is None:
        return None, None, None, problems + ["reply is not a JSON object"], [], None, None
    if single_line:
        extra = sorted(set(payload) - {"action"})
        if extra:
            problems.append(f"unexpected fields {extra}; only action is allowed")
    value = payload.get("action")
    action = None
    name = None
    if isinstance(value, str) and value.strip().upper() in ACTION_ENUM:
        name = value.strip().upper()
        action = ACTION_ENUM[name]
    else:
        problems.append(f"action {value!r} is not LEFT, RIGHT or FORWARD")
    for key in ("observation", "belief_update", "decision_note"):
        if key in payload and not isinstance(payload[key], str):
            problems.append(f"{key} is not a string")
    events: list[dict] = []
    if events_enabled:
        raw_events = payload.get("events", [])
        if not isinstance(raw_events, list):
            problems.append("events is not a list")
        else:
            for item in raw_events:
                if (isinstance(item, dict) and item.get("type") in EVENT_TYPES
                        and isinstance(item.get("support_end_frame"), int)
                        and not isinstance(item.get("support_end_frame"), bool)):
                    events.append({"type": item["type"],
                                   "support_end_frame": item["support_end_frame"]})
                else:
                    problems.append(f"dropped malformed event {item!r}")
    phase = None
    if decomposed:
        value = payload.get("phase")
        if value in PHASES:
            phase = value
        elif value is None:
            problems.append("phase is missing")
        else:
            problems.append(f"phase {value!r} is not one of {PHASES}")
    subgoal = _parse_subgoal(payload.get("subgoal"), problems) if execution_state else None
    return payload, action, name, problems, events, phase, subgoal


@dataclass
class SummaryOutcome:
    ok: bool
    reason: str | None
    raw: str
    patch: dict | None
    candidate: dict | None
    changed: bool
    problems: list[str]
    retried: bool
    calls: int
    prompt_tokens: int
    output_tokens: int
    seconds: float
    version_before: int
    version_after: int

    @property
    def skipped(self) -> bool:
        return not self.ok


@dataclass
class SummaryTextOutcome:
    ok: bool
    reason: str | None
    raw: str
    text: str | None
    changed: bool
    problems: list[str]
    retried: bool
    calls: int
    prompt_tokens: int
    output_tokens: int
    seconds: float
    version_before: int
    version_after: int


class NavAgent:
    """Batched actor decisions plus validated memory patches.

    The summariser may run on its own backend so the memory model can differ
    from the actor checkpoint.
    """

    def __init__(self, backend: Backend, cfg: NavMemoryConfig,
                 target: str = DEFAULT_TARGET, events_enabled: bool = False,
                 step_budget: int = 384, decision_prompt: str = "original",
                 execution_state_enabled: bool = False,
                 thinking_enabled: bool = False,
                 thinking_max_new_tokens: int = 1024,
                 few_shot_enabled: bool = False,
                 actor_mode: str = "json",
                 action_candidates: dict | None = None,
                 action_prefill: str = ACTION_PREFILL,
                 semantics: str | None = None,
                 summary_backend: Backend | None = None):
        if decision_prompt not in DECISION_PROMPTS:
            raise ValueError(f"unknown decision_prompt {decision_prompt!r}")
        if actor_mode not in ACTOR_MODES:
            raise ValueError(f"unknown actor_mode {actor_mode!r}; expected {ACTOR_MODES}")
        if execution_state_enabled and decision_prompt != "decomposed":
            raise ValueError("execution_state needs decision_prompt=decomposed")
        if few_shot_enabled and decision_prompt != "decomposed":
            raise ValueError("few_shot needs decision_prompt=decomposed")
        if actor_mode != "json":
            if thinking_enabled:
                raise ValueError("action_json/action_logit require thinking off")
            if decision_prompt != "original":
                raise ValueError("action_json/action_logit need decision_prompt=original")
            if execution_state_enabled or few_shot_enabled:
                raise ValueError("action_json/action_logit carry no execution state "
                                 "or demonstrations")
            if events_enabled:
                raise ValueError("action_json/action_logit carry no event schema")
        self.backend = backend
        self.summary_backend = summary_backend or backend
        self.cfg = cfg
        self.target = target
        self.events_enabled = events_enabled
        self.step_budget = step_budget
        self.decision_prompt = decision_prompt
        self.execution_state_enabled = execution_state_enabled
        self.thinking_enabled = thinking_enabled
        self.thinking_max_new_tokens = thinking_max_new_tokens
        self.few_shot_enabled = few_shot_enabled
        self.actor_mode = actor_mode
        self.action_prefill = action_prefill
        self.action_candidates = action_candidates
        self.semantics = semantics
        if actor_mode == "logit" and self.action_candidates is None:
            resolver = getattr(backend, "action_candidates", None)
            if resolver is None:
                raise TypeError("backend must provide action_candidates() for "
                                "actor_mode=logit")
            self.action_candidates = resolver(actions=("LEFT", "RIGHT", "FORWARD"),
                                              prefill=action_prefill)

    @property
    def actor_budget(self) -> int:
        if self.actor_mode == "logit":
            return 1
        return (self.thinking_max_new_tokens if self.thinking_enabled
                else self.cfg.actor_max_new_tokens)

    # -- actor -------------------------------------------------------------
    def _build_batch(self, requests: list[dict], repair: dict | None = None):
        batch = []
        for index, request in enumerate(requests):
            raw = repair["raws"].get(index) if repair else None
            messages, images = build_actor_messages(
                request["window"], request.get("memory"), self.target,
                self.events_enabled, repair=raw,
                decision_prompt=self.decision_prompt,
                execution_state=request.get("execution_state"),
                thinking=self.thinking_enabled,
                few_shot=self.few_shot_enabled,
                actor_mode=self.actor_mode,
                semantics=self.semantics)
            batch.append((messages, images))
        return batch

    def _actor_batch(self, requests: list[dict], repair: dict | None = None):
        return self.backend.generate_batch(
            self._build_batch(requests, repair), self.actor_budget,
            enable_thinking=self.thinking_enabled)

    def _off_contract(self, decision: ActorDecision) -> bool:
        """True when a json_line reply broke the one-line / only-action contract."""
        if self.actor_mode != "json_line":
            return False
        return any(problem == "reply is not a single line"
                   or problem.startswith("unexpected fields")
                   for problem in decision.problems)

    def _decision(self, reply, repaired: bool) -> ActorDecision:
        thinking, answer = split_thinking(reply.text)
        if self.thinking_enabled and not thinking:
            # a reply that never closes its reasoning region has no final-answer
            # region; never read an action out of the reasoning text
            answer = ""
            problems_prefix = ["no final answer after the reasoning region"]
        else:
            problems_prefix = []
        payload, action, name, problems, events, phase, subgoal = parse_actor_reply(
            answer, self.events_enabled, self.decision_prompt == "decomposed",
            self.execution_state_enabled,
            single_line=self.actor_mode == "json_line")
        problems = problems_prefix + problems
        thinking_tokens = answer_tokens = 0
        if self.thinking_enabled:
            thinking_tokens = self.backend.count_tokens(thinking) if thinking else 0
            answer_tokens = self.backend.count_tokens(answer) if answer else 0
        return ActorDecision(
            raw=reply.text, payload=payload, action=action, action_name=name,
            invalid=action is None, repaired=repaired, events=tuple(events),
            problems=problems, prompt_tokens=int(reply.prompt_tokens),
            output_tokens=int(reply.output_tokens), seconds=float(reply.seconds),
            answer=answer, thinking=thinking, phase=phase, subgoal=subgoal,
            thinking_tokens=thinking_tokens, answer_tokens=answer_tokens,
            hit_token_limit=int(reply.output_tokens) >= self.actor_budget,
            thinking_closed=bool(thinking))

    def act_batch(self, requests: list[dict]) -> list[ActorDecision]:
        if not requests:
            return []
        if self.actor_mode == "logit":
            return self._act_batch_scored(requests)
        replies = self._actor_batch(requests)
        if len(replies) != len(requests):
            raise RuntimeError(f"backend returned {len(replies)} replies for "
                               f"{len(requests)} requests")
        decisions = [self._decision(reply, repaired=False) for reply in replies]

        # a truncated reply cannot be repaired within the same budget: the retry
        # starts from the same context and truncates again, so fall back directly
        bad = [index for index, decision in enumerate(decisions)
               if (decision.invalid or self._off_contract(decision))
               and not decision.hit_token_limit]
        if bad:
            repair = {"raws": {index: decisions[index].raw for index in bad}}
            retries = self._actor_batch([requests[index] for index in bad], repair)
            if len(retries) != len(bad):
                raise RuntimeError("backend returned a wrong number of repair replies")
            for index, reply in zip(bad, retries):
                decision = self._decision(reply, repaired=True)
                previous = decisions[index]
                decisions[index] = ActorDecision(
                    raw=decision.raw, payload=decision.payload,
                    action=decision.action, action_name=decision.action_name,
                    invalid=decision.invalid, repaired=True,
                    events=decision.events, problems=decision.problems,
                    prompt_tokens=previous.prompt_tokens + decision.prompt_tokens,
                    output_tokens=previous.output_tokens + decision.output_tokens,
                    seconds=previous.seconds + decision.seconds,
                    answer=decision.answer, thinking=decision.thinking,
                    phase=decision.phase, subgoal=decision.subgoal,
                    thinking_tokens=previous.thinking_tokens + decision.thinking_tokens,
                    answer_tokens=previous.answer_tokens + decision.answer_tokens,
                    hit_token_limit=(previous.hit_token_limit
                                     or decision.hit_token_limit),
                    thinking_closed=decision.thinking_closed)
        for index, decision in enumerate(decisions):
            if ((decision.invalid or self._off_contract(decision))
                    and decision.hit_token_limit):
                decisions[index] = replace(
                    decision, action=ACTION_ENUM["FORWARD"], action_name="FORWARD",
                    invalid=False, fallback=True,
                    problems=decision.problems + [
                        "truncated reply; falling back to FORWARD"])
        return decisions

    def _act_batch_scored(self, requests: list[dict]) -> list[ActorDecision]:
        """Choose each action by the renormalised probability of its token."""
        batch = self._build_batch(requests)
        scores = self.backend.score_batch(batch, self.action_candidates,
                                          prefill=self.action_prefill)
        if len(scores) != len(requests):
            raise RuntimeError(f"backend returned {len(scores)} score results for "
                               f"{len(requests)} requests")
        decisions = []
        for score in scores:
            name = score.choice
            if name not in ACTION_ENUM:
                raise RuntimeError(f"scored choice {name!r} is not a legal action")
            probs = {key: float(value) for key, value in score.probs.items()}
            decisions.append(ActorDecision(
                raw=json.dumps({"action": name, "probs": probs}, sort_keys=True),
                payload={"action": name}, action=ACTION_ENUM[name],
                action_name=name, invalid=False, repaired=False,
                prompt_tokens=int(score.prompt_tokens),
                output_tokens=int(score.output_tokens),
                seconds=float(score.seconds), answer=score.sampled_text,
                action_probs=probs,
                action_logprobs={key: float(value)
                                 for key, value in score.logprobs.items()},
                candidate_tokens=dict(score.candidate_tokens)))
        return decisions

    # -- summariser --------------------------------------------------------
    def _summarize_once(self, store: MemoryStore, history: History, batch: Batch,
                        repair: dict | None):
        frames = history.frames_between(batch.start_frame, batch.end_frame)
        actions = history.transition_actions(batch.start_frame, batch.end_frame)
        messages, images = build_summarizer_messages(
            store.snapshot, store.allocation_hint(), frames, actions,
            batch.start_frame, batch.end_frame, self.cfg, self.target,
            self.step_budget,
            feedbacks=history.transition_feedbacks(batch.start_frame, batch.end_frame),
            repair=repair,
            semantics=self.semantics)
        return self.summary_backend.generate_batch(
            [(messages, images)], self.cfg.summarizer_max_new_tokens)[0]

    def summarize(self, store: MemoryStore, history: History,
                  batch: Batch) -> SummaryOutcome:
        version_before = store.version
        prompt_tokens = output_tokens = calls = 0
        seconds = 0.0
        raw = ""
        problems: list[str] = []
        reason: str | None = None
        retried = False
        repair = None
        for attempt in range(2):
            try:
                reply = self._summarize_once(store, history, batch, repair)
            except Exception as exc:  # timeout or backend error
                reason = "exception"
                problems = [f"{type(exc).__name__}: {exc}"]
                if attempt == 0:
                    retried = True
                    repair = None
                    continue
                break
            calls += 1
            prompt_tokens += int(reply.prompt_tokens)
            output_tokens += int(reply.output_tokens)
            seconds += float(reply.seconds)
            raw = reply.text
            patch = extract_json(raw)
            if patch is None:
                reason, problems = "unparsable", ["reply is not a JSON object"]
                if attempt == 0:
                    retried = True
                    repair = {"raw": raw, "problems": problems}
                    continue
                break
            try:
                candidate, changed = store.apply(patch, batch)
            except PatchError as exc:
                reason, problems = "validation", exc.problems
                if attempt == 0:
                    retried = True
                    repair = {"raw": raw, "problems": problems}
                    continue
                break
            committed = store.commit(candidate)
            return SummaryOutcome(
                ok=True, reason=None, raw=raw, patch=patch, candidate=committed,
                changed=changed, problems=[], retried=retried, calls=calls,
                prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                seconds=seconds, version_before=version_before,
                version_after=store.version)
        return SummaryOutcome(
            ok=False, reason=reason, raw=raw, patch=None, candidate=None,
            changed=False, problems=problems, retried=retried, calls=calls,
            prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            seconds=seconds, version_before=version_before,
            version_after=store.version)

    def _summary_once(self, store: SummaryStore, history: History, batch: Batch,
                      repair: dict | None):
        frames = history.frames_between(batch.start_frame, batch.end_frame)
        messages, images = build_summary_messages(
            store.text, frames,
            history.transition_actions(batch.start_frame, batch.end_frame),
            batch.start_frame, batch.end_frame, store.cfg, self.target,
            self.step_budget,
            feedbacks=history.transition_feedbacks(batch.start_frame, batch.end_frame),
            semantics=self.semantics, repair=repair)
        return self.summary_backend.generate_batch(
            [(messages, images)], store.cfg.max_new_tokens)[0]

    def summarize_text(self, store: SummaryStore, history: History,
                       batch: Batch) -> SummaryTextOutcome:
        """Rewrite the fixed-format summary; a rejected rewrite keeps the old one."""
        version_before = store.version
        prompt_tokens = output_tokens = calls = 0
        seconds = 0.0
        raw = ""
        problems: list[str] = []
        reason: str | None = None
        retried = False
        repair = None
        for attempt in range(2):
            try:
                reply = self._summary_once(store, history, batch, repair)
            except Exception as exc:
                reason = "exception"
                problems = [f"{type(exc).__name__}: {exc}"]
                if attempt == 0:
                    retried = True
                    repair = None
                    continue
                break
            calls += 1
            prompt_tokens += int(reply.prompt_tokens)
            output_tokens += int(reply.output_tokens)
            seconds += float(reply.seconds)
            raw = reply.text
            try:
                text, changed = store.apply(raw)
            except SummaryError as exc:
                reason, problems = "validation", exc.problems
                if attempt == 0:
                    retried = True
                    repair = {"raw": raw, "problems": problems}
                    continue
                break
            return SummaryTextOutcome(
                ok=True, reason=None, raw=raw, text=text, changed=changed,
                problems=[], retried=retried, calls=calls,
                prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                seconds=seconds, version_before=version_before,
                version_after=store.version)
        return SummaryTextOutcome(
            ok=False, reason=reason, raw=raw, text=None, changed=False,
            problems=problems, retried=retried, calls=calls,
            prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            seconds=seconds, version_before=version_before,
            version_after=store.version)
