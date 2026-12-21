"""Cross-window text memory: scheduler, writer and strict snapshot validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..contracts import Transition
from .parsing import ActionParseError, parse_json_object
from .policy import Policy
from .prompts import build_memory_messages

SNAPSHOT_SCHEMA = {
    "through_step": "integer action index of the last processed transition",
    "known_facts": [
        {
            "subject": "object or location",
            "relation": "location|held|open|closed|on|off|temperature|...",
            "value": "observed value",
            "status": "observed|tentative",
            "evidence_steps": ["action indices"],
        }
    ],
    "completed_subgoals": [
        {"cue": "short subgoal", "status": "observed|tentative", "evidence_steps": ["action indices"]}
    ],
    "tested_actions": [
        {
            "command": "command text",
            "context": "relevant state",
            "outcome": "observed result",
            "evidence_steps": ["action indices"],
        }
    ],
    "open_questions": [{"question": "unknown or conflicting point", "evidence_steps": ["action indices"]}],
}

_FACT_KEYS = {"subject", "relation", "value", "status", "evidence_steps"}
_SUBGOAL_KEYS = {"cue", "status", "evidence_steps"}
_TESTED_KEYS = {"command", "context", "outcome", "evidence_steps"}
_QUESTION_KEYS = {"question", "evidence_steps"}
_TOP_KEYS = {"through_step", "known_facts", "completed_subgoals", "tested_actions", "open_questions"}


class SnapshotError(ValueError):
    pass


def snapshot_evidence_steps(snapshot: dict | None) -> set[int]:
    if not snapshot:
        return set()
    steps: set[int] = set()
    for key in ("known_facts", "completed_subgoals", "tested_actions", "open_questions"):
        for item in snapshot.get(key) or []:
            if isinstance(item, dict):
                steps.update(int(step) for step in item.get("evidence_steps") or [])
    return steps


def _check_evidence(item: dict, allowed: set[int], where: str) -> None:
    evidence = item.get("evidence_steps")
    if not isinstance(evidence, list) or not all(isinstance(step, int) for step in evidence):
        raise SnapshotError(f"{where}.evidence_steps must be a list of integers")
    unknown = set(evidence) - allowed
    if unknown:
        raise SnapshotError(f"{where}.evidence_steps cites unknown steps {sorted(unknown)}")


def validate_snapshot(
    snapshot: dict,
    allowed_steps: set[int],
    max_tokens: int,
) -> dict:
    if not isinstance(snapshot, dict):
        raise SnapshotError("snapshot is not an object")
    if set(snapshot) != _TOP_KEYS:
        raise SnapshotError(f"snapshot keys must be {sorted(_TOP_KEYS)}, got {sorted(snapshot)}")
    through = snapshot.get("through_step")
    if not isinstance(through, int) or isinstance(through, bool):
        raise SnapshotError("through_step must be an integer")
    if through not in allowed_steps:
        raise SnapshotError(f"through_step {through} is outside the processed range")
    for key, item_keys in (
        ("known_facts", _FACT_KEYS),
        ("completed_subgoals", _SUBGOAL_KEYS),
        ("tested_actions", _TESTED_KEYS),
        ("open_questions", _QUESTION_KEYS),
    ):
        items = snapshot.get(key)
        if not isinstance(items, list):
            raise SnapshotError(f"{key} must be a list")
        for index, item in enumerate(items):
            if not isinstance(item, dict) or set(item) != item_keys:
                raise SnapshotError(f"{key}[{index}] must have keys {sorted(item_keys)}")
            if "status" in item_keys and item["status"] not in {"observed", "tentative"}:
                raise SnapshotError(f"{key}[{index}].status must be observed|tentative")
            _check_evidence(item, allowed_steps, f"{key}[{index}]")
    estimated = max(1, len(json.dumps(snapshot, ensure_ascii=False)) // 4)
    if estimated > max_tokens:
        raise SnapshotError(f"snapshot too long: ~{estimated} tokens > {max_tokens}")
    return snapshot


@dataclass
class MemoryScheduler:
    window: int = 8
    batch: int = 4
    cursor: int = 0

    def due(self, consumed: int) -> tuple[int, int] | None:
        end = consumed - self.window
        if end - self.cursor >= self.batch:
            return self.cursor + 1, end
        return None

    def advance(self, end: int) -> None:
        self.cursor = max(self.cursor, end)


@dataclass
class MemoryState:
    snapshot: dict | None = None
    scheduler: MemoryScheduler = field(default_factory=MemoryScheduler)
    written: int = 0
    skipped: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    failures: int = 0


class MemoryWriter:
    def __init__(self, policy: Policy, max_tokens: int = 1024) -> None:
        self.policy = policy
        self.max_tokens = max_tokens

    def write(
        self,
        task_text: str,
        previous: dict | None,
        transitions: list[Transition],
        batch_range: tuple[int, int],
    ) -> tuple[dict | None, str | None]:
        first, last = batch_range
        batch = [t for t in transitions if first <= t.step <= last]
        if not batch:
            return previous, "empty batch"
        allowed = set(range(first, last + 1)) | snapshot_evidence_steps(previous)
        payload = [
            {"step": t.step, "command": t.command, "observation": t.observation} for t in batch
        ]
        messages = build_memory_messages(
            task_text, previous, payload, SNAPSHOT_SCHEMA, self.max_tokens
        )
        error = "not attempted"
        for attempt in range(2):
            result = self.policy.generate(messages)
            try:
                parsed = parse_json_object(result.final_text)
                return validate_snapshot(parsed, allowed, self.max_tokens), None
            except (ActionParseError, SnapshotError) as exc:
                error = f"attempt {attempt + 1}: {exc}"
                messages = messages + [
                    {
                        "role": "user",
                        "content": "Return only the corrected JSON object; no prose.",
                    }
                ]
        return previous, error
