"""Strict one-line JSON action parser."""

from __future__ import annotations

import json
import re

# Literal strings small models echo instead of issuing a command.
PLACEHOLDER_ACTIONS = {
    "one environment command",
    "environment command",
    "the command",
    "your command",
    "a command",
    "command",
    "action",
    "...",
    "…",
}
_ANGLE_PLACEHOLDER = re.compile(r"^<[^<>]{1,60}>$")
_FENCE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\n?(.*?)\n?[ \t]*```$", re.DOTALL)


class ActionParseError(ValueError):
    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind
        self.detail = detail


def _normalize_command(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip(".")


def parse_action(
    text: str | None,
    admissible: list[str] | None = None,
    strip_fence: bool = False,
    reject_placeholder: bool = False,
    normalize_admissible: bool = False,
) -> str:
    """Return the command from ``{"action": "..."}``.

    Only the final answer is parsed. Extra fields, arrays, multiple objects,
    code fences and commands containing newlines are rejected.

    The three keyword guards are opt-in for prompt v2: strip one surrounding
    markdown fence, reject echoed placeholder actions, and accept an admissible
    command that differs only in case, spacing or a trailing period (returning
    the canonical spelling from the list).
    """
    if text is None:
        raise ActionParseError("empty", "final_text is None")
    stripped = text.strip()
    if strip_fence and stripped:
        match = _FENCE.match(stripped)
        if match:
            stripped = match.group(1).strip()
    if not stripped:
        raise ActionParseError("empty", "final_text is blank")
    if "\n" in stripped or "\r" in stripped:
        raise ActionParseError("multi_line", "final_text must be one line")
    if not stripped.startswith("{") or not stripped.endswith("}"):
        raise ActionParseError("not_json_object", "final_text is not a single JSON object")
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ActionParseError("not_json", str(exc)) from exc
    if not isinstance(payload, dict):
        raise ActionParseError("not_object", f"got {type(payload).__name__}")
    keys = set(payload)
    if keys != {"action"}:
        raise ActionParseError("extra_fields", f"keys={sorted(keys)}")
    action = payload["action"]
    if not isinstance(action, str):
        raise ActionParseError("not_string", f"action is {type(action).__name__}")
    action = action.strip()
    if not action:
        raise ActionParseError("empty_action", "action is blank")
    if "\n" in action or "\r" in action:
        raise ActionParseError("newline_in_action", "action contains a newline")
    if reject_placeholder:
        lowered = _normalize_command(action)
        if lowered in PLACEHOLDER_ACTIONS:
            raise ActionParseError("placeholder", action)
        if _ANGLE_PLACEHOLDER.match(lowered):
            raise ActionParseError("placeholder", action)
    if admissible is not None:
        allowed = {item.strip() for item in admissible}
        if action in allowed:
            return action
        if normalize_admissible:
            for item in admissible:
                if _normalize_command(item) == _normalize_command(action):
                    return item.strip()
        raise ActionParseError("not_admissible", action)
    return action


def parse_json_object(text: str | None) -> dict:
    """Parse a JSON object for the memory writer (multi-line allowed)."""
    if text is None or not text.strip():
        raise ActionParseError("empty", "snapshot text is blank")
    try:
        payload = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise ActionParseError("not_json", str(exc)) from exc
    if not isinstance(payload, dict):
        raise ActionParseError("not_object", f"got {type(payload).__name__}")
    return payload
