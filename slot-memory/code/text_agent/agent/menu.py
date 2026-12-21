"""Compact, grouped command menu built from the environment's valid-command list.

ScienceWorld answers each step with the cross-product of its grammar templates
and every object in scope (`connect agent to <object>`, `use lighter on
<object>`, `move <object> to <room>`, ...). Rendering that list verbatim costs
0.5-3k prompt tokens per step, is dominated by permutations no planner would
issue, and carries malformed entries such as `wait1`. This module keeps only
well-formed lines that are relevant to the task text, the fixed scene and the
recent observations, groups them by intent, and caps the result.

The menu is a hint, not a whitelist: the admissible-menu action mode parses the
reply normally, so a command outside the menu still runs.
"""

from __future__ import annotations

import re

MAX_MENU_LINES = 60
MAX_LINE_CHARS = 80

GROUP_CAPS = {
    "move": 12,
    "inspect": 8,
    "act": 6,
    "focus": 4,
    "use": 4,
    "other": 3,
}
GROUP_ORDER = ("move", "inspect", "act", "focus", "use", "other")

_SINGLE_WORD_OK = {"inventory", "look", "wait"}
_DROP_VERBS = {"task", "reset", "help"}
_ACT_VERBS = {"take", "pick", "move", "put", "open", "close", "activate", "deactivate"}
_USE_VERBS = {"use", "heat", "cool", "mix", "pour", "dunk", "eat", "connect", "disconnect"}

_ROOMS = {
    "kitchen",
    "bedroom",
    "bathroom",
    "hallway",
    "outside",
    "greenhouse",
    "workshop",
    "living room",
    "art studio",
    "foundry",
    "garden",
    "barn",
    "bedroom",
}
_ROOM_PATTERNS = (
    re.compile(r"This room is called the ([a-z]+(?: [a-z]+)?)\.", re.IGNORECASE),
    re.compile(r"door to the ([a-z]+(?: [a-z]+)?)\b", re.IGNORECASE),
    re.compile(r"You move to the ([a-z]+(?: [a-z]+)?)\.", re.IGNORECASE),
)
_GLUED_DIGIT = re.compile(r"[a-z]\d")
_WORD = re.compile(r"[a-z]+")
_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "from", "into", "of", "with",
    "and", "or", "is", "it", "its", "be", "been", "you", "your", "this",
    "that", "there", "here", "under", "for", "as", "by",
}

HEADER = "Menu of commands that currently apply (relevant subset; not exhaustive):"
FOOTER = (
    "Pick a menu line when it fits the next step; otherwise issue any command "
    "from the grammar."
)
EMPTY_MENU = "Menu: no candidate commands; issue any command from the grammar."


def _normalize(line: str) -> str:
    return re.sub(r"\s+", " ", str(line).strip().lower()).rstrip(".")


normalize = _normalize


def sanitize(commands: list[str] | None) -> list[str]:
    """Drop malformed, duplicated and pseudo commands."""
    if not commands:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for raw in commands:
        line = _normalize(raw)
        if not line or len(line) > MAX_LINE_CHARS:
            continue
        if _GLUED_DIGIT.search(line):  # `wait1`, `go to kitchen2`
            continue
        if " containing nothing" in line:  # empty-container permutations
            continue
        words = line.split()
        if len(words) == 1 and line not in _SINGLE_WORD_OK:
            continue
        if words[0] in _DROP_VERBS:
            continue
        if line.startswith("connect agent") or line.startswith("disconnect agent"):
            continue
        if line.startswith("go to door"):
            continue
        if line in seen:
            continue
        seen.add(line)
        out.append(line)
    return out


def rooms_in(context: str) -> set[str]:
    found: set[str] = set()
    for pattern in _ROOM_PATTERNS:
        for match in pattern.findall(context or ""):
            name = " ".join(match.lower().split())
            if name in _ROOMS:
                found.add(name)
    return found


def _group(line: str) -> str:
    verb = line.split()[0]
    if verb == "go" or line.startswith(("open door", "close door")):
        return "move"
    if line.startswith(("look", "inventory", "wait")):
        return "inspect"
    if verb in _ACT_VERBS:
        return "act"
    if line.startswith("focus"):
        return "focus"
    if verb in _USE_VERBS:
        return "use"
    return "other"


def _overlap(line: str, weights: dict[str, int], focus: str) -> int:
    phrase = " ".join(line.split()[1:])
    score = sum(
        weights.get(word, 0)
        for word in _WORD.findall(phrase)
        if word not in _STOPWORDS
    )
    if phrase and focus and phrase in focus:
        score += 3
    return score


def _focus_overlap(line: str, focus_tokens: set[str], focus: str) -> int:
    phrase = " ".join(line.split()[1:])
    score = sum(
        1
        for word in _WORD.findall(phrase)
        if word not in _STOPWORDS and word in focus_tokens
    )
    if phrase and focus and phrase in focus:
        score += 3
    return score


_ESSENTIAL = {"look around", "inventory", "wait"}


def _relevant(line: str, group: str, rooms: set[str], tokens: set[str], focus: str) -> bool:
    if line in _ESSENTIAL or group == "move":
        return True
    if "agent" in line.split():
        return False
    for room in rooms:
        if room in line:
            return False
    if len(focus.split()) >= 5:
        words = {word for word in _WORD.findall(line) if word not in _STOPWORDS}
        if not words & tokens:
            return False
    return True


def _token_weights(context: str, focus: str) -> dict[str, int]:
    weights: dict[str, int] = {}
    for word in _WORD.findall((context or "").lower()):
        if word in _STOPWORDS:
            continue
        weights[word] = max(weights.get(word, 0), 1)
    for word in _WORD.findall((focus or "").lower()):
        if word in _STOPWORDS:
            continue
        weights[word] = 3
    return weights


_STOP_BOUNDARY = {"to", "from", "in", "on", "into", "with", "at", "under"}


def _head(line: str) -> tuple[str, str]:
    words = line.split()
    rest = words[1:]
    for index, word in enumerate(rest):
        if word in _STOP_BOUNDARY:
            rest = rest[:index]
            break
    return words[0], " ".join(rest)


def select(
    commands: list[str] | None, context: str, focus: str = ""
) -> dict[str, list[str]]:
    """Sanitize, filter, rank and cap. Returns group -> ordered lines.

    ``context`` is the full visible state (task, scene, recent); ``focus`` is the
    task plus recent observations, whose words rank above scene-only words.
    Action lines (act/focus/use/other) are kept only when they mention a word
    from the task or recent observations; otherwise the state list's cross
    product would flood the menu with grammatical but pointless permutations.
    """
    lines = sanitize(commands)
    weights = _token_weights(context, focus)
    tokens = set(weights)
    focus_tokens = {
        word for word in _WORD.findall((focus or "").lower()) if word not in _STOPWORDS
    }
    rooms = rooms_in(context)
    buckets: dict[str, list[tuple[int, str]]] = {name: [] for name in GROUP_ORDER}
    for index, line in enumerate(lines):
        group = _group(line)
        if not _relevant(line, group, rooms, tokens, focus):
            continue
        overlap = _overlap(line, weights, focus)
        if group in ("act", "focus", "use", "other") and _focus_overlap(
            line, focus_tokens, focus
        ) <= 0:
            continue
        buckets[group].append((-overlap, index, line))
    selected: dict[str, list[str]] = {}
    for name in GROUP_ORDER:
        ordered = [line for _, _, line in sorted(buckets[name])]
        if name == "inspect":
            essential = [line for line in ordered if line in _ESSENTIAL]
            ordered = essential + [line for line in ordered if line not in _ESSENTIAL]
        elif name in ("act", "focus", "use", "other"):
            # One example per verb+object; the environment's list repeats each
            # object for every destination it could be paired with.
            seen_heads: set[tuple[str, str]] = set()
            deduped: list[str] = []
            for line in ordered:
                head = _head(line)
                if head in seen_heads:
                    continue
                seen_heads.add(head)
                deduped.append(line)
            ordered = deduped
        selected[name] = ordered[: GROUP_CAPS[name]]
    return selected


def render_selected(groups: dict[str, list[str]], max_lines: int = MAX_MENU_LINES) -> str:
    body: list[str] = []
    for name in GROUP_ORDER:
        items = groups.get(name) or []
        if not items:
            continue
        body.append(f"[{name}]")
        body.extend(items)
    if not body:
        return EMPTY_MENU
    body = body[:max_lines]
    return "\n".join([HEADER, *body, FOOTER])


def render_menu(
    commands: list[str] | None,
    context: str,
    max_lines: int = MAX_MENU_LINES,
    focus: str = "",
) -> str:
    """Render the menu block embedded in the actor user message."""
    return render_selected(select(commands, context, focus), max_lines)
