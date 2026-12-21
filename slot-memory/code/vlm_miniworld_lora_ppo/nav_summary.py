"""Fixed-format summary memory.

The summariser rewrites four labelled sections after every batch of
transitions. ``canonical_summary`` enforces the format: sections keep a fixed
order, each value is capped and the whole text never exceeds ``max_chars``, so
the actor always receives the same shape and a bounded amount of text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SECTIONS = ("goal", "map", "tried", "next")
UNKNOWN = "unknown"

_SECTION = re.compile(r"(?:^|[;\n]|\s-\s)\s*(?:[-*]|\d+[.)])?\s*"
                      r"(goal|map|tried|next)\s*[:=]\s*",
                      re.IGNORECASE | re.MULTILINE)


class SummaryError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class SummaryConfig:
    max_chars: int = 600
    section_chars: int = 140
    max_new_tokens: int = 256

    @property
    def budget(self) -> int:
        """Per-section cap that keeps the joined text within ``max_chars``."""
        overhead = len(": ; ") * len(SECTIONS) + sum(len(name) for name in SECTIONS)
        return max(16, min(self.section_chars, (self.max_chars - overhead) // len(SECTIONS)))


def _clean(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip(" \t\"'`")
    return value or UNKNOWN


def _cap(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    cut = value[:max(1, limit - 1)]
    space = cut.rfind(" ")
    if space >= limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:.") + "…"


def parse_sections(text: str) -> dict[str, str]:
    """Labelled section values found in one reply (fences and bullets tolerated)."""
    text = text.replace("```", "")
    matches = list(_SECTION.finditer(text))
    found: dict[str, str] = {}
    for position, match in enumerate(matches):
        end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
        key = match.group(1).lower()
        if key in found:
            continue
        value = text[match.end():end].strip().strip(";").strip()
        found[key] = value
    return found


def canonical_summary(text: str, cfg: SummaryConfig,
                      previous: str | None = None) -> str:
    """Fixed-order summary; a section with no evidence falls back to ``unknown``.

    Missing sections are carried over from ``previous`` when it has them, so a
    short reply never erases memory the agent already committed.
    """
    found = parse_sections(text)
    if not found and not previous:
        raise SummaryError(["reply has no goal/map/tried/next sections"])
    carried = parse_sections(previous or "")
    parts = []
    for name in SECTIONS:
        value = _clean(found.get(name) or carried.get(name) or UNKNOWN)
        parts.append(f"{name}: {_cap(value, cfg.budget)}")
    summary = "; ".join(parts)
    if len(summary) > cfg.max_chars:
        summary = _cap(summary, cfg.max_chars)
    return summary


@dataclass
class SummaryStore:
    cfg: SummaryConfig
    text: str = ""
    version: int = 0

    def apply(self, raw: str) -> tuple[str, bool]:
        candidate = canonical_summary(raw, self.cfg, previous=self.text)
        changed = candidate != self.text
        if changed:
            self.text = candidate
            self.version += 1
        return candidate, changed