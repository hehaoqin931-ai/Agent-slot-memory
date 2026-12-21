"""Write-trigger scheduling (spec §4).

The cursor ``next_transition_to_write`` only moves on commit or skip. At each
decision the writable interval is the transitions ``[cursor, m)`` where ``m``
is the first window frame: a transition is writable once its start frame has
left the window. Its result frame may still be the earliest window frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .nav_memory import Batch
from .nav_prompts import EVENT_TYPES


@dataclass(frozen=True)
class Selection:
    batch: Batch
    trigger: str                      # "k" or "event"
    events: tuple[dict, ...] = ()


@dataclass
class MemoryScheduler:
    k: int = 4
    events_enabled: bool = False
    cursor: int = 0
    queued: list[dict] = field(default_factory=list)
    consumed: set[tuple[str, int]] = field(default_factory=set)

    def __post_init__(self):
        if self.k < 1:
            raise ValueError("k must be >= 1")

    @property
    def pending(self, first_window_frame: int) -> range:
        return range(self.cursor, max(self.cursor, first_window_frame))

    def offer_events(self, events, allowed_frames) -> list[dict]:
        """Queue events whose evidence lies in this request's frames.

        Returns the accepted events; rejected or duplicate ones are dropped.
        """
        if not self.events_enabled:
            return []
        allowed = set(allowed_frames)
        accepted = []
        for event in events or ():
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            frame = event.get("support_end_frame")
            if kind not in EVENT_TYPES or not isinstance(frame, int):
                continue
            if frame not in allowed:
                continue
            key = (kind, frame)
            if key in self.consumed or any(
                    (item["type"], item["support_end_frame"]) == key
                    for item in self.queued):
                continue
            item = {"type": kind, "support_end_frame": frame}
            self.queued.append(item)
            accepted.append(item)
        return accepted

    @staticmethod
    def bind_transition(event: dict) -> int:
        """Transition that carries the event evidence (spec §4, initial-frame rule)."""
        frame = int(event["support_end_frame"])
        return 0 if frame == 0 else frame - 1

    def select(self, first_window_frame: int) -> Selection | None:
        """Pick the batch to write before this actor request, if any."""
        if first_window_frame - self.cursor >= self.k:
            batch = Batch(self.cursor, self.cursor + self.k)
            return Selection(batch=batch, trigger="k")
        if self.events_enabled and self.queued:
            ready = [event for event in self.queued
                     if self.cursor <= self.bind_transition(event) < first_window_frame]
            if ready:
                ready.sort(key=self.bind_transition)
                batch = Batch(self.cursor, first_window_frame)
                return Selection(batch=batch, trigger="event",
                                 events=tuple(ready))
        return None

    def advance(self, selection: Selection) -> None:
        """Mark a commit or skip: move the cursor and drop covered events."""
        end = selection.batch.end_frame
        self.cursor = end
        kept = []
        for event in self.queued:
            frame = event["support_end_frame"]
            if frame <= end:
                self.consumed.add((event["type"], frame))
            else:
                kept.append(event)
        self.queued = kept

    def reset(self) -> None:
        self.cursor = 0
        self.queued.clear()
        self.consumed.clear()
