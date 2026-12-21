"""Episode history for the memory baseline (spec §2).

A frame ``o_i`` and the action ``a_i`` that was accepted by the environment
form a transition ``T_i = (i, o_i, a_i, i+1, o_{i+1})``. At decision time ``t``
the actor sees frames ``o_m..o_t`` with ``m = max(0, t-3)`` and the executed
actions ``a_m..a_{t-1}``; nothing else from the simulator reaches it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


def frame_sha1(frame: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(frame, np.uint8).tobytes()).hexdigest()


@dataclass(frozen=True)
class Frame:
    index: int
    image: np.ndarray
    sha1: str


@dataclass(frozen=True)
class Window:
    """The actor's recent input: frames ``frames`` and actions between them."""

    first_index: int
    frames: tuple[Frame, ...]
    actions: tuple[str, ...]
    feedbacks: tuple[dict | None, ...] = ()

    @property
    def last_index(self) -> int:
        return self.frames[-1].index

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(frame.index for frame in self.frames)


class History:
    def __init__(self):
        self.frames: list[Frame] = []
        self.actions: list[str] = []
        self.feedbacks: list[dict | None] = []

    def start(self, frame: np.ndarray) -> None:
        if self.frames or self.actions:
            raise RuntimeError("history already started")
        self.frames.append(Frame(index=0, image=frame, sha1=frame_sha1(frame)))

    def append(self, action_name: str, frame: np.ndarray,
               feedback: dict | None = None) -> None:
        if len(self.actions) != len(self.frames) - 1:
            raise RuntimeError("actions must be recorded one per accepted env step")
        if len(self.feedbacks) != len(self.actions):
            raise RuntimeError("feedback must be recorded one per accepted env step")
        self.actions.append(action_name)
        self.feedbacks.append(feedback)
        self.frames.append(Frame(index=len(self.frames), image=frame,
                                 sha1=frame_sha1(frame)))

    @property
    def t(self) -> int:
        return len(self.frames) - 1

    def window(self, max_frames: int = 4) -> Window:
        if not self.frames:
            raise RuntimeError("empty history")
        m = max(0, self.t - (max_frames - 1))
        return Window(first_index=m, frames=tuple(self.frames[m:self.t + 1]),
                      actions=tuple(self.actions[m:self.t]),
                      feedbacks=tuple(self.feedbacks[m:self.t]))

    def transition_actions(self, start: int, end: int) -> list[str]:
        """Executed actions ``a_i`` for transitions ``T_i`` with ``i`` in [start, end)."""
        return list(self.actions[start:end])

    def transition_feedbacks(self, start: int, end: int) -> list[dict | None]:
        """env_feedback for the same transitions as ``transition_actions``."""
        return list(self.feedbacks[start:end])

    def frames_between(self, start: int, end_frame: int) -> list[Frame]:
        """Frames ``o_start .. o_end_frame`` inclusive (end_frame = batch end)."""
        return list(self.frames[start:end_frame + 1])

    @classmethod
    def from_trace(cls, images, actions, feedbacks=None) -> "History":
        """Rebuild a history from a recorded trace (offline replay / tests)."""
        images = list(images)
        actions = list(actions)
        feedbacks = list(feedbacks) if feedbacks is not None else [None] * len(actions)
        if len(actions) != len(images) - 1:
            raise ValueError("trace needs len(actions) == len(images) - 1")
        if len(feedbacks) != len(actions):
            raise ValueError("trace needs one feedback entry per action")
        history = cls()
        history.start(images[0])
        for name, image, feedback in zip(actions, images[1:], feedbacks):
            history.append(name, image, feedback=feedback)
        return history
