"""Optional execution state for one episode (decomposed decision prompt).

The state is a text block offered to the actor next to the memory snapshot.
The program owns ``subgoal_id`` and ``steps_on_subgoal``; the actor proposes the
phase, the target cue, the reference frame, the completion condition and the
expected change. This block never touches the memory snapshot: it cannot mark a
place visited or an opening traversed. A new episode starts from ``reset`` and
nothing is carried across episodes.
"""
from __future__ import annotations

from dataclasses import dataclass

from .nav_prompts import PHASES

STATUSES = ("continue", "new", "done")


@dataclass
class ExecutionState:
    active: bool = False
    subgoal_id: int = 0
    phase: str | None = None
    target_cue: str = ""
    ref_frame: int | None = None
    completion_condition: str = ""
    expected_change: str = ""
    steps_on_subgoal: int = 0
    starts: int = 0

    def reset(self) -> None:
        self.active = False
        self.subgoal_id = 0
        self.phase = None
        self.target_cue = ""
        self.ref_frame = None
        self.completion_condition = ""
        self.expected_change = ""
        self.steps_on_subgoal = 0
        self.starts = 0

    def snapshot(self) -> dict:
        return {
            "phase": self.phase,
            "subgoal_active": self.active,
            "subgoal_id": self.subgoal_id,
            "target_cue": self.target_cue,
            "ref_frame": self.ref_frame,
            "completion_condition": self.completion_condition,
            "expected_change": self.expected_change,
            "steps_on_subgoal": self.steps_on_subgoal,
        }

    def update(self, phase: str | None, subgoal: dict | None) -> None:
        """Apply one accepted decision; call once per executed environment step."""
        if phase in PHASES:
            self.phase = phase
        if subgoal is None:
            return
        status = subgoal.get("status")
        if status not in STATUSES:
            return
        if status == "done":
            self.active = False
            self.steps_on_subgoal = 0
            self.target_cue = ""
            self.ref_frame = None
            self.completion_condition = ""
            self.expected_change = ""
            return
        if status == "new" or not self.active:
            self.subgoal_id += 1
            self.starts += 1
            self.steps_on_subgoal = 0
            self.active = True
        for key in ("target_cue", "completion_condition", "expected_change"):
            value = subgoal.get(key)
            if isinstance(value, str) and value:
                setattr(self, key, value[:120])
        if isinstance(subgoal.get("ref_frame"), int) and not isinstance(
                subgoal.get("ref_frame"), bool):
            self.ref_frame = subgoal["ref_frame"]
        self.steps_on_subgoal += 1
