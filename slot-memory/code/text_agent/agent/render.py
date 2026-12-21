"""Render the actor's recent-transition window."""

from __future__ import annotations

from ..contracts import Transition


def render_recent(
    history: list[Transition],
    current_observation: str,
    window: int = 8,
    empty_text: str | None = None,
) -> str:
    """Render the last ``window`` transitions with the live observation marked.

    The most recent command is kept, but its result is replaced by the current
    observation so stale text is never presented as the live state.
    """
    if not history:
        if empty_text is not None:
            return empty_text
        return f"Step 0 (initial observation)\nObserved result: {current_observation}"

    recent = history[-window:]
    blocks: list[str] = []
    for transition in recent[:-1]:
        blocks.append(
            f"Step {transition.step}\n"
            f"Executed command: {transition.command}\n"
            f"Observed result: {transition.observation}"
        )
    last = recent[-1]
    blocks.append(
        f"Step {last.step} (current observation)\n"
        f"Executed command: {last.command}\n"
        f"Observed result: {current_observation}"
    )
    return "\n\n".join(blocks)
