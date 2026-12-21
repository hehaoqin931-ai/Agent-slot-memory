"""Public observations, verified receipts and the common memory contract."""
from dataclasses import asdict, dataclass
import json
import re
from typing import Protocol

from .schemas import CRAFTER_ACTIONS

DIRECTIONS = ("north", "south", "east", "west")
VISUAL_VOCAB = (
    "grass", "water", "sand", "path", "lava", "tree", "stone", "coal", "iron",
    "diamond", "plant", "unknown", "table", "furnace", "cow", "zombie", "skeleton", "arrow",
)
_FORBIDDEN_EVIDENCE = re.compile(
    r"player_pos|\b(?:position|pos)\s*[:=]|[\[(]\s*[+-]?\d+\s*,\s*[+-]?\d+\s*[\])]"
    r"|<\s*/?\s*memory_evidence\b|\b(?:suggested|recommended|best|next)[ _-]+(?:action|plan)\b"
    r"|^\s*(?:avoid|always|never|use|try|choose|gather|collect|craft|move)\s+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Frame:
    image_b64: str
    action_taken: str | None = None
    action_outcome: str | None = None


@dataclass(frozen=True)
class ActorObservation:
    episode_id: int
    step_id: int
    frames: tuple[Frame, ...]
    stats: dict[str, int]
    inventory: dict[str, int]
    achievements: dict[str, int]
    legal_actions: tuple[str, ...] = tuple(CRAFTER_ACTIONS)

    @property
    def address(self):
        return self.episode_id, self.step_id


@dataclass(frozen=True)
class AuditRecord:
    episode_id: int
    step_id: int
    seed: int
    player_pos: tuple[int, int]
    action_effective: bool | None = None


@dataclass(frozen=True)
class PerceptionOutput:
    facing_dir: str
    facing_tile: str
    adjacent: dict[str, str]
    nearby_visible: tuple[str, ...]
    analysis: str

    def signature(self):
        neighbors = " ".join(f"{direction}:{self.adjacent[direction]}" for direction in DIRECTIONS)
        return f"{self.facing_dir} front:{self.facing_tile} {neighbors} nearby:{','.join(self.nearby_visible)}"

    def query(self):
        return f"{self.signature()} {self.analysis}"


@dataclass(frozen=True)
class StepTransitionFeedback:
    prev_obs: ActorObservation
    prev_perception: PerceptionOutput
    action_name: str
    next_obs: ActorObservation
    next_perception: PerceptionOutput
    reward: float
    done: bool
    verified_summary: str
    action_effective: bool
    stats_delta: dict[str, int]
    inventory_delta: dict[str, int]
    new_achievements: tuple[str, ...]
    recalled_memory_ids: tuple[str, ...] = ()

    def receipt(self):
        return {
            "episode_id": self.prev_obs.episode_id,
            "step_id": self.prev_obs.step_id,
            "action": self.action_name,
            "summary": self.verified_summary,
            "effective": self.action_effective,
        }


class UnifiedMemoryBackend(Protocol):
    name: str

    def reset(self, *, clear_all: bool) -> None: ...
    def build_local_evidence(self, obs, perception) -> list[dict]: ...
    def search(self, obs, perception, query, top_k) -> list[dict]: ...
    def rollout(self, obs, perception, sequences, depth) -> list[dict]: ...
    def write_and_maintain(self, feedback: StepTransitionFeedback) -> None: ...
    def on_episode_end(self, episode_id, trajectory, metrics) -> dict: ...


def perception_json(perception: PerceptionOutput) -> str:
    return json.dumps(asdict(perception), ensure_ascii=False)


def evidence_safe(value: str) -> bool:
    return _FORBIDDEN_EVIDENCE.search(value) is None


def _safe_values(value):
    if isinstance(value, str):
        return evidence_safe(value)
    if isinstance(value, dict):
        return all(str(key).casefold() not in {"pos", "position", "coordinates", "player_pos"}
                   and evidence_safe(str(key)) and _safe_values(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return all(_safe_values(item) for item in value)
    return True


def evidence_block(rows, budget, count_tokens):
    """Render whole records and account for the exact message payload."""
    if not rows:
        return "", 0, ()
    kept = []
    recalled = []
    for row in rows:
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        if not evidence_safe(line) or not _safe_values(row):
            continue
        trial = "<MEMORY_EVIDENCE>\n" + "\n".join([*kept, line]) + "\n</MEMORY_EVIDENCE>"
        if count_tokens(trial) <= budget:
            kept.append(line)
            if isinstance(row.get("memory_id"), str):
                recalled.append(row["memory_id"])
    if not kept:
        return "", 0, ()
    block = "<MEMORY_EVIDENCE>\n" + "\n".join(kept) + "\n</MEMORY_EVIDENCE>"
    return block, count_tokens(block), tuple(recalled)
