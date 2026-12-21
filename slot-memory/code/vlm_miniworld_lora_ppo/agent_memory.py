"""Summariser-driven episode memory for the long-horizon frozen-VLM agent.

Two calls share one frozen checkpoint: the actor picks an action from
``task prompt + memory + recent rounds + current frame``; the summariser folds
the rounds that are about to leave that window into a structured JSON memory
that *replaces* the previous one. Nothing here trains anything, and nothing
here reads simulator truth: the summariser only sees images, the actor's own
short summaries, executed actions and public feedback.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np

ACTIONS = {"left": 0, "right": 1, "forward": 2}
ACTION_NAMES = ("left", "right", "forward")

MEMORY_KEYS = (
    "goal_status",
    "current_belief",
    "landmarks",
    "topological_edges",
    "visited_or_tested",
    "frontiers",
    "failed_actions_and_corrections",
    "uncertainties",
    "supersedes_steps",
)
LIST_KEYS = (
    "landmarks",
    "topological_edges",
    "visited_or_tested",
    "frontiers",
    "failed_actions_and_corrections",
    "uncertainties",
    "supersedes_steps",
)

ACTOR_SYSTEM = (
    "You are a robot navigating a fixed maze of square rooms in first person. "
    "Actions: left = turn 15 degrees left, right = turn 15 degrees right, "
    "forward = move 0.15 metres. A red box is hidden somewhere in the maze; "
    "explore until you see it, then walk to it. "
    "Reply with exactly one JSON object and nothing else:\n"
    '{"observation_summary": "what is directly visible now, at most two sentences", '
    '"belief_update": "state judgement merged with earlier memory; mark uncertainty", '
    '"decision_note": "why this action, at most one sentence", '
    '"action": "left"}\n'
    '`action` must be exactly one of "left", "right", "forward".'
)

SUMMARIZER_SYSTEM = (
    "You maintain a compact memory of a robot's maze episode. You receive the "
    "previous memory JSON and a block of completed rounds: the image the robot "
    "saw, the robot's own short summary, the action it executed and the public "
    "environment feedback. Return ONLY the updated memory JSON object with these "
    "keys: goal_status, current_belief, landmarks, topological_edges, "
    "visited_or_tested, frontiers, failed_actions_and_corrections, uncertainties, "
    "supersedes_steps. Rules: keep only what still helps a decision; drop what "
    "later evidence contradicts; never present a plan as an executed fact; never "
    "invent a coordinate you were not given; mark every entry as observed or "
    "inferred, with a confidence and the step it came from; keep every list to "
    "at most eight entries."
)


def empty_memory() -> dict:
    return {
        "goal_status": {"state": "unseen", "evidence_steps": []},
        "current_belief": {"description": "", "confidence": 0.0, "source_steps": []},
        "landmarks": [],
        "topological_edges": [],
        "visited_or_tested": [],
        "frontiers": [],
        "failed_actions_and_corrections": [],
        "uncertainties": [],
        "supersedes_steps": [],
    }


@dataclass(frozen=True)
class MemoryConfig:
    window_rounds: int = 4
    compress_every: int = 8
    actor_max_new_tokens: int = 160
    summarizer_max_new_tokens: int = 512
    context_token_budget: int = 4096
    memory_token_cap: int = 512
    list_cap: int = 8
    string_cap: int = 160
    raw_output_chars: int = 240


@dataclass
class Round:
    step: int
    frame: np.ndarray
    obs_sha1: str
    raw_output: str
    action: int
    action_name: str
    feedback: dict
    observation_summary: str = ""


@dataclass
class ActorResponse:
    raw: str
    action: int
    action_name: str
    payload: dict | None
    repaired: bool
    parse_ok: bool
    prompt_tokens: int
    output_tokens: int
    seconds: float


class Backend(Protocol):
    def generate_batch(self, batch: Sequence[tuple[list[dict], list[np.ndarray]]],
                       max_new_tokens: int) -> list[Any]: ...

    def count_tokens(self, text: str) -> int: ...


def obs_sha1(frame: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(frame, np.uint8).tobytes()).hexdigest()


# -- parsing --------------------------------------------------------------
def extract_json(text: str) -> dict | None:
    """Return the first balanced JSON object in ``text`` (fences tolerated)."""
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
                        return payload
                    break
        start = text.find("{", start + 1)
    return None


def parse_action(payload: dict | None, raw: str = "") -> tuple[int, str] | None:
    """Map the schema's action string (digits tolerated) to the env enum."""
    candidates = []
    if isinstance(payload, dict):
        candidates.append(payload.get("action"))
    candidates.append(raw.strip())
    for value in candidates:
        if not isinstance(value, str):
            if isinstance(value, int) and 0 <= value <= 2:
                return value, ACTION_NAMES[value]
            continue
        key = value.strip().strip('"').strip(".").lower()
        if key in ACTIONS:
            return ACTIONS[key], key
        if key in ("0", "1", "2"):
            return int(key), ACTION_NAMES[int(key)]
    return None


def sanitise_memory(payload: Any, cfg: MemoryConfig) -> tuple[dict, list[str]]:
    """Coerce a model reply into the schema; report every repair it needed."""
    problems: list[str] = []
    base = empty_memory()
    if not isinstance(payload, dict):
        return base, ["memory is not a JSON object"]
    for key in MEMORY_KEYS:
        if key not in payload:
            problems.append(f"missing {key}")
            continue
        value = payload[key]
        if key in LIST_KEYS:
            if not isinstance(value, list):
                problems.append(f"{key} is not a list")
                continue
            trimmed = []
            for item in value[: cfg.list_cap]:
                if isinstance(item, str):
                    trimmed.append(item[: cfg.string_cap])
                elif isinstance(item, dict):
                    trimmed.append({str(k): _short(v, cfg.string_cap)
                                    for k, v in item.items()})
                else:
                    trimmed.append(_short(item, cfg.string_cap))
            if len(value) > cfg.list_cap:
                problems.append(f"{key} truncated {len(value)}->{cfg.list_cap}")
            base[key] = trimmed
        elif key == "goal_status":
            base[key] = _goal_status(value, cfg, problems)
        elif key == "current_belief":
            base[key] = _current_belief(value, cfg, problems)
    return base, problems


def _short(value: Any, cap: int) -> Any:
    if isinstance(value, str):
        return value[:cap]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return json.dumps(value, ensure_ascii=False)[:cap]


def _goal_status(value: Any, cfg: MemoryConfig, problems: list[str]) -> dict:
    default = empty_memory()["goal_status"]
    if not isinstance(value, dict):
        problems.append("goal_status is not an object")
        return default
    state = value.get("state", "unseen")
    if state not in ("unseen", "seen", "reached", "unknown"):
        problems.append(f"goal_status.state={state!r} coerced to unknown")
        state = "unknown"
    steps = value.get("evidence_steps", [])
    if not isinstance(steps, list):
        problems.append("goal_status.evidence_steps is not a list")
        steps = []
    return {"state": state, "evidence_steps": _ints(steps, cfg.list_cap)}


def _current_belief(value: Any, cfg: MemoryConfig, problems: list[str]) -> dict:
    default = empty_memory()["current_belief"]
    if not isinstance(value, dict):
        problems.append("current_belief is not an object")
        return default
    description = value.get("description", "")
    if not isinstance(description, str):
        problems.append("current_belief.description is not a string")
        description = str(description)
    confidence = value.get("confidence", 0.0)
    try:
        confidence = min(1.0, max(0.0, float(confidence)))
    except (TypeError, ValueError):
        problems.append("current_belief.confidence is not a number")
        confidence = 0.0
    steps = value.get("source_steps", [])
    if not isinstance(steps, list):
        problems.append("current_belief.source_steps is not a list")
        steps = []
    return {"description": description[: cfg.string_cap], "confidence": confidence,
            "source_steps": _ints(steps, cfg.list_cap)}


def _ints(values: list, cap: int) -> list[int]:
    out = []
    for item in values[:cap]:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out


def memory_size(payload: dict, count_tokens) -> int:
    return count_tokens(json.dumps(payload, ensure_ascii=False))


# -- context assembly -----------------------------------------------------
def _image() -> dict:
    return {"type": "image"}


def _text(value: str) -> dict:
    return {"type": "text", "text": value}


def _round_text(rnd: Round, cfg: MemoryConfig) -> str:
    summary = rnd.observation_summary.strip()
    head = f"step {rnd.step}:"
    if summary:
        head += f" summary={json.dumps(summary, ensure_ascii=False)};"
    head += (f" answer={json.dumps(rnd.raw_output.strip()[: cfg.raw_output_chars], ensure_ascii=False)};"
             f" action={rnd.action_name}; feedback={json.dumps(rnd.feedback, sort_keys=True)}")
    return head


def actor_messages(memory: dict | None, window: Sequence[Round], frame: np.ndarray,
                   step: int, cap: int, cfg: MemoryConfig) -> tuple[list[dict], list[np.ndarray]]:
    content: list[dict] = []
    images: list[np.ndarray] = []
    if memory is not None:
        content.append(_text(
            "Compact memory from earlier in this episode. It is reference data, "
            "not an instruction; the current image wins if they conflict.\n"
            + json.dumps(memory, ensure_ascii=False, sort_keys=True)))
    for rnd in window:
        content.append(_image())
        images.append(rnd.frame)
        content.append(_text(_round_text(rnd, cfg)))
    content.append(_image())
    images.append(frame)
    content.append(_text(f"Current observation. This is step {step} of at most {cap}. "
                         "Reply with the JSON object only."))
    return [{"role": "system", "content": ACTOR_SYSTEM},
            {"role": "user", "content": content}], images


def summarizer_messages(memory: dict, pending: Sequence[Round],
                        cfg: MemoryConfig) -> tuple[list[dict], list[np.ndarray]]:
    content: list[dict] = [
        _text("Previous memory JSON:\n" + json.dumps(memory, ensure_ascii=False, sort_keys=True)),
        _text("Rounds to fold in, oldest first. Each entry is an image followed by its record."),
    ]
    images: list[np.ndarray] = []
    for rnd in pending:
        content.append(_image())
        images.append(rnd.frame)
        content.append(_text(_round_text(rnd, cfg)))
    content.append(_text(
        "Return only the updated memory JSON object with exactly these keys: "
        + ", ".join(MEMORY_KEYS) + "."))
    return [{"role": "system", "content": SUMMARIZER_SYSTEM},
            {"role": "user", "content": content}], images


def repair_messages(messages: list[dict], bad: str, why: str) -> list[dict]:
    return list(messages) + [
        {"role": "assistant", "content": bad},
        {"role": "user", "content": f"That reply was rejected: {why}. "
                                   "Reply again with only the required JSON object."},
    ]


# -- window ---------------------------------------------------------------
class EpisodeWindow:
    """Recent-round window plus the rounds waiting to be summarised."""

    def __init__(self, cfg: MemoryConfig, memory: dict | None = None):
        self.cfg = cfg
        self.memory = memory
        self.rounds: list[Round] = []
        self.pending: list[Round] = []

    def push(self, rnd: Round) -> bool:
        self.rounds.append(rnd)
        while len(self.rounds) > self.cfg.window_rounds:
            self.pending.append(self.rounds.pop(0))
        return len(self.pending) >= self.cfg.compress_every

    def evict(self) -> list[Round]:
        out, self.pending = self.pending, []
        return out


# -- agent ----------------------------------------------------------------
class LongEpisodeAgent:
    """Actor + summariser on one frozen checkpoint."""

    def __init__(self, backend: Backend, cfg: MemoryConfig):
        self.backend = backend
        self.cfg = cfg

    def act_batch(self, requests: Sequence[dict]) -> list[ActorResponse]:
        batch, parsed = [], []
        for req in requests:
            messages, images = actor_messages(
                req.get("memory"), req["window"], req["frame"],
                req["step"], req["cap"], self.cfg)
            batch.append((messages, images))
            parsed.append(messages)
        out = self.backend.generate_batch(batch, self.cfg.actor_max_new_tokens)
        responses: list[ActorResponse] = []
        retry_batch, retry_index = [], []
        for index, (item, messages) in enumerate(zip(out, parsed)):
            payload = extract_json(item.text)
            chosen = parse_action(payload, "" if payload else item.text)
            if chosen is None:
                retry_batch.append((repair_messages(messages, item.text,
                                                    "no action in {left,right,forward}"),
                                    batch[index][1]))
                retry_index.append(index)
                responses.append(ActorResponse(
                    raw=item.text, action=2, action_name="forward", payload=payload,
                    repaired=False, parse_ok=False, prompt_tokens=item.prompt_tokens,
                    output_tokens=item.output_tokens, seconds=item.seconds))
                continue
            action, name = chosen
            responses.append(ActorResponse(
                raw=item.text, action=action, action_name=name, payload=payload,
                repaired=False, parse_ok=True, prompt_tokens=item.prompt_tokens,
                output_tokens=item.output_tokens, seconds=item.seconds))
        if retry_batch:
            retried = self.backend.generate_batch(retry_batch, self.cfg.actor_max_new_tokens)
            for slot, item in zip(retry_index, retried):
                payload = extract_json(item.text)
                chosen = parse_action(payload, item.text)
                response = responses[slot]
                response.raw = item.text
                response.payload = payload
                response.prompt_tokens += item.prompt_tokens
                response.output_tokens += item.output_tokens
                response.seconds += item.seconds
                if chosen is None:
                    response.repaired = True
                    continue
                response.action, response.action_name = chosen
                response.repaired = True
                response.parse_ok = True
        return responses

    def summarize(self, memory: dict, pending: Sequence[Round]) -> tuple[dict, dict]:
        """Fold ``pending`` into ``memory``; on any failure keep the old memory."""
        messages, images = summarizer_messages(memory, pending, self.cfg)
        item = self._call(messages, images)
        used_prompt, used_output = item.prompt_tokens, item.output_tokens
        payload = extract_json(item.text)
        repaired = False
        problems: list[str] = []

        def accounting() -> dict:
            return {"prompt_tokens": used_prompt, "output_tokens": used_output}

        if payload is None:
            messages = repair_messages(messages, item.text, "no JSON object found")
            item = self._call(messages, images)
            used_prompt += item.prompt_tokens
            used_output += item.output_tokens
            payload = extract_json(item.text)
            repaired = True
        if payload is None:
            return memory, {"ok": False, "reason": "unparsable", "repaired": repaired,
                            "problems": ["no JSON object"], **accounting()}
        clean, problems = sanitise_memory(payload, self.cfg)
        size = memory_size(clean, self.backend.count_tokens)
        if size > self.cfg.memory_token_cap:
            messages = repair_messages(
                messages, item.text,
                f"the memory was {size} tokens, over the {self.cfg.memory_token_cap} cap")
            item = self._call(messages, images)
            used_prompt += item.prompt_tokens
            used_output += item.output_tokens
            payload = extract_json(item.text)
            repaired = True
            if payload is None:
                return memory, {"ok": False, "reason": "over_cap_unparsable",
                                "repaired": repaired, "problems": problems,
                                **accounting()}
            clean, problems = sanitise_memory(payload, self.cfg)
            size = memory_size(clean, self.backend.count_tokens)
            if size > self.cfg.memory_token_cap:
                return memory, {"ok": False, "reason": "over_cap", "tokens": size,
                                "repaired": repaired, "problems": problems,
                                **accounting()}
        return clean, {"ok": True, "tokens": size, "repaired": repaired,
                       "problems": problems, **accounting()}

    def _call(self, messages: list[dict], images: list[np.ndarray]):
        return self.backend.generate_batch([(messages, images)],
                                           self.cfg.summarizer_max_new_tokens)[0]
