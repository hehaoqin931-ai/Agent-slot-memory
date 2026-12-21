"""Causal LangGraph writer. Environment execution stays in the caller."""

import base64
import json
from dataclasses import dataclass
from typing import Awaitable, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from ..inference import Generation
from .contracts import Patch, Trace
from .prompts import PROMPT_VARIANTS, messages


FrameEncoder = Callable[[object], str]
Generator = Callable[[list[dict], dict], Awaitable[Generation]]
PREDICATES = {"is_open": "open", "is_locked": "locked", "is_visible": "visible"}
# These are observations in a viewpoint, rather than persistent world facts.
LOCAL_PREDICATES = {"visible", "ahead", "left_of_view", "right_of_view", "bearing",
                    "distance", "relative_position", "in_front", "in_front_of",
                    "left_of", "right_of", "front", "visible_objects"}


@dataclass(frozen=True)
class Settings:
    interval: int = 8
    max_frames: int = 4
    text_chars: int = 3000
    slot_facts: int = 32
    unknown_reserve: int = 8
    prompt_version: str = "state_v1"

    def __post_init__(self):
        if min(self.interval, self.max_frames, self.text_chars, self.slot_facts) < 1:
            raise ValueError("writer budgets must be positive")
        if not 0 <= self.unknown_reserve <= self.slot_facts:
            raise ValueError("unknown-relevance reserve exceeds the slot budget")
        if self.prompt_version not in PROMPT_VARIANTS:
            raise ValueError(f"unknown episodic summary prompt: {self.prompt_version}")


class WriteState(TypedDict, total=False):
    payload: dict
    frames: list
    allowed: set
    target: int
    memory: dict
    raw: str
    finish_reason: str
    patch: dict
    error: str
    attempt: int
    committed: bool


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _serialize_facts(memory, settings):
    facts = memory["facts"]
    primary = {"open", "locked", "carrying", "inside", "enabled", "selected", "visible",
               "relative_position", "location"}
    core = [key for key in sorted(facts) if key[1] in primary]
    other = [key for key in sorted(facts) if key[1] not in primary]
    reserved = other[:settings.unknown_reserve]
    picks = reserved + (core + other[len(reserved):])[:settings.slot_facts - len(reserved)]
    rows = []
    for subject, predicate in sorted(picks):
        item = facts[subject, predicate]
        row = {k: item[k] for k in ("subject", "predicate", "value")}
        row["status"] = "uncertain" if (subject, predicate) in memory["uncertainties"] else "known"
        rows.append(row)
    for subject, predicate in sorted(memory["uncertainties"]):
        if len(rows) >= settings.slot_facts:
            break
        if (subject, predicate) not in facts:
            rows.append({"subject": subject, "predicate": predicate, "status": "uncertain"})
    used = {row["subject"] for row in rows}
    used.update(row["value"]["ref"] for row in rows if isinstance(row.get("value"), dict))
    # Keep distinctive standalone entities when there is room, even without any facts.
    refs = used | set(sorted(memory["entities"].keys() - used)[:settings.unknown_reserve])
    entities = [{k: memory["entities"][ref][k] for k in ("ref", "kind", "label")}
                for ref in sorted(refs)]
    return {"entities": entities, "facts": rows}


def _validate_patch(raw, memory, allowed, target):
    patch = Patch.model_validate(json.loads(raw, object_pairs_hook=_json_object)).model_dump()
    entities = set(memory["entities"])
    new_refs = set()
    for entity in patch["entities"]:
        ref = entity["ref"]
        if ref in new_refs:
            raise ValueError(f"duplicate entity: {ref}")
        prior = memory["entities"].get(ref)
        if prior and entity["kind"] != prior["kind"]:
            raise ValueError(f"entity kind changed: {ref}")
        new_refs.add(ref)
    entities |= new_refs
    seen = set()
    for entry in patch["facts"] + patch["uncertainties"]:
        entry["predicate"] = PREDICATES.get(entry["predicate"], entry["predicate"])
        key = (entry["subject"], entry["predicate"])
        if key in seen or entry["subject"] not in entities:
            raise ValueError(f"duplicate predicate update or unknown subject: {key}")
        seen.add(key)
        if key[1] in LOCAL_PREDICATES and f"obs:{target}" not in entry["evidence"]:
            raise ValueError("viewpoint-relative facts require the target observation")
        reference = entry.get("value")
        if isinstance(reference, dict) and reference["ref"] not in entities:
            raise ValueError("unknown relation target")
    for name, group in patch.items():
        for entry in group:
            if any(ref not in allowed for ref in entry["evidence"]):
                raise ValueError("evidence reference was not in the supplied observations or receipts")
            if name == "entities" and not any(ref.startswith("obs:") for ref in entry["evidence"]):
                raise ValueError("entities require observation evidence")
    return patch


def empty_memory():
    return {"entities": {}, "facts": {}, "uncertainties": {}}


class SummaryWriter:
    def __init__(self, generate: Generator, settings: Settings = Settings(),
                 encode_image: FrameEncoder | None = None):
        self.generate = generate
        self.settings = settings
        self.encode_image = encode_image or self._encode_png
        self.schema = Patch.model_json_schema()
        graph = StateGraph(WriteState)
        graph.add_node("infer", self._infer)
        graph.add_node("validate", self._validate)
        graph.add_node("commit", self._commit)
        graph.add_edge(START, "infer")
        graph.add_edge("infer", "validate")
        graph.add_conditional_edges("validate", self._after_validation,
                                    {"commit": "commit", "retry": "infer", "fail": END})
        graph.add_edge("commit", END)
        self.graph = graph.compile()

    @staticmethod
    def _encode_png(path):
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")

    async def _infer(self, state):
        try:
            generated = await self.generate(
                messages(state["payload"], state["frames"], self.schema, state.get("error", ""),
                         prompt_version=self.settings.prompt_version),
                self.schema,
            )
            return {"raw": generated.final_text, "finish_reason": generated.finish_reason,
                    "attempt": state.get("attempt", 0) + 1, "error": ""}
        except Exception as exc:
            return {"raw": "", "finish_reason": "error",
                    "attempt": state.get("attempt", 0) + 1, "error": type(exc).__name__}

    @staticmethod
    def _validate(state):
        try:
            if state["finish_reason"] != "stop":
                raise ValueError(f"incomplete response ({state['finish_reason']})")
            return {"patch": _validate_patch(state["raw"], state["memory"],
                                             state["allowed"], state["target"])}
        except ValueError as exc:
            return {"error": (state["error"] or str(exc))[:300]}

    @staticmethod
    def _after_validation(state):
        if not state["error"]:
            return "commit"
        return "retry" if state["attempt"] == 1 else "fail"

    @staticmethod
    def _commit(state):
        previous = state["memory"]
        patch = state["patch"]
        entities = {item["ref"]: item for item in patch["entities"]} | previous["entities"]
        facts = {key: item for key, item in previous["facts"].items()
                 if key[1] not in LOCAL_PREDICATES}
        uncertainties = {key: item for key, item in previous["uncertainties"].items()
                         if key[1] not in LOCAL_PREDICATES}
        for item in patch["facts"]:
            key = (item["subject"], item["predicate"])
            facts[key] = item
            uncertainties.pop(key, None)
        for item in patch["uncertainties"]:
            key = (item["subject"], item["predicate"])
            uncertainties[key] = item
        return {"memory": {"entities": entities, "facts": facts, "uncertainties": uncertainties},
                "committed": True}

    def _request(self, trace, start, target, memory, pins, focus, extra):
        recalled = sorted(i for i in extra if i < start)[-self.settings.max_frames:]
        indices = recalled + list(range(start, target + 1))
        candidates = {i for i in indices if trace.observations[i].image}
        priority = [target] + recalled[::-1] + sorted(pins, reverse=True) + [start] + indices[::-1]
        selected = sorted(list(dict.fromkeys(index for index in priority if index in candidates))
                          [:self.settings.max_frames])
        frames = [(i, self.encode_image(trace.observations[i].image)) for i in selected]
        observations = []
        for index in indices:
            obs = trace.observations[index]
            text = obs.text[:self.settings.text_chars]
            if len(text) < len(obs.text):
                text += "\n[Truncated; complete observation retained in source trace.]"
            if text or obs.index in selected:
                observations.append({"id": f"obs:{obs.index}", "text": text,
                                     "image": obs.index in selected})
        actions = [{"id": f"action:{i}", "action": trace.actions[i].action,
                    "feedback": trace.actions[i].feedback[:self.settings.text_chars]}
                   for i in range(start, target)]
        payload = {"domain": trace.domain, "goal": trace.goal, "target_step": target,
                   "state": _serialize_facts(memory, self.settings), "observations": observations,
                   "known_entities": [{k: item[k] for k in ("ref", "kind", "label")}
                                      for item in list(memory["entities"].values())[-96:]],
                   "actions": actions}
        if focus:
            payload["reinspection_question"] = focus
        return payload, frames, {item["id"] for item in observations + actions}

    async def write_window(self, trace: Trace, start: int, target: int, memory: dict, *,
                           event_steps=(), focus="", extra_evidence=()):
        """Write one causal batch and return the commit, memory, and evidence for a live caller."""
        if not 0 <= start <= target < len(trace.observations):
            raise ValueError("invalid write window")
        pins, extra = set(event_steps), set(extra_evidence)
        if any(type(i) is not int or not 0 <= i <= target for i in pins | extra):
            raise ValueError("live write evidence must belong to the available prefix")
        payload, frames, allowed = self._request(trace, start, target, memory, pins, focus, extra)
        return await self.graph.ainvoke({"payload": payload, "frames": frames,
                                        "allowed": allowed, "memory": memory,
                                        "target": target, "committed": False})

    async def run(self, trace: Trace, *, event_steps=(), focus="", extra_evidence=()):
        """Process archived prefixes. Evidence never crosses a target step."""
        pins = set(event_steps)
        extra = set(extra_evidence)
        if any(type(i) is not int or not 0 <= i < len(trace.observations) for i in pins | extra):
            raise ValueError("evidence and event indices must refer to recorded observations")
        memory = empty_memory()
        writes, states = [], {}
        start = 0
        for target in range(len(trace.observations)):
            if target and target not in pins and target - start < self.settings.interval and not (
                trace.complete and target == len(trace.observations) - 1
            ):
                continue
            result = await self.write_window(trace, start, target, memory,
                                             event_steps={i for i in pins if i <= target},
                                             focus=focus,
                                             extra_evidence={i for i in extra if i <= target})
            committed = result["committed"]
            writes.append({"start": start, "end": target, "committed": committed,
                           "attempts": result["attempt"], "error": result["error"],
                           "patch": result.get("patch") if committed else None,
                           "evidence_ids": sorted(result["allowed"])})
            if committed:
                memory = result["memory"]
                state = _serialize_facts(memory, self.settings)
                if state["entities"] or state["facts"]:
                    states[target] = json.dumps(state, ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":"))
            # Bound future requests even after a failure. Failed ranges remain in the archive.
            # Consecutive successful writes overlap by their shared boundary observation.
            start = target
        segments = []
        for index, receipt in enumerate(trace.actions):
            if index in states and index + 1 in states:
                if segments and segments[-1]["end"] == index:
                    segments[-1]["observations"].append(states[index + 1])
                    segments[-1]["actions"].append(receipt.action)
                    segments[-1]["end"] += 1
                else:
                    segments.append({"start": index, "end": index + 1,
                                     "observations": [states[index], states[index + 1]],
                                     "actions": [receipt.action]})
        return {"episode_id": trace.episode_id, "domain": trace.domain,
                "source_trace": trace.model_dump(mode="json"), "writes": writes,
                "slot_states": states, "slot_segments": segments,
                "memory": {key: list(values.values()) for key, values in memory.items()}}
