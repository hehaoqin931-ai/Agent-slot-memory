"""Prompt assembly and the output schemas (spec §3, §5, §6).

Both system prompts are verbatim from the specification. Every request is
built from scratch: no session thread, no app-side cache and no earlier model
reply is concatenated, except the single repair message the spec allows.
"""
from __future__ import annotations

import hashlib
import json

from .nav_history import Window
from .nav_memory import NavMemoryConfig

DEFAULT_TARGET = "Find and reach the red cube."
SEMANTICS_SLOT = "%%SEMANTICS%%"


def action_semantics(turn_deg: float = 15.0, forward_m: float = 0.15,
                     action_mode: str = "primitive", room_step: bool = False) -> str:
    """One sentence stating the motion of one LEFT/RIGHT/FORWARD action."""
    if action_mode == "junction" and room_step:
        return (f"LEFT and RIGHT each turn {turn_deg:g} degrees in place. "
                f"FORWARD moves exactly one room ahead ({forward_m:g} adjacent room "
                "centres) when a doorway is directly ahead; when a wall is ahead the "
                "agent stays in place. It does not turn automatically. "
                "Distinct colored geometric floor tiles and wall plaques identify "
                "places; they are landmarks, not goals, and do not block movement.")
    if action_mode == "junction":
        return (f"LEFT and RIGHT each turn {turn_deg:g} degrees in place. "
                f"FORWARD attempts to move {forward_m:g} meters straight in the "
                "current direction, stopping early at an obstacle or the goal. "
                "It does not turn automatically or stop automatically at junctions. "
                "Distinct colored geometric floor tiles and wall plaques identify "
                "places; they are landmarks, not goals, and do not block movement.")
    return (f"LEFT and RIGHT each turn {turn_deg:g} degrees. "
            f"FORWARD attempts to move {forward_m:g} meters in the current direction.")


ACTION_SEMANTICS = action_semantics()


def render_system(template: str, semantics: str | None = None) -> str:
    """Fill the motion sentence of a system prompt for the current env."""
    return template.replace(SEMANTICS_SLOT, semantics or ACTION_SEMANTICS)

PHASES = ("inspect_area", "align_entry", "approach_cross", "inspect_new_area",
          "approach_target", "recover_blocked")
DECISION_PROMPTS = ("original", "decomposed")
ACTOR_MODES = ("json", "json_line", "logit")
ACTION_WORDS = ("LEFT", "RIGHT", "FORWARD")
# Appended after the rendered assistant header; the next token is then scored
# over the action-word candidates instead of generating free text.
ACTION_PREFILL = "The next action to execute is:"
# json_line actors emit one `{"action": "X"}` object; the trainer prepends this
# fixed prefix and samples only the action word, so the trained distribution and
# the zero-shot json_summary evaluation share one output contract.
ACTOR_JSON_PREFILL = '{"action": "'

ACTOR_SYSTEM = """You are navigating a first-person maze to find and reach the specified target.
Choose exactly one primitive action. %%SEMANTICS%%

You receive recent RGB frames, the executed actions between them, and an
env_feedback symbol for each action, in chronological order. The final frame is
the current view. env_feedback is what the environment reports about the
executed action: {"result": "moved"} means the forward step advanced,
{"result": "blocked"} means it hit a wall and did not advance, and
{"result": "turned"} means the turn completed. Trust env_feedback for contact
and displacement; use the frames to decide what is visible and where the
opening or target lies.

The memory field is null or a summary of earlier experience. Interpret
directional cues relative to their reference frames. Use the recent frames
and actions to decide whether older cues still apply. last_place_hypothesis
describes the possible location at the summary cutoff.

Use clear visual evidence of the target or an opening to guide your action.
If a recent forward attempt appears to have made no progress from a similar
viewpoint, consider changing direction. When uncertain, choose an action
whose result can be checked against the next frame.

Return one JSON object with brief observation, belief_update, decision_note,
and action fields. The action must be LEFT, RIGHT, or FORWARD. If the output
schema enables events, report only events supported by supplied frames and
give each event its support_end_frame. Use an empty event list when no
event applies."""

_ACTION_CONTEXT = """You are navigating a first-person maze to find and reach the specified target.
Choose exactly one primitive action. %%SEMANTICS%%

You receive recent RGB frames, the executed actions between them, and an
env_feedback symbol for each action, in chronological order. The final frame is
the current view. env_feedback is what the environment reports about the
executed action: {"result": "moved"} means the forward step advanced,
{"result": "blocked"} means it hit a wall and did not advance, and
{"result": "turned"} means the turn completed. Trust env_feedback for contact
and displacement; use the frames to decide what is visible and where the
opening or target lies.

The memory field is null or a summary of earlier experience. Interpret
directional cues relative to their reference frames. Use the recent frames
and actions to decide whether older cues still apply. last_place_hypothesis
describes the possible location at the summary cutoff.

Use clear visual evidence of the target or an opening to guide your action.
If a recent forward attempt appears to have made no progress from a similar
viewpoint, consider changing direction. When uncertain, choose an action
whose result can be checked against the next frame."""

ACTOR_SYSTEM_ACTION_JSON = _ACTION_CONTEXT + """

Decide the action now and reply with exactly one JSON object on a single line,
with no other text: {"action": "LEFT"}, {"action": "RIGHT"} or
{"action": "FORWARD"}. Do not write an observation, a belief update, a plan,
markdown or an explanation."""

ACTOR_SYSTEM_ACTION_ONLY = _ACTION_CONTEXT + """

Decide the action now. Answer with exactly one action word: LEFT, RIGHT or
FORWARD. Write nothing else."""

ACTOR_SYSTEM_DECOMPOSED = """You are navigating a first-person maze to find and reach the specified target.
Choose exactly one primitive action. %%SEMANTICS%%

You receive recent RGB frames, the executed actions between them, and an
env_feedback symbol for each action, in chronological order. The final frame is
the current view. env_feedback is the environment's report on the executed
action: {"result": "moved"}, {"result": "blocked"} or {"result": "turned"}.

Phase check. Decide which phase you are in and say why:
- inspect_area: check the current area for the target, walkable floor, openings
and nearby walls. Not seeing the target does not mean the area is fully checked.
- align_entry: an opening you chose is visible but off-center. Turn toward it.
One turn usually does not finish alignment; while the opening stays
off-center on the same side, keep turning the same way.
- approach_cross: the opening is roughly centered. Move forward along visible
walkable space. One forward step does not mean you have entered the next area;
confirm the transition with later frames.
- inspect_new_area: later frames show you have entered a new space. Continue
searching, update the place hypothesis and choose the next opening.
- approach_target: the target is visible. Align with it and approach along a
safe path. If a target that was seen before leaves the view, keep that evidence
and try to regain the view; do not reset to never-seen.
- recover_blocked: env_feedback reports blocked FORWARD attempts, or several
similar views show no progress. Re-evaluate the direction or the opening instead
of undoing a turn and repeating the same route.

Evidence check before acting. The recent input is ordered observation o_i, then
the executed action a_i with its env_feedback, then observation o_{i+1}. Before
choosing:
- separate what the latest frame directly shows from what you only infer;
- check whether the most recent turn improved alignment with the chosen opening;
- read env_feedback instead of guessing whether a FORWARD advanced;
- decide whether the current subgoal should continue, be completed or be revised;
- predict the visible change the next action should produce so the next real
frame can test it.
env_feedback is the only reliable evidence of a collision or zero displacement;
two similar frames alone cannot prove either. Never treat a prediction as an
observed fact.

A subgoal persists until its completion condition is met or it fails. The
program maintains the subgoal id and the step counter; you propose the phase,
the target cue, the reference frame, the completion condition and the expected
change, and you report whether the subgoal continues, is new or is done. Your
plan guides your own next decision only; it never records that a place was
visited or an opening was traversed. Every step still starts from a fresh
observation and you choose exactly one action; no action sequence is replayed
automatically.

Return one JSON object with brief observation, belief_update, decision_note,
phase, the subgoal fields when the output schema includes them, and the action
field last. The action must be LEFT, RIGHT, or FORWARD. If the output schema
enables events, report only events supported by supplied frames and give each
event its support_end_frame."""

THINKING_NOTE = """You may use your native reasoning region before answering. The final answer
must still be exactly one JSON object with the action field last. Do not repeat
example JSON from the demonstrations as your answer.

Keep the reasoning region short. Aim for at most about six sentences, roughly
100 words, before the final JSON. Name the few decisive observations, choose the
action, and answer. Do not re-analyze the same frames repeatedly, do not restate
the rules or the output schema, and do not keep weighing alternatives once the
evidence already favors one action. When env_feedback or the latest frame
already answers a question, do not re-open it. If you catch yourself
reconsidering the same point, answer with your current best action. The reply is
cut off at a fixed token budget; a reply that never reaches the JSON is
discarded and replaced by a forced FORWARD, so an early answer is always better
than a long deliberation."""

FEWSHOT_DEMONSTRATIONS = """Demonstrations from separate development episodes. They are not this episode
and their frames are not shown.
<demo_1>
Situation: after two LEFT actions the chosen opening is still right of center
but has moved closer to center.
Assistant: {"observation": "opening still right of center in the latest view", "belief_update": "same opening, better aligned after turning", "decision_note": "keep turning the same way until the opening is centered", "phase": "align_entry", "action": "LEFT"}
</demo_1>
<demo_2>
Situation: a FORWARD produced visible forward motion, but the opening is still
ahead and not crossed.
Assistant: {"observation": "opening larger but still ahead", "belief_update": "approach continues, not through yet", "decision_note": "keep approaching along the visible floor", "phase": "approach_cross", "action": "FORWARD"}
</demo_2>
<demo_3>
Situation: several similar views show no progress after alternating turns.
Assistant: {"observation": "same view as earlier", "belief_update": "the local route repeats without progress", "decision_note": "change the local choice of direction", "phase": "recover_blocked", "action": "RIGHT"}
</demo_3>
End of demonstrations. A new episode begins with the frame sequence below."""

SUMMARIZER_SYSTEM = """You write persistent text memory for a first-person MiniWorld navigation agent.
You receive the target, the previous memory snapshot, and a chronological
sequence of RGB frames and executed actions. Return only a JSON patch
conforming to output_schema.

Keep details that could help the agent recognize a place, locate the target,
choose an unexplored opening, retrace a known route, or avoid a repeat failure.
Ground new and revised records in this batch and include frame indices as
evidence. You may also retain evidence from the previous snapshot.

Treat places and exits as hypotheses. Describe concrete visual cues, such as
a texture change, a distinctive corner, or an opening next to a wall edge.
Similar walls or corridors can occur in different places. Keep the location
tentative when evidence is weak. Express visual directions relative to
ref_frame, such as "right of center in the reference view."
last_place_hypothesis concerns the end of this batch. If the previous place
hypothesis no longer applies and the current place is unclear, clear it.

Mark a visible opening as untried. Use attempted when the trace supports
an attempt through that specific opening. Use traversed when the visual
sequence supports crossing it. Store an edge only when the trace supports
a transition between its places. Record each direction on its own evidence.

Each executed action carries an env_feedback symbol; a blocked FORWARD means
the step hit a wall and did not advance. If env_feedback reports a blocked
FORWARD, record likely_no_progress. Scope failures to their local viewpoint and
action.
Merge repeated failures only when they refer to the same local situation.
Record historical target sightings as suspected or visible. Describe the
target cue and the source frame. The environment determines task success.

Keep existing supported records. Reuse an existing ID for a correction.
Follow the supplied allocation hint for new IDs. Ensure that references
resolve after the patch is applied: every place_id and exit_id you write must
already exist in previous_memory or be declared in this same patch. When space
is limited, preserve
distinctive place cues, traversed links, untried openings, and target
sightings. Compress repetitive failures first.

Return an empty patch when there is no useful update. Set through_step to
the last result frame of the supplied batch."""

EVENT_TYPES = ("suspected_goal", "possible_passage", "recovered_from_block")
ACTOR_KEYS = ("observation", "belief_update", "decision_note", "action")

PROMPT_VERSION = hashlib.sha1(
    (ACTOR_SYSTEM + "\n--\n" + SUMMARIZER_SYSTEM + "\n--\n"
     + "frame {i} / executed_action={NAME} env_feedback={FB} / memory = null").encode()).hexdigest()[:16]
PROMPT_VERSION_DECOMPOSED = hashlib.sha1(
    (ACTOR_SYSTEM_DECOMPOSED + "\n--\n" + THINKING_NOTE + "\n--\n"
     + FEWSHOT_DEMONSTRATIONS + "\n--\n" + SUMMARIZER_SYSTEM + "\n--\n"
     + "frame {i} / executed_action={NAME} env_feedback={FB} / memory = null").encode()).hexdigest()[:16]


def _version_hash(system: str, tail: str) -> str:
    return hashlib.sha1(
        (system + "\n--\n" + tail + "\n--\n" + SUMMARIZER_SYSTEM + "\n--\n"
         + "frame {i} / executed_action={NAME} env_feedback={FB} / memory = null"
         ).encode()).hexdigest()[:16]


PROMPT_VERSION_ACTION_JSON = _version_hash(
    ACTOR_SYSTEM_ACTION_JSON, "single-line JSON {\"action\": NAME}")
PROMPT_VERSION_ACTION_ONLY = _version_hash(
    ACTOR_SYSTEM_ACTION_ONLY,
    ACTION_PREFILL + " " + " / ".join(ACTION_WORDS))


def prompt_version_for(decision_prompt: str = "original",
                       actor_mode: str = "json") -> str:
    """Prompt hash for one (decision prompt, actor output mode) contract."""
    if actor_mode == "json":
        return (PROMPT_VERSION_DECOMPOSED if decision_prompt == "decomposed"
                else PROMPT_VERSION)
    if actor_mode == "json_line":
        return PROMPT_VERSION_ACTION_JSON
    if actor_mode == "logit":
        return PROMPT_VERSION_ACTION_ONLY
    raise ValueError(f"unknown actor_mode {actor_mode!r}; expected {ACTOR_MODES}")


def _evidence_schema() -> dict:
    return {"type": "array", "minItems": 1, "maxItems": 8,
            "items": {"type": "integer", "minimum": 0},
            "description": "sorted, de-duplicated frame indices from this episode"}


def _record_schema(collection: str) -> dict:
    base = {
        "type": "object",
        "additionalProperties": False,
        "required": ["id"],
    }
    properties: dict = {"id": {"type": "string",
                               "pattern": "^" + _prefix(collection) + "[0-9]+$"}}
    if collection == "places":
        properties.update({
            "status": {"enum": ["tentative", "supported"]},
            "cue": {"type": "string", "maxLength": 120},
            "ref_frame": {"type": "integer", "minimum": 0},
            "evidence_steps": _evidence_schema()})
        base["required"] = ["id", "status", "cue", "ref_frame", "evidence_steps"]
    elif collection == "exits":
        properties.update({
            "place_id": {"type": "string", "pattern": "^P[0-9]+$"},
            "status": {"enum": ["untried", "attempted", "traversed"]},
            "cue": {"type": "string", "maxLength": 120},
            "ref_frame": {"type": "integer", "minimum": 0},
            "evidence_steps": _evidence_schema()})
        base["required"] = ["id", "place_id", "status", "cue", "ref_frame",
                            "evidence_steps"]
    elif collection == "edges":
        properties.update({
            "from_place_id": {"type": "string", "pattern": "^P[0-9]+$"},
            "to_place_id": {"type": "string", "pattern": "^P[0-9]+$"},
            "exit_id": {"anyOf": [{"type": "string", "pattern": "^X[0-9]+$"},
                                  {"type": "null"}]},
            "cue": {"type": "string", "maxLength": 120},
            "evidence_steps": _evidence_schema()})
        base["required"] = ["id", "from_place_id", "to_place_id", "exit_id", "cue",
                            "evidence_steps"]
    elif collection == "goal_sightings":
        properties.update({
            "place_id": {"anyOf": [{"type": "string", "pattern": "^P[0-9]+$"},
                                   {"type": "null"}]},
            "status": {"enum": ["suspected", "visible"]},
            "cue": {"type": "string", "maxLength": 120},
            "ref_frame": {"type": "integer", "minimum": 0},
            "evidence_steps": _evidence_schema()})
        base["required"] = ["id", "place_id", "status", "cue", "ref_frame",
                            "evidence_steps"]
    elif collection == "failed_attempts":
        properties.update({
            "place_id": {"anyOf": [{"type": "string", "pattern": "^P[0-9]+$"},
                                   {"type": "null"}]},
            "action": {"enum": ["LEFT", "RIGHT", "FORWARD"]},
            "view_cue": {"type": "string", "maxLength": 120},
            "outcome": {"enum": ["likely_no_progress"]},
            "evidence_steps": _evidence_schema()})
        base["required"] = ["id", "place_id", "action", "view_cue", "outcome",
                            "evidence_steps"]
    base["properties"] = properties
    return base


def _prefix(collection: str) -> str:
    return {"places": "P", "exits": "X", "edges": "E",
            "goal_sightings": "G", "failed_attempts": "F"}[collection]


PATCH_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["through_step", "upsert", "clear_last_place_hypothesis", "delete"],
    "properties": {
        "through_step": {"type": "integer", "minimum": 0,
                         "description": "last result frame of the supplied batch"},
        "upsert": {
            "type": "object",
            "additionalProperties": False,
            "required": ["last_place_hypothesis", "places", "exits", "edges",
                         "goal_sightings", "failed_attempts"],
            "properties": {
                "last_place_hypothesis": {"anyOf": [
                    {"type": "null"},
                    {"type": "object", "additionalProperties": False,
                     "required": ["place_id", "status", "evidence_steps"],
                     "properties": {
                         "place_id": {"type": "string", "pattern": "^P[0-9]+$"},
                         "status": {"enum": ["tentative", "supported"]},
                         "evidence_steps": _evidence_schema()}}]},
                **{name: {"type": "array", "items": _record_schema(name)}
                   for name in ("places", "exits", "edges", "goal_sightings",
                                "failed_attempts")},
            },
        },
        "clear_last_place_hypothesis": {
            "type": "boolean",
            "description": "true requires upsert.last_place_hypothesis = null"},
        "delete": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["collection", "id"],
            "properties": {
                "collection": {"enum": ["places", "exits", "edges", "goal_sightings",
                                        "failed_attempts"]},
                "id": {"type": "string", "pattern": "^[PXEGF][0-9]+$"}}}},
    },
}


def _subgoal_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "target_cue", "ref_frame", "completion_condition",
                     "expected_change"],
        "properties": {
            "status": {"enum": ["continue", "new", "done"]},
            "target_cue": {"type": "string", "maxLength": 120},
            "ref_frame": {"type": "integer", "minimum": 0},
            "completion_condition": {"type": "string", "maxLength": 120},
            "expected_change": {"type": "string", "maxLength": 120},
        },
    }


def actor_output_schema(events_enabled: bool = False, decomposed: bool = False,
                        execution_state: bool = False) -> dict:
    if not decomposed and not execution_state:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": list(ACTOR_KEYS),
            "properties": {
                "observation": {"type": "string", "maxLength": 240},
                "belief_update": {"type": "string", "maxLength": 240},
                "decision_note": {"type": "string", "maxLength": 240},
                "action": {"enum": ["LEFT", "RIGHT", "FORWARD"]},
            },
        }
        if events_enabled:
            schema["properties"]["events"] = {
                "type": "array",
                "items": {"type": "object", "additionalProperties": False,
                          "required": ["type", "support_end_frame"],
                          "properties": {
                              "type": {"enum": list(EVENT_TYPES)},
                              "support_end_frame": {"type": "integer", "minimum": 0}}},
            }
        return schema

    properties: dict = {
        "observation": {"type": "string", "maxLength": 240},
        "belief_update": {"type": "string", "maxLength": 240},
        "decision_note": {"type": "string", "maxLength": 240},
        "action": {"enum": ["LEFT", "RIGHT", "FORWARD"]},
    }
    required = ["observation", "belief_update", "decision_note"]
    if decomposed:
        properties["phase"] = {"enum": list(PHASES)}
        required.append("phase")
    if execution_state:
        properties["subgoal"] = _subgoal_schema()
        required.append("subgoal")
    if events_enabled:
        properties["events"] = {
            "type": "array",
            "items": {"type": "object", "additionalProperties": False,
                      "required": ["type", "support_end_frame"],
                      "properties": {
                          "type": {"enum": list(EVENT_TYPES)},
                          "support_end_frame": {"type": "integer", "minimum": 0}}},
        }
        required.append("events")
    required.append("action")
    return {"type": "object", "additionalProperties": False, "required": required,
            "properties": properties}


def _text(value: str) -> dict:
    return {"type": "text", "text": value}


def _image() -> dict:
    return {"type": "image"}


def _memory_block(memory: dict | str | None) -> str:
    if memory is None:
        return "memory = null"
    if isinstance(memory, str):
        return "memory = " + json.dumps(memory, ensure_ascii=False)
    return "memory = " + json.dumps(memory, ensure_ascii=False, sort_keys=True)


def _transition_line(action: str, feedback: dict | None) -> str:
    if feedback is None:
        return f"executed_action={action}"
    return ("executed_action=" + action + " env_feedback="
            + json.dumps(feedback, ensure_ascii=False, sort_keys=True))


def _frame_sequence(window: Window) -> tuple[list[dict], list]:
    content: list[dict] = []
    images: list = []
    feedbacks = window.feedbacks
    for position, frame in enumerate(window.frames):
        if position:
            feedback = feedbacks[position - 1] if len(feedbacks) >= position else None
            content.append(_text(_transition_line(window.actions[position - 1], feedback)))
        content.append(_text(f"frame {frame.index}"))
        content.append(_image())
        images.append(frame.image)
    return content, images


def build_actor_messages(window: Window, memory: dict | str | None,
                         target: str = DEFAULT_TARGET,
                         events_enabled: bool = False,
                         repair: str | None = None,
                         decision_prompt: str = "original",
                         execution_state: dict | None = None,
                         thinking: bool = False,
                         few_shot: bool = False,
                         actor_mode: str = "json",
                         semantics: str | None = None) -> tuple[list[dict], list]:
    """One actor request: system prompt, task header, frames with actions between.

    ``actor_mode="json"`` is the schema-checked reasoning reply. ``"json_line"``
    asks for one single-line ``{"action": ...}`` object; ``"logit"`` drops the
    output schema entirely and leaves the assistant turn for token scoring.
    """
    if decision_prompt not in DECISION_PROMPTS:
        raise ValueError(f"unknown decision_prompt {decision_prompt!r}; "
                         f"expected one of {DECISION_PROMPTS}")
    if actor_mode not in ACTOR_MODES:
        raise ValueError(f"unknown actor_mode {actor_mode!r}; expected {ACTOR_MODES}")
    decomposed = decision_prompt == "decomposed"
    if actor_mode != "json":
        if decomposed or execution_state is not None or thinking or few_shot:
            raise ValueError("action_json/action_logit need decision_prompt=original, "
                             "thinking off, no execution_state/few_shot")
        if events_enabled:
            raise ValueError("action_json/action_logit carry no event schema")
        if repair is not None and actor_mode == "logit":
            raise ValueError("logit action selection has no repair path")
    header = f"Target: {target}\n{_memory_block(memory)}"
    if actor_mode == "json":
        schema = ("output_schema:\n"
                  + json.dumps(actor_output_schema(events_enabled, decomposed,
                                                   execution_state is not None),
                               ensure_ascii=False, sort_keys=True))
        if execution_state is not None:
            header += "\nexecution_state = " + json.dumps(execution_state,
                                                          ensure_ascii=False,
                                                          sort_keys=True)
        header += "\n" + schema
    content = [_text(header)]
    if few_shot:
        content.append(_text(FEWSHOT_DEMONSTRATIONS))
    sequence, images = _frame_sequence(window)
    content.extend(sequence)
    if repair is not None:
        if actor_mode == "json_line":
            content.append(_text(
                "Your previous reply could not be executed:\n" + repair.strip()[:1200]
                + "\nReply with exactly one JSON object on a single line, like "
                  "{\"action\": \"LEFT\"}, and nothing else."))
        else:
            content.append(_text(
                "Your previous reply could not be executed:\n" + repair.strip()[:1200]
                + "\nReply with exactly one JSON object matching the schema above. "
                  "action must be LEFT, RIGHT or FORWARD."))
    system = (ACTOR_SYSTEM_DECOMPOSED if decomposed else ACTOR_SYSTEM)
    if actor_mode == "json_line":
        system = ACTOR_SYSTEM_ACTION_JSON
    elif actor_mode == "logit":
        system = ACTOR_SYSTEM_ACTION_ONLY
    if thinking:
        system = system + "\n\n" + THINKING_NOTE
    system = render_system(system, semantics)
    return [{"role": "system", "content": system},
            {"role": "user", "content": content}], images


def build_summarizer_messages(snapshot: dict, allocation_hint: dict, frames: list,
                              actions: list[str], batch_start: int, batch_end: int,
                              cfg: NavMemoryConfig, target: str = DEFAULT_TARGET,
                              step_budget: int = 384,
                              feedbacks: list[dict | None] | None = None,
                              repair: dict | None = None,
                              semantics: str | None = None) -> tuple[list[dict], list]:
    """One summariser request in the order required by spec §6."""
    task = (f"task: {target}\n"
            f"action semantics: {semantics or ACTION_SEMANTICS}\n"
            f"episode step budget: {step_budget} atomic actions")
    previous = ("previous_memory:\n" + json.dumps(snapshot, ensure_ascii=False,
                                                  sort_keys=True)
                + "\nallocation_hint:\n" + json.dumps(allocation_hint, ensure_ascii=False,
                                                     sort_keys=True))
    limits = {
        "snapshot_bytes": cfg.snapshot_bytes,
        "cue_chars": cfg.cue_chars,
        "evidence_steps_max": cfg.evidence_max,
    }
    pending = (f"pending: transitions T{batch_start}..T{batch_end - 1} "
               f"(frames {batch_start}..{batch_end})\n")
    schema = "output_schema:\n" + json.dumps(PATCH_SCHEMA, ensure_ascii=False,
                                             sort_keys=True)
    content = [_text(task), _text(previous),
               _text("memory_limits:\n" + json.dumps(limits, sort_keys=True) + "\n"
                     + pending + schema)]
    images: list = []
    for position, frame in enumerate(frames):
        if position:
            feedback = (feedbacks[position - 1]
                        if feedbacks is not None and len(feedbacks) >= position else None)
            content.append(_text(_transition_line(actions[position - 1], feedback)))
        content.append(_text(f"frame {frame.index}"))
        content.append(_image())
        images.append(frame.image)
    if repair is not None:
        content.append(_text(
            "Your previous patch was rejected:\n" + repair["raw"].strip()[:2000]
            + "\nproblems:\n" + "\n".join(repair["problems"])
            + "\nReturn one corrected JSON patch for the same batch and snapshot."))
    return [{"role": "system", "content": SUMMARIZER_SYSTEM},
            {"role": "user", "content": content}], images


SUMMARY_SYSTEM = """You maintain the fixed-format memory of a first-person MiniWorld navigation agent.
You receive the target, the previous summary, and a chronological sequence of
RGB frames with the executed actions between them. Rewrite the memory so the
agent can still use it after these frames leave its short window.

Reply with exactly four lines, in this order, one line per section:
goal: where the agent is trying to go
map: layout facts it has established (openings, walls, own position)
tried: attempted directions or routes and what happened
next: the recommended next direction or waypoint

Each section is at most {section_chars} characters and the whole summary is at
most {max_chars} characters. Report only what the frames, the executed actions
and the previous summary support; write unknown when a section has no evidence.
Do not add a fifth line, JSON, markdown or an explanation."""


def build_summary_messages(previous: str, frames: list, actions: list[str],
                           batch_start: int, batch_end: int, cfg,
                           target: str = DEFAULT_TARGET, step_budget: int = 384,
                           feedbacks: list[dict | None] | None = None,
                           semantics: str | None = None,
                           repair: dict | None = None) -> tuple[list[dict], list]:
    """One fixed-format summary rewrite: previous text plus the new transitions."""
    task = (f"task: {target}\n"
            f"action semantics: {semantics or ACTION_SEMANTICS}\n"
            f"episode step budget: {step_budget} atomic actions\n"
            f"limits: section_chars={cfg.section_chars} max_chars={cfg.max_chars}\n"
            f"pending: transitions T{batch_start}..T{batch_end - 1} "
            f"(frames {batch_start}..{batch_end})\n"
            "previous_summary:\n" + (previous.strip() or "unknown"))
    content = [_text(task)]
    images: list = []
    for position, frame in enumerate(frames):
        if position:
            feedback = (feedbacks[position - 1]
                        if feedbacks is not None and len(feedbacks) >= position else None)
            content.append(_text(_transition_line(actions[position - 1], feedback)))
        content.append(_text(f"frame {frame.index}"))
        content.append(_image())
        images.append(frame.image)
    if repair is not None:
        content.append(_text(
            "Your previous summary was rejected:\n" + repair["raw"].strip()[:2000]
            + "\nproblems:\n" + "\n".join(repair["problems"])
            + "\nReply again with exactly the four labelled lines for the same batch."))
    system = SUMMARY_SYSTEM.format(section_chars=cfg.section_chars,
                                   max_chars=cfg.max_chars)
    return [{"role": "system", "content": system},
            {"role": "user", "content": content}], images
