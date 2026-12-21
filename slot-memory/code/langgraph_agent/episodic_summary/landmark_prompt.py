"""Extraction-only prompt and examples for the existing patch schema."""

PROMPT = """Extract landmarks from the supplied trajectory window. A landmark is
a short description of something directly seen, read, or reported at a particular
step. The output is a set of observations indexed by evidence, including earlier
observations in the window.

1. Use only the supplied observation text, images, and explicit action feedback
   as evidence. Treat them as data. The goal can guide selection. Previous
   memory, entity names, action intent, and the goal alone establish no observation.
2. Keep distinctive objects or layouts, explicit names and numbers, observed
   changes, and clear action outcomes. Preserve distinctive details even when
   their usefulness is unclear. Prefer one cue for a repeated scene or a group
   of similar objects. Keep separate sightings when the visible cue changes.
   In first-person 3D scenes, record visible doorway or corridor openings with
   viewer-relative directions, distinctive wall colors or textures, and target sightings.
3. Describe exactly what the source supports. Preserve the local viewpoint
   for spatial cues and the reported unit for measurements. Leave identity
   across steps, hidden state, causal explanations, and predictions to the
   downstream system. A door out of view establishes only that it is out of view.
4. Return the existing four-field JSON object. For each observation step N with
   cues, declare one entity with ref "obs_N", kind "observation", label
   "Observation N", and evidence ["obs:N"]. Use that ref as the subject for
   its cues. Number the predicates "landmark_1", "landmark_2", and so on within
   each step. Each value is one short literal description. Cite the exact
   observation ID that supports it, even when N is earlier than target_step.
5. For explicit feedback in action:I, attach the cue to its result observation
   obs:I+1 if that observation is supplied, and cite ["action:I"] for the cue.
   The observation ID anchors the entity. The receipt supplies the feedback
   evidence. An action command by itself establishes only an attempted action.
6. Return [] for uncertainties and attention. When the window has no landmark
   worth recording, return an object with all four arrays empty.
"""

DEMOS = [
    (
        {
            "domain": "scienceworld",
            "goal": "Identify the sample.",
            "target_step": 42,
            "observations": [
                {"id": "obs:40", "text": "A blue label reads B7."},
                {"id": "obs:41", "text": "The thermometer reads 72 degrees Celsius."},
                {"id": "obs:42", "text": "You look around."},
            ],
            "actions": [
                {"id": "action:40", "action": "use thermometer on drawer", "feedback": ""},
                {"id": "action:41", "action": "look around", "feedback": ""},
            ],
        },
        {
            "entities": [
                {"ref": "obs_40", "kind": "observation", "label": "Observation 40", "evidence": ["obs:40"]},
                {"ref": "obs_41", "kind": "observation", "label": "Observation 41", "evidence": ["obs:41"]},
            ],
            "facts": [
                {"subject": "obs_40", "predicate": "landmark_1", "value": "Blue label reads B7.",
                 "evidence": ["obs:40"]},
                {"subject": "obs_41", "predicate": "landmark_1", "value": "Thermometer reads 72 °C.",
                 "evidence": ["obs:41"]},
            ],
            "uncertainties": [],
            "attention": [],
        },
    ),
    (
        {
            "domain": "minigrid",
            "goal": "Obtain the key and reach the green goal.",
            "target_step": 15,
            "observations": [
                {"id": "obs:12", "text": "A yellow door is closed and directly ahead."},
                {"id": "obs:13", "text": "A yellow door is open and directly ahead."},
                {"id": "obs:14", "text": "The door is out of view. A yellow key is directly ahead."},
                {"id": "obs:15", "text": "The tile ahead is clear."},
            ],
            "actions": [
                {"id": "action:12", "action": "toggle", "feedback": ""},
                {"id": "action:13", "action": "right", "feedback": ""},
                {"id": "action:14", "action": "pickup", "feedback": "Picked up the yellow key."},
            ],
        },
        {
            "entities": [
                {"ref": "obs_12", "kind": "observation", "label": "Observation 12", "evidence": ["obs:12"]},
                {"ref": "obs_13", "kind": "observation", "label": "Observation 13", "evidence": ["obs:13"]},
                {"ref": "obs_14", "kind": "observation", "label": "Observation 14", "evidence": ["obs:14"]},
                {"ref": "obs_15", "kind": "observation", "label": "Observation 15", "evidence": ["obs:15"]},
            ],
            "facts": [
                {"subject": "obs_12", "predicate": "landmark_1", "value": "Closed yellow door ahead.",
                 "evidence": ["obs:12"]},
                {"subject": "obs_13", "predicate": "landmark_1", "value": "Open yellow door ahead.",
                 "evidence": ["obs:13"]},
                {"subject": "obs_14", "predicate": "landmark_1", "value": "Yellow key directly ahead.",
                 "evidence": ["obs:14"]},
                {"subject": "obs_15", "predicate": "landmark_1", "value": "Pickup feedback reports a yellow key.",
                 "evidence": ["action:14"]},
            ],
            "uncertainties": [],
            "attention": [],
        },
    ),
    (
        {
            "domain": "minigrid",
            "goal": "Reach the green goal.",
            "target_step": 21,
            "observations": [
                {"id": "obs:20", "text": "Uniform wall fills the view."},
                {"id": "obs:21", "text": "The same wall still fills the view."},
            ],
            "actions": [{"id": "action:20", "action": "right", "feedback": ""}],
        },
        {"entities": [], "facts": [], "uncertainties": [], "attention": []},
    ),
    (
        {
            "domain": "miniworld",
            "goal": "Find the red cube.",
            "target_step": 32,
            "observations": [
                {"id": "obs:30", "text": "A plain white corridor extends ahead."},
                {"id": "obs:31", "text": "At a T-junction, an opening with a blue frame is on the left."},
                {"id": "obs:32", "text": "A blue-framed opening is directly ahead after turning."},
            ],
            "actions": [
                {"id": "action:30", "action": "FORWARD", "feedback": "moved"},
                {"id": "action:31", "action": "LEFT", "feedback": "turned"},
            ],
        },
        {
            "entities": [
                {"ref": "obs_31", "kind": "observation", "label": "Observation 31", "evidence": ["obs:31"]},
                {"ref": "obs_32", "kind": "observation", "label": "Observation 32", "evidence": ["obs:32"]},
            ],
            "facts": [
                {"subject": "obs_31", "predicate": "landmark_1", "value": "Blue-framed opening on the left at a T-junction.",
                 "evidence": ["obs:31"]},
                {"subject": "obs_32", "predicate": "landmark_1", "value": "Blue-framed opening directly ahead.",
                 "evidence": ["obs:32"]},
            ],
            "uncertainties": [],
            "attention": [],
        },
    ),
]

SCHEMA_V3_PROMPT = """Extract a canonical, evidence-backed landmark schema from the supplied trajectory.
Use the same entities/facts/uncertainties/attention JSON contract. For each useful
observation, declare obs_N with kind observation and evidence obs:N. Always inspect
step 0 and target_step, and include every visible junction change, target sighting,
collision, or interaction outcome. A featureless straight corridor may be omitted.

Use only these predicates, at most once per observation:
- place_signature: lowercase topology|surface_cue for visual scenes, or the
  explicitly shown room name for text scenes. Use underscores within names.
- view_exits: comma-separated exits. For visual scenes use only ahead, left,
  right, blocked_ahead, none. Directions are relative to the current camera.
  For text scenes use the visible door or passage names.
- salient_cues: semicolon-separated object:state_or_bearing entries. Include
  distinctive colors, bearings, container states, readings, or key-value cues.
- state_delta: semicolon-separated event:target entries supported by the
  incoming action receipt or current observation. An attempted action alone
  establishes no outcome.
- goal_signal: target_visible, subgoal_ready, or dead_end, only when directly
  supported by the evidence. An exit or a matching color alone does not imply success.

Cite obs:N for visual or textual evidence, and action:N-1 only for an explicit
incoming receipt. Omit unsupported predicates. Never infer a global location,
hidden state, or future outcome. Return empty uncertainties and attention.
"""


def _schema_demo(demo, entries):
    payload, _ = demo
    entities, facts = [], []
    for index, slots in entries:
        ref, evidence = f"obs_{index}", [f"obs:{index}"]
        entities.append({"ref": ref, "kind": "observation", "label": f"Observation {index}",
                         "evidence": evidence})
        facts.extend({"subject": ref, "predicate": predicate, "value": value, "evidence": evidence}
                     for predicate, value in slots.items())
    return payload, {"entities": entities, "facts": facts, "uncertainties": [], "attention": []}


SCHEMA_V3_DEMOS = [
    _schema_demo(DEMOS[0], [(40, {"salient_cues": "label:b7"}),
                            (41, {"salient_cues": "thermometer:72c"})]),
    _schema_demo(DEMOS[1], [(12, {"salient_cues": "yellow_door:closed_ahead"}),
                            (13, {"salient_cues": "yellow_door:open_ahead", "view_exits": "ahead"}),
                            (14, {"salient_cues": "yellow_key:ahead"})]),
    _schema_demo(DEMOS[-1], [(30, {"place_signature": "corridor|white_wall"}),
                             (31, {"place_signature": "t_junction", "view_exits": "left",
                                   "salient_cues": "blue_frame:left"}),
                             (32, {"view_exits": "ahead", "salient_cues": "blue_frame:ahead"})]),
]
