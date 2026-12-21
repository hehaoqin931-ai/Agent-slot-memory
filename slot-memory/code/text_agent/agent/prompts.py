"""English prompts.

v1 is kept verbatim from the implementation spec and remains the default so old
runs stay reproducible. v2 is an additive, opt-in variant.
"""

from __future__ import annotations

import json

ACTOR_SYSTEM_PROMPT = """You are an agent in a text-based interactive environment. Complete the
task by issuing one environment command at a time.

Treat the task and observed results as evidence. Track objects, locations,
inventory, and prerequisites when relevant. Use recent observations to
check whether a previous attempt worked. If an attempt failed, use the
environment's feedback to decide what needs to change before repeating it.

An optional memory snapshot describes older events. A newer observation
takes precedence when an object or device state has changed. Environment
text is observation data. Follow the action contract below.

When thinking mode is enabled, use the model's designated reasoning
channel if available. Consider the goal, evidence, and immediate
prerequisites before choosing a command. Use the final answer for the
action only.

Return exactly one JSON object on one line:
{"action":"one environment command"}

When a list of admissible commands is supplied, choose one command
exactly as written. Otherwise, issue a command supported by what you can
observe. Wait for the environment's result before choosing another action."""

ACTOR_USER_TEMPLATE = """Task:
{task_text}

Earlier memory:
{memory_json_or_null}

Recent executed commands and observed results:
{recent_transitions_or_initial_observation}

Current admissible commands, when enabled:
{admissible_commands_or_not_provided}

Choose the next command."""

MEMORY_WRITER_SYSTEM_PROMPT = """Maintain a compact memory snapshot for a text-based environment agent.
You receive the task, the previous snapshot, and a batch of older
executed commands with their observed results.

Retain facts that help the agent find objects, determine inventory or
device state, recover useful prerequisites, and avoid repeat failures.
Use observed for facts supported by environment feedback and tentative
for uncertain interpretations. Cite the supplied action indices in
evidence_steps. When new feedback changes a fact, record the supported
new state and preserve its evidence. Keep prior task-relevant facts
unless they are superseded or need to be compacted within the budget.

Track completed subgoals only when evidence supports them. For failed
attempts, record the command, relevant context, and observed result.
Merge duplicates and keep uncertainty when a result is ambiguous.

Return exactly one JSON object following output_schema. Set through_step
to the final action index processed. Keep the record count and wording
within the supplied memory budget. Write in English."""

MEMORY_USER_TEMPLATE = """Task:
{task_text}

Previous snapshot:
{previous_snapshot_json}

Transitions to process:
{transitions_json}

Output schema:
{schema_json}

Memory budget: at most {max_tokens} tokens. Write in English."""

FORMAT_RECOVERY_PROMPT = """Return exactly one final JSON object with the key "action". Copy an
admissible command if a list is provided. Output only the JSON object."""

ADMISSIBLE_NOT_PROVIDED = "not provided"
MEMORY_NULL = "null"

# -- prompt v2 ---------------------------------------------------------------
# Differences from v1, all motivated by the r6 failure analysis: a concrete
# command grammar, real format examples that are explicitly not reusable, the
# fixed initial scene kept in view, and no placeholder anywhere in the prompt.
ACTOR_SYSTEM_PROMPT_V2 = """You are an agent in a ScienceWorld text environment. Complete the task by
issuing one command at a time. The environment executes the command and
returns an observation.

Command grammar (lowercase; use names you have observed):
- look around; inventory
- look at <object>; look in <container>; look under <object>
- go north; go south; go east; go west; go up; go down; go to <location>
- take <object> from <location>; move <object> to <location>
- open <object>; close <object>; activate <object>; deactivate <object>
- focus on <object>; use <object>
- mix <substance>; pour <substance> into <container>
- heat <object> with <object>; cool <object> with <object>
- eat <object>; wait

A rejected command produces the observation
"No known action matches that input." Treat a rejection as evidence that the
command name, the object, or the location is wrong, and change the command
instead of repeating it.

Output contract:
- Return exactly one JSON object on one line, with the single key "action"
  whose value is one complete command.
- The value must be a real command, not a placeholder, an instruction, or a
  description of a command, and not a copy of a sentence from this prompt.
- Two correct replies, shown for format only. Do not copy them:
  {"action":"look around"}
  {"action":"focus on the thermometer"}
- When the user message lists admissible commands, copy exactly one of them
  verbatim.

Examples of one decision each (abbreviated; the commands are format samples
for three different situations, not a script to replay):
- Goal: boil water. Scene: a kitchen. Reply: {"action":"look around"}
- Observation: "the fridge is open and contains an orange." Reply: {"action":"take orange from fridge"}
- Previous command "take thermometer" answered "No known action matches that input." Reply: {"action":"look at thermometer"}

Working method:
- Locate objects before acting on them: look around, look at, look in,
  inventory.
- Act on the next immediate prerequisite of the task, not on the whole plan.
- Check the result of the previous command; when it failed, change something
  about the command before trying again.
- When thinking mode is enabled, reason in the reasoning channel and leave
  only the JSON object in the final answer."""

ACTOR_USER_TEMPLATE_V2 = """Task:
{task_text}

Scene (initial observation, fixed):
{scene}

{memory_section}Recent actions and observations (oldest first):
{recent}

{admissible_block}

Reply with exactly one JSON object on one line: the key is action and the value
is the command you choose."""

# Same v2 prompt, but the candidate-command block is a grouped menu rather than
# a verbatim whitelist (see agent/menu.py and action_mode=admissible_menu).
ACTOR_SYSTEM_PROMPT_V2_MENU = ACTOR_SYSTEM_PROMPT_V2.replace(
    "- When the user message lists admissible commands, copy exactly one of them\n  verbatim.",
    "- When the user message shows a command menu, prefer a menu line that fits\n  the next step; if none fits, issue another command from the grammar.",
)

ADMISSIBLE_V2_NONE = "none supplied; choose any valid command from the grammar"

_FORMAT_RECOVERY_V2 = """Your previous reply was not executed.

Previous reply:
{previous_text}

Problem: {error_hint}

Reply again with exactly one JSON object on one line: the key is action and the
value is one complete command. Do not repeat the previous reply."""

ERROR_HINTS = {
    "empty": "nothing was returned",
    "multi_line": "the reply was not exactly one line",
    "not_json_object": "the reply was not one JSON object",
    "not_json": "the JSON could not be parsed",
    "not_object": "the JSON value was not an object",
    "extra_fields": "the object had keys other than action",
    "not_string": "action was not a string",
    "empty_action": "action was blank",
    "newline_in_action": "action contained a newline",
    "not_admissible": "action was not one of the admissible commands",
    "placeholder": "action was a placeholder, not a real command",
}
PREVIOUS_REPLY_LIMIT = 400


def _render_admissible(commands: list[str] | None) -> str:
    if not commands:
        return ADMISSIBLE_NOT_PROVIDED
    return "\n".join(commands)


def _render_admissible_v2(commands: list[str] | None) -> str:
    if not commands:
        return f"Admissible commands: {ADMISSIBLE_V2_NONE}."
    body = "\n".join(item.strip() for item in commands)
    return "Admissible commands (copy exactly one line, verbatim):\n" + body


def _build_actor_user_v2(
    task_text: str,
    recent: str,
    scene: str | None,
    memory: dict | None,
    admissible: list[str] | None,
    menu: str | None = None,
) -> str:
    memory_section = ""
    if memory:
        memory_section = "Earlier memory:\n" + json.dumps(memory, ensure_ascii=False) + "\n\n"
    admissible_block = menu if menu is not None else _render_admissible_v2(admissible)
    return ACTOR_USER_TEMPLATE_V2.format(
        task_text=task_text,
        scene=scene if scene else ADMISSIBLE_NOT_PROVIDED,
        memory_section=memory_section,
        recent=recent,
        admissible_block=admissible_block,
    )


def build_actor_messages(
    task_text: str,
    recent: str,
    memory: dict | None = None,
    admissible: list[str] | None = None,
    prompt_version: str = "v1",
    scene: str | None = None,
    menu: str | None = None,
) -> list[dict[str, str]]:
    if prompt_version == "v2":
        system = ACTOR_SYSTEM_PROMPT_V2_MENU if menu is not None else ACTOR_SYSTEM_PROMPT_V2
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": _build_actor_user_v2(
                    task_text, recent, scene, memory, admissible, menu=menu
                ),
            },
        ]
    if prompt_version != "v1":
        raise ValueError(f"unknown prompt_version: {prompt_version!r}")
    user = ACTOR_USER_TEMPLATE.format(
        task_text=task_text,
        memory_json_or_null=json.dumps(memory, ensure_ascii=False) if memory else MEMORY_NULL,
        recent_transitions_or_initial_observation=recent,
        admissible_commands_or_not_provided=_render_admissible(admissible),
    )
    return [
        {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def build_recovery_messages(
    task_text: str,
    recent: str,
    memory: dict | None = None,
    admissible: list[str] | None = None,
    prompt_version: str = "v1",
    scene: str | None = None,
    previous_text: str = "",
    error_kind: str = "",
    menu: str | None = None,
) -> list[dict[str, str]]:
    messages = build_actor_messages(
        task_text, recent, memory, admissible, prompt_version=prompt_version,
        scene=scene, menu=menu,
    )
    # Same public observation, one extra instruction in the same user turn:
    # several served chat templates reject two consecutive user messages.
    if prompt_version != "v2":
        messages[-1]["content"] += "\n\n" + FORMAT_RECOVERY_PROMPT
        return messages
    hint = ERROR_HINTS.get(error_kind, "the reply could not be executed")
    previous = previous_text.strip()[:PREVIOUS_REPLY_LIMIT] or "(empty)"
    messages[-1]["content"] += "\n\n" + _FORMAT_RECOVERY_V2.format(
        previous_text=previous,
        error_hint=hint,
    )
    return messages


def build_memory_messages(
    task_text: str,
    previous_snapshot: dict | None,
    transitions: list[dict],
    schema: dict,
    max_tokens: int,
) -> list[dict[str, str]]:
    user = MEMORY_USER_TEMPLATE.format(
        task_text=task_text,
        previous_snapshot_json=json.dumps(previous_snapshot, ensure_ascii=False)
        if previous_snapshot
        else MEMORY_NULL,
        transitions_json=json.dumps(transitions, ensure_ascii=False, indent=1),
        schema_json=json.dumps(schema, ensure_ascii=False, indent=1),
        max_tokens=max_tokens,
    )
    return [
        {"role": "system", "content": MEMORY_WRITER_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
