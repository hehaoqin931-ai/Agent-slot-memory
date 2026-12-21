from dataclasses import dataclass
import json
import re

import numpy as np

from cognitive_map_e0sem.agent_runtime.env_pool import OBJECT_TO_IDX


ACTION_NAMES = ['left', 'right', 'forward', 'pickup', 'toggle']
ACTION_IDS = {'left': 0, 'right': 1, 'forward': 2, 'pickup': 3, 'toggle': 5}
HISTORY_K = 5
COLORS = ['red', 'green', 'blue', 'purple', 'yellow', 'grey']
OBJECT_NAMES = {value: name for name, value in OBJECT_TO_IDX.items()}

SYSTEM = """You control an agent in MiniGrid-DoorKey-8x8, one action per turn.

TASK AND RULES
Obtain the yellow key, unlock and open the yellow door, then enter the green goal.
You see a 7x7 egocentric partial view. You are at bottom-center, facing up.
Grey means wall; black may be empty or unseen. A small yellow shape is a key;
solid yellow is a locked door, a yellow frame is closed, and a green frame is open.
The attached RGB and local text describe the same current view. Text distinguishes
empty cells from unseen cells. Unseen cells are unknown, not traversable evidence.
Offsets are (right, forward) relative to you now, not global coordinates.
Trust the supplied inventory and environment outcomes, not imagined carried items.

ACTION PRECONDITIONS
- left/right: rotate 90 degrees in place; they do not move you.
- forward: move exactly one cell ahead, only if that cell is passable.
- pickup: only the key directly ahead, exactly one cell away, with empty hands.
  Seeing a key elsewhere does not make pickup work; approach and face it first.
- toggle: only an adjacent door directly ahead; a locked door needs a matching key.
- drop/done are not task actions. Reaching the goal ends the episode automatically.
Do not repeat a failed action while its conditions are unchanged.
Use turns to face a useful direction, then move or interact; do not turn aimlessly.

OUTPUT
Choose only from the current ALLOWED ACTIONS. Reply with one line: Action: <word>
Do not output a state claim, position, facing, explanation, or additional actions."""

REFLECTION_SYSTEM = """You are a brief independent planning pass for a MiniGrid agent.
Use only the attached current RGB view, local observation text, inventory sensor,
and executed-action feedback. Do not infer unseen layout or claim hidden position.
Return exactly one JSON object with string keys check, subgoal, and next.
subgoal must be one of get_key, unlock_door, reach_goal, explore.
Keep check and next concise and grounded in the supplied evidence. This is a
short decision aid, not a long chain-of-thought."""

REFLECTION_SUBGOALS = {'get_key', 'unlock_door', 'reach_goal', 'explore'}


@dataclass
class Observation:
    image: np.ndarray
    context: dict


def describe_cell(cell):
    obj, color, state = map(int, cell)
    name = OBJECT_NAMES[obj]
    if name == 'door':
        return f'{COLORS[color]} {("open", "closed", "locked")[state]} door'
    if name in ('key', 'ball', 'box'):
        return f'{COLORS[color]} {name}'
    return name


def local_context(partial, carrying):
    view = partial.shape[0]
    center = view // 2
    front = partial[center, view - 2]
    obj, color, state = map(int, front)
    inventory = ({'type': carrying.type, 'color': carrying.color}
                 if carrying is not None else None)
    visible = []
    for y in range(view - 1, -1, -1):
        for x in range(view):
            if (x, y) == (center, view - 1) or int(partial[x, y, 0]) in (0, 1, 3):
                continue
            visible.append(f'{describe_cell(partial[x, y])}@({x - center},{view - 1 - y})')
    allowed = ['left', 'right']
    blocked = {}
    if obj in (1, 3, 8) or (obj == 4 and state == 0):
        allowed.append('forward')
    else:
        blocked['forward'] = f'front cell is {describe_cell(front)}'
    if obj == 5 and inventory is None:
        allowed.append('pickup')
    else:
        blocked['pickup'] = ('hands already occupied' if inventory is not None
                             else 'no key directly ahead')
    if obj == 4 and (state != 2 or (inventory is not None and
                                  inventory['type'] == 'key' and inventory['color'] == COLORS[color])):
        allowed.append('toggle')
    else:
        blocked['toggle'] = ('locked door requires a matching key' if obj == 4
                             else 'no door directly ahead')
    return {
        'front': describe_cell(front), 'visible_objects': visible,
        'inventory': inventory, 'allowed_actions': allowed, 'blocked_actions': blocked,
        'source': 'current visibility-masked gen_obs image and explicit inventory sensor',
    }


def build_step(goal, history, step, context, reflection=None):
    inventory = context['inventory']
    holding = f"{inventory['color']} {inventory['type']}" if inventory else 'empty hands'
    recent = '\n'.join(history[-HISTORY_K:]) or '(none)'
    blocked = '\n'.join(f'- {action}: {reason}' for action, reason in context['blocked_actions'].items()) or '(none)'
    visible = '; '.join(context['visible_objects']) or '(none)'
    text = (f'TASK\n{goal}\n\nCURRENT LOCAL OBSERVATION\n'
            f'Front cell (0,1): {context["front"]}\n'
            f'Visible objects/obstacles (right,forward): {visible}\n'
            f'RELIABLE INVENTORY\n{holding}\n\n'
            f'RECENT ENVIRONMENT FEEDBACK (oldest to newest)\n{recent}\n\n'
            f'UNAVAILABLE ACTIONS\n{blocked}\n\n'
            f'ALLOWED ACTIONS\n{", ".join(context["allowed_actions"])}\n'
            f'Step {step}. Choose one allowed action. Reply: Action: <word>')
    if reflection is not None:
        text += ('\n\nPREVIOUS REFLECTION (MODEL SUGGESTION, NOT OBSERVATION)\n'
                 f'CHECK: {reflection["check"]}\n'
                 f'SUBGOAL: {reflection["subgoal"]}\n'
                 f'NEXT: {reflection["next"]}\n'
                 'Verify this suggestion against the current sensors and feedback; '
                 'the current allowed-action list always takes precedence.')
    return text


def build_reflection(goal, history, step, context, trigger_reasons):
    base = build_step(goal, history, step, context)
    reasons = ', '.join(trigger_reasons)
    return (f'{base}\n\nREFLECTION TRIGGER\n{reasons}\n\n'
            'Return exactly one JSON object, with no markdown or extra text, in this schema: '
            '{"check":"one verified observation or recent outcome", '
            '"subgoal":"get_key|unlock_door|reach_goal|explore", '
            '"next":"one concise immediate intention"}. '
            'Do not choose or output an action. Do not repeat the full history.')


def parse_reflection(text):
    try:
        value = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if (not isinstance(value, dict) or set(value) != {'check', 'subgoal', 'next'} or
            not all(isinstance(value[key], str) for key in ('check', 'subgoal', 'next'))):
        return None
    normalized = {key: value[key].strip() for key in ('check', 'subgoal', 'next')}
    if (not normalized['check'] or not normalized['next'] or
            normalized['subgoal'] not in REFLECTION_SUBGOALS or
            len(normalized['check']) > 200 or len(normalized['next']) > 200):
        return None
    return normalized


def parse_action(text):
    match = re.fullmatch(r'Action:[ \t]*(\w+)', text.strip(), re.I)
    if match is None:
        return None, False
    word = match[1].lower()
    return word, word in ACTION_IDS


def feedback(action, outcome, context):
    detail = {
        'blocked': f'front cell was {context["front"]}',
        'nothing to pickup': 'no key directly ahead; pickup does not approach a distant key',
        'already carrying': 'hands already occupied; do not pick up again',
        'nothing to toggle': 'no operable door directly ahead',
    }.get(outcome)
    return f'{action}->{outcome}' + (f' ({detail})' if detail else '')
