"""Pydantic data contracts shared by every module."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field, field_validator

CRAFTER_ACTIONS: List[str] = [
    'noop', 'move_left', 'move_right', 'move_up', 'move_down',
    'do', 'sleep', 'place_stone', 'place_table', 'place_furnace',
    'place_plant', 'make_wood_pickaxe', 'make_stone_pickaxe',
    'make_iron_pickaxe', 'make_wood_sword', 'make_stone_sword',
    'make_iron_sword',
]

VITAL_STATS: Tuple[str, ...] = ('health', 'food', 'drink', 'energy')

ACHIEVEMENT_NAMES: List[str] = [
    'collect_coal', 'collect_diamond', 'collect_drink', 'collect_iron',
    'collect_sapling', 'collect_stone', 'collect_wood', 'defeat_skeleton',
    'defeat_zombie', 'eat_cow', 'eat_plant', 'make_iron_pickaxe',
    'make_iron_sword', 'make_stone_pickaxe', 'make_stone_sword',
    'make_wood_pickaxe', 'make_wood_sword', 'place_furnace', 'place_plant',
    'place_stone', 'place_table', 'wake_up',
]


class MemoryCategory(str, Enum):
    SPATIAL_RESOURCE = 'spatial_resource'
    CRAFTING_RULE = 'crafting_rule'
    GOAL_STATE = 'goal_state'
    FAILURE_LESSON = 'failure_lesson'


class MemoryScope(str, Enum):
    EPISODIC = 'episodic'
    SEMANTIC = 'semantic'


class StepObservation(BaseModel):
    episode_id: int
    step_id: int
    image_b64: str
    player_pos: Tuple[int, int]
    facing: Tuple[int, int]
    stats: Dict[str, int]
    inventory: Dict[str, int]
    achievements: Dict[str, int]
    hud_summary: str


class ActionDecision(BaseModel):
    action_name: str
    action_id: int
    current_subgoal: str
    memory_check: str
    precondition_check: str
    reasoning: str
    raw_response: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    parse_error: bool = False


class StepFeedback(BaseModel):
    prev_obs: StepObservation
    decision: ActionDecision
    next_obs: StepObservation
    reward: float
    done: bool
    pos_changed: bool
    stats_delta: Dict[str, int]
    inventory_delta: Dict[str, int]
    new_achievements: List[str]
    action_effective: bool
    verified_event_summary: str

    @field_validator('stats_delta', 'inventory_delta')
    @classmethod
    def _drop_zero_deltas(cls, value: Dict[str, int]) -> Dict[str, int]:
        return {k: int(v) for k, v in value.items() if int(v) != 0}


class MemoryItem(BaseModel):
    memory_id: str
    content: str
    category: MemoryCategory
    scope: MemoryScope
    episode_id: int
    step_id: int
    importance: float = Field(ge=0.0, le=10.0, default=5.0)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    access_count: int = 0
    last_accessed_step: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    superseded: bool = False


class RecallResult(BaseModel):
    items: List[MemoryItem]
    formatted_prompt_block: str
    token_estimate: int
    recall_latency_ms: float
    debug_info: Dict[str, Any] = Field(default_factory=dict)
