from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field, model_validator

CRAFTER_ACTIONS: List[str] = [
    "noop", "move_left", "move_right", "move_up", "move_down",
    "do", "sleep", "place_stone", "place_table", "place_furnace",
    "place_plant", "make_wood_pickaxe", "make_stone_pickaxe",
    "make_iron_pickaxe", "make_wood_sword", "make_stone_sword",
    "make_iron_sword",
]

# 全局禁用的指令式建议键（Anti-Prescription Invariant）
BANNED_PRESCRIPTIVE_KEYS: frozenset[str] = frozenset({
    "suggested_action",
    "recommended_action",
    "next_action",
    "recommended_plan",
    "untried_in_recorded_matches",
})


class MemoryCategory(str, Enum):
    SPATIAL_RESOURCE = "spatial_resource"
    CRAFTING_RULE = "crafting_rule"
    GOAL_STATE = "goal_state"
    FAILURE_LESSON = "failure_lesson"


class MemoryScope(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class InvocationMode(str, Enum):
    PASSIVE_STRUCTURED = "passive_structured"
    NONTHINKING_INJECT = "nonthinking_inject"
    REACT_TOOL_CALL = "react_tool_call"
    # 仅用于受控对照实验，禁止作为默认生产模式
    LEGACY_ACTION_HINT = "legacy_action_hint"


class NonThinkingOutputStyle(str, Enum):
    GROUNDED_COMPACT = "grounded_compact"
    ACTION_ONLY = "action_only"


class ReActProtocol(str, Enum):
    NATIVE_TOOLS = "native_tools"
    STRUCTURED_JSON_REACT = "structured_json_react"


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
    # 可选公共字段：在无原生坐标或文本环境时保留纯文本/局部视觉编码支持
    public_text: str = ""
    raw_image_path: Optional[str] = None
    sleeping: bool = False
    legal_actions: Optional[List[str]] = None


class EvidenceProvenance(BaseModel):
    """所有记忆与工具输出必须携带的可追溯来源，严禁伪造置信度或推荐标签。"""
    model_config = ConfigDict(extra="forbid")

    evidence_type: Literal["observed", "inferred", "verified_rule", "uncertain"]
    origin: Literal["current_episode", "prior_episode", "semantic"]
    episode_id: int | str
    step_id: int
    written_at_step: int
    visit_count: int = 0
    phase_similarity: Optional[float] = None
    prediction_similarity: Optional[float] = None
    chord_distance: Optional[float] = None
    margin_ratio: Optional[float] = None


class ActionOutcomeEvidence(BaseModel):
    """客观的动作条件后果描述：只汇报事实或门控预测，不包含推荐指令。"""
    model_config = ConfigDict(extra="forbid")

    action_name: str
    evidence_type: Literal["observed", "inferred", "uncertain"]
    observed_count: int = 0
    effective_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    verified_delta_summary: str
    blocked: bool = False
    target_pos: Optional[Tuple[int, int]] = None
    provenance: EvidenceProvenance
    probabilities: Dict[str, float] = Field(default_factory=dict)


class StateMatchEvidence(BaseModel):
    """相位重定位匹配节点摘要。"""
    model_config = ConfigDict(extra="forbid")

    node_id: str
    state_cluster_id: str
    origin: Literal["current_episode", "prior_episode"]
    episode_id: int | str
    step_id: int
    combined_score: float
    raw_similarity: float
    phase_similarity: Optional[float] = None
    prediction_similarity: Optional[float] = None
    observed_successor_bonus: bool = False
    pos: Optional[Tuple[int, int]] = None
    cues: List[str] = Field(default_factory=list)
    verified_summary: str = ""


class PathStepEvidence(BaseModel):
    """观察图或严格门控推断图中的单步转移证据（不作为强制动作指令）。"""
    model_config = ConfigDict(extra="forbid")

    from_state: str
    action_name: str
    to_state: str
    evidence_type: Literal["observed", "inferred"]
    visit_count: int = 0
    chord_distance: Optional[float] = None
    to_cues: List[str] = Field(default_factory=list)
    provenance: Optional[EvidenceProvenance] = None


class MemoryIndexHeader(BaseModel):
    """Mode C (ReAct) 每步首屏注入的极简记忆索引头（50-80 tokens）。"""
    model_config = ConfigDict(extra="forbid")

    indexed_nodes: int
    episodic_observed_edges: int
    semantic_verified_rules: int
    top_match_origin: Optional[Literal["current_episode", "prior_episode"]] = None
    top_phase_similarity: Optional[float] = None
    phase_gate_ready: bool
    consecutive_ineffective_steps: int = 0
    active_warning: Optional[str] = None
    available_tools: List[str]
    remaining_memory_tokens: int


class ToolCallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: Literal[
        "slot_locate_state",
        "slot_query_outcomes",
        "slot_trace_path",
        "slot_search_rules",
    ]
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ToolCallObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: str
    status: Literal["ok", "cached_duplicate", "budget_exhausted", "invalid_args"]
    payload: Dict[str, Any]
    formatted_text: str
    token_estimate: int
    latency_ms: float


class ReActTurn(BaseModel):
    turn_index: int
    thought: str = ""
    decision_type: Literal["tool_call", "env_action"]
    tool_call: Optional[ToolCallRequest] = None
    tool_observation: Optional[ToolCallObservation] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class ReActEnvelope(BaseModel):
    """structured_json_react 协议下每轮 VLM 输出的严格信封契约。"""
    model_config = ConfigDict(extra="forbid")

    thought: str = Field(min_length=1, max_length=600)
    decision_type: Literal["tool_call", "env_action"]
    tool_call: Optional[Dict[str, Any]] = None
    env_action: Optional[Dict[str, Any]] = None

    @model_validator(mode="after")
    def check_branch_consistency(self) -> "ReActEnvelope":
        if self.decision_type == "tool_call":
            if not self.tool_call or self.env_action is not None:
                raise ValueError("decision_type='tool_call' requires tool_call and null env_action")
        else:
            if not self.env_action or self.tool_call is not None:
                raise ValueError("decision_type='env_action' requires env_action and null tool_call")
        return self


class ReActStepTrace(BaseModel):
    turns: List[ReActTurn] = Field(default_factory=list)
    total_tool_calls: int = 0
    duplicate_calls_blocked: int = 0
    total_tool_tokens: int = 0
    forced_termination: bool = False


class ActionDecision(BaseModel):
    action_name: str
    action_id: int
    current_subgoal: str
    memory_check: str
    precondition_check: str
    reasoning: str
    raw_response: str
    invocation_mode: InvocationMode = InvocationMode.PASSIVE_STRUCTURED
    mem_ref: str = ""
    parse_error: bool = False
    reasoning_only_truncation: int = 0
    react_trace: Optional[ReActStepTrace] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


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
    importance: float = 5.0
    public_effect: Optional[bool] = None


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
    superseded: bool = False
    verified_count: int = 1
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RecallResult(BaseModel):
    items: List[MemoryItem]
    formatted_prompt_block: str
    token_estimate: int
    recall_latency_ms: float
    debug_info: Dict[str, Any] = Field(default_factory=dict)
