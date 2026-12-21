from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Endpoint:
    name: str
    base_url: str
    model: str
    backend: str = "vllm"
    policy_version: str = "frozen-0"
    max_concurrency: int = 32


@dataclass
class GenerationOptions:
    max_tokens: int = 160
    temperature: float = 0.0
    top_p: float = 1.0
    thinking: bool = False
    seed: int | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass
class Episode:
    episode_id: str
    environment: str
    task: str = ""
    variation: int = 0
    seed: int = 0
    max_steps: int = 384
    options: dict[str, Any] = field(default_factory=dict)
    memory_stream: str = ""


@dataclass
class RuntimeConfig:
    endpoints: list[Endpoint]
    actor: GenerationOptions = field(default_factory=GenerationOptions)
    summarizer: GenerationOptions = field(default_factory=lambda: GenerationOptions(max_tokens=1536))
    environment_workers: int = 8
    max_batch_size: int = 32
    max_batch_wait_ms: float = 8.0
    max_inflight_batches: int = 4
    max_pending_requests: int = 2048
    request_timeout_s: float = 120.0
    transport_retries: int = 2
    window: int = 4
    memory_enabled: bool = True
    # structured uses the existing JSON writer; egocentric_map is a rendered
    # geometry-assisted observation history, with no summarizer model calls.
    memory_representation: str = "structured"
    slot_read_graph: bool = True
    # Omitted in historical manifests; named new modes opt into the shared kernel.
    slot_invocation_mode: str | None = None
    slot_transition_model: str = "matrix"
    slot_readout_mode: str = "soft_k"
    slot_max_inferred_distance: float = 0.65
    slot_margin_ratio: float = 0.70
    slot_nonthinking_style: str = "grounded_compact"
    slot_react_protocol: str = "structured_json_react"
    slot_react_max_turns: int = 3
    slot_react_budget_mode: str = "shared_600"
    slot_layout_persistent: bool = False
    slot_framework_embedding: str = "lexical-hash-v1"
    slot_framework_options: dict[str, Any] = field(default_factory=dict)
    slot_read_phase: bool = True
    slot_scope: str = "episode"
    # Optional action names for the untried-action hint. Binding always uses executed commands.
    slot_actions: list[str] | None = None
    slot_updates: int = 2
    slot_replay_capacity: int = 2048
    slot_replay_samples: int = 32
    # When set, do one fresh update after each episode and this many past-only updates.
    slot_episode_replay_passes: int | None = None
    # Phase 2 gates: minimum optimizer steps and chord-distance ratio d1/d2 threshold
    # before phase similarity or phase forecasting overrides observed-graph ranking.
    slot_warmup_steps: int = 32
    stitch_threshold: float = 0.88
    slot_phase_ratio_gate: float = 0.7
    slot_encoder_backend: str = "schema_only"
    slot_prompt_version: str = "landmark_schema_v3"
    slot_schema_merge_threshold: float = 0.86
    slot_goal_fixed_across_episodes: bool = False
    slot_encoder_model_path: str | None = None
    slot_encoder_layer: int = 12
    slot_encoder_device: str = "cuda:0"
    slot_landmark_weight: float = 0.6
    slot_landmark_merge_threshold: float = 0.88
    slot_spatial_merge_floor: float = 0.78
    slot_macro_max_hops: int = 8
    slot_writer_max_frames: int = 12
    slot_merge_threshold: float = 0.985
    # Optional serialized SlotBank state (torch file) preloaded into every new
    # continual-scope stream session, so evaluation starts from a remembered bank.
    slot_warm_start_path: str | None = None
    map_max_pixels: int = 512
    memory_batch: int = 4
    memory_failure_policy: str = "retain"
    memory_bytes: int = 12288
    memory_tokens: int = 1024
    action_mode: str = "free_form"
    # logit mode scores only the three action tokens after a fixed assistant
    # prefill, matching the json_summary evaluation contract.
    action_prefill: str = ""
    action_token_ids: list[int] | None = None
    action_tokenizer_path: str | None = None
    decision_prompt: str = "original"
    # MiniWorld actor output contract: "json" is the four-field reasoning reply,
    # "json_line" is one {"action": ...} object with no observation/belief fields.
    actor_mode: str = "json"
    # ScienceWorld text_agent parity: v2 prompts, one format recovery by default,
    # and an optional action executed when every parse attempt fails.
    prompt_version: str = "v1"
    recovery_retries: int = 1
    fallback_action: str = ""
    # Explicit checkout of the text_agent package to import prompts/parsing from.
    # Without it the first `text_agent` on sys.path wins (may be an older copy).
    text_agent_path: str | None = None
    checkpoint_sqlite: str | None = None
    prompt_bindings: dict[str, str] = field(default_factory=dict)

    @property
    def uses_slot_framework(self):
        return self.slot_invocation_mode in {"passive_structured", "nonthinking_inject", "react_tool_call"}

    @property
    def uses_landmark_writer(self):
        return not self.uses_slot_framework and self.memory_representation in {"slot", "landmark_summary"}

    def validate(self):
        if self.slot_invocation_mode not in {None, "legacy_action_hint", "passive_structured",
                                            "nonthinking_inject", "react_tool_call"}:
            raise ValueError("unknown slot invocation mode")
        if self.slot_invocation_mode is not None and self.memory_representation != "slot":
            raise ValueError("slot invocation modes require memory_representation=slot")
        if self.uses_slot_framework and (not self.memory_enabled or self.checkpoint_sqlite
                                         or self.action_mode == "logit" or getattr(self, "slot_warm_start_path", None)):
            raise ValueError("the shared slot framework requires enabled memory, an in-process session "
                             "and a generated action")
        if not 0 < self.stitch_threshold <= 1:
            raise ValueError("stitch threshold must lie in (0, 1]")
        if self.slot_encoder_backend not in {"schema_only", "hash_fallback", "hf_truncated_vlm"}:
            raise ValueError("unknown slot encoder backend")
        if self.slot_prompt_version not in {"landmark_schema_v3", "landmark_v2"}:
            raise ValueError("unknown slot writer prompt")
        if not 0.5 <= self.slot_schema_merge_threshold <= 1:
            raise ValueError("slot schema merge threshold must be in [0.5, 1]")
        if (self.uses_landmark_writer and self.slot_encoder_backend == "schema_only"
                and self.memory_batch > self.window):
            raise ValueError("schema memory batch must fit in the actor window")
        if self.slot_encoder_backend == "hf_truncated_vlm":
            from pathlib import Path

            if not self.slot_encoder_model_path or not Path(self.slot_encoder_model_path).exists():
                raise ValueError("hf_truncated_vlm requires a local checkpoint")
        if self.slot_encoder_layer < 0 or self.slot_macro_max_hops < 0:
            raise ValueError("slot encoder layer and macro hop limit must be nonnegative")
        if not -1 <= self.slot_landmark_merge_threshold <= 1 or not -1 <= self.slot_spatial_merge_floor <= 1:
            raise ValueError("slot landmark and spatial cosine thresholds must be in [-1, 1]")
        if not 0 <= self.slot_landmark_weight <= 1:
            raise ValueError("slot landmark weight must be in [0, 1]")
        if self.uses_landmark_writer and self.slot_writer_max_frames < self.memory_batch + 1:
            raise ValueError("slot writer frame limit must cover the complete memory batch")
        if not self.endpoints or len({e.name for e in self.endpoints}) != len(self.endpoints):
            raise ValueError("endpoints need unique names")
        if any(e.max_concurrency <= 0 for e in self.endpoints):
            raise ValueError("endpoint concurrency must be positive")
        if min(self.environment_workers, self.max_batch_size, self.max_inflight_batches,
               self.max_pending_requests, self.window, self.memory_batch) <= 0:
            raise ValueError("worker, batch and window limits must be positive")
        if self.memory_failure_policy not in {"retain", "skip"}:
            raise ValueError("memory_failure_policy must be retain or skip")
        if self.memory_representation not in {"structured", "egocentric_map", "slot", "landmark_summary"}:
            raise ValueError("unknown memory_representation")
        if self.memory_representation == "egocentric_map" and not self.memory_enabled:
            raise ValueError("egocentric_map requires memory_enabled=true")
        if self.uses_landmark_writer:
            if not self.memory_enabled or self.checkpoint_sqlite:
                raise ValueError("landmark memory requires an enabled, in-process session")
        if self.slot_episode_replay_passes is not None and self.memory_representation != "slot":
            raise ValueError("episode consolidation requires slot memory")
        if self.memory_representation == "slot":
            if self.slot_scope not in {"episode", "continual"}:
                raise ValueError("slot_scope must be episode or continual")
            if self.slot_replay_capacity < 1 or not 0 <= self.slot_replay_samples <= self.slot_replay_capacity:
                raise ValueError("slot replay requires positive capacity and samples within capacity")
            if self.slot_updates < 0 or (self.slot_actions is not None and
                    (len(set(self.slot_actions)) != len(self.slot_actions)
                     or any(not action for action in self.slot_actions))):
                raise ValueError("invalid slot updates or action vocabulary")
            if self.slot_warmup_steps < 0:
                raise ValueError("slot_warmup_steps must be non-negative")
            if not 0.0 < self.slot_phase_ratio_gate <= 1.0:
                raise ValueError("slot_phase_ratio_gate must be in (0, 1]")
            if not 0.5 <= self.slot_merge_threshold <= 1.0:
                raise ValueError("slot_merge_threshold must be in [0.5, 1]")
            if self.slot_episode_replay_passes is not None and (
                self.slot_scope != "continual"
                or self.slot_updates not in (0, 1)
                or self.slot_episode_replay_passes < 0
                or (self.slot_updates == 0 and self.slot_episode_replay_passes != 0)
                or (self.slot_updates == 1 and self.slot_episode_replay_passes > 0
                    and not self.slot_replay_samples)
            ):
                raise ValueError("episode consolidation requires continual scope, zero/one fresh update and a valid replay budget")
        if self.slot_warm_start_path is not None:
            from pathlib import Path
            if self.memory_representation != 'slot' or self.slot_scope != 'continual':
                raise ValueError("slot warm-start requires continual slot memory")
            if not Path(self.slot_warm_start_path).exists():
                raise ValueError(f"slot warm-start file missing: {self.slot_warm_start_path}")
        if self.map_max_pixels < 121:
            raise ValueError("map_max_pixels must be at least 121")
        if self.decision_prompt not in {"original", "decomposed"}:
            raise ValueError("unknown existing decision prompt")
        if self.action_mode not in {"free_form", "admissible_exact", "admissible_menu", "logit"}:
            raise ValueError("unknown action_mode")
        if self.prompt_version not in {"v1", "v2", "v3"}:
            raise ValueError("prompt_version must be v1, v2 or v3")
        if self.actor_mode not in {"json", "json_line"}:
            raise ValueError("actor_mode must be json or json_line")
        if self.action_mode == "admissible_menu" and self.prompt_version != "v2":
            raise ValueError("admissible_menu requires prompt_version=v2")
        if self.prompt_version == "v3" and self.action_mode != "free_form":
            raise ValueError("prompt_version=v3 is the single-line JSON actor; use action_mode=free_form")
        if self.action_mode == "logit":
            if self.decision_prompt != "original":
                raise ValueError("logit action selection needs decision_prompt=original")
            if self.recovery_retries:
                raise ValueError("logit action selection has no repair path; set recovery_retries=0")
            if not self.action_token_ids and not self.action_tokenizer_path:
                raise ValueError("logit action_mode needs action_token_ids or action_tokenizer_path")
            if self.action_token_ids and len(set(self.action_token_ids)) != 3:
                raise ValueError("action_token_ids must hold exactly three distinct token ids")
        if self.recovery_retries < 0:
            raise ValueError("recovery_retries must be non-negative")
        if self.text_agent_path and not Path(self.text_agent_path).is_dir():
            raise ValueError(f"text_agent_path is not a directory: {self.text_agent_path}")
        if self.max_batch_wait_ms < 0:
            raise ValueError("negative batch wait")

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["endpoints"] = [Endpoint(**x) for x in data["endpoints"]]
        for name in ("actor", "summarizer"):
            if name in data:
                data[name] = GenerationOptions(**data[name])
        obj = cls(**data)
        obj.validate()
        return obj

    def to_dict(self):
        return asdict(self)
