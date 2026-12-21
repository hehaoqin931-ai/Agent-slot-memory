"""Four scope-limited read-only tools and their shared per-step budget."""
import json
from time import perf_counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..core.schemas import CRAFTER_ACTIONS, ToolCallObservation, ToolCallRequest
from .base import count_tokens
from .slot_renderer import sanitize


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Locate(ToolArgs):
    focus: str = Field("", max_length=240)
    scope: Literal["episodic", "semantic", "both"] = "both"
    top_k: int = Field(3, ge=1, le=5)


class Outcomes(ToolArgs):
    candidate_actions: list[Annotated[str, Field(min_length=1, max_length=240)]] = Field(min_length=1, max_length=4)
    mode: Literal["observed_only", "fused"] = "fused"


class Trace(ToolArgs):
    target_query: str = Field(min_length=1, max_length=240)
    max_hops: int = Field(6, ge=1, le=10)
    allow_inferred: bool = False


class Search(ToolArgs):
    query: str = Field(min_length=1, max_length=240)
    category: Literal["all", "crafting_rule", "failure_lesson", "spatial_resource"] = "all"
    top_k: int = Field(4, ge=1, le=6)


TOOLS = {
    "slot_locate_state": (Locate, "Find past states that resemble the current public observation."),
    "slot_query_outcomes": (Outcomes, "Look up observations and gated predictions for 1–4 actions."),
    "slot_trace_path": (Trace, "Find a witnessed path to a known state or resource cue."),
    "slot_search_rules": (Search, "Retrieve verified crafting facts and failure lessons."),
}


def tool_specs():
    return [{"type": "function", "function": {"name": name, "description": description,
             "parameters": schema.model_json_schema()}} for name, (schema, description) in TOOLS.items()]


def _json(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class SlotToolExecutor:
    def __init__(self, slot, obs, budget=600, counter=count_tokens):
        self.slot, self.obs, self.budget, self.counter = slot, obs, budget, counter
        self.remaining = budget
        self.seen = set()

    def execute(self, request: ToolCallRequest):
        started = perf_counter()
        status = "ok"
        try:
            parsed = TOOLS[request.tool_name][0].model_validate(request.arguments)
            if isinstance(parsed, Outcomes):
                legal = CRAFTER_ACTIONS if self.obs.legal_actions is None else self.obs.legal_actions
                if any(action not in legal for action in parsed.candidate_actions):
                    raise ValueError("candidate action outside current legal menu")
            serialized = parsed.model_dump(mode="json")
            if isinstance(parsed, Outcomes):
                serialized["candidate_actions"] = sorted(set(parsed.candidate_actions))
            key = request.tool_name, _json(serialized)
            if key in self.seen:
                status, payload = "cached_duplicate", {"status": "cached_duplicate", "message": "Reuse the earlier result."}
            else:
                self.seen.add(key)
                payload = self._query(parsed)
        except (ValidationError, ValueError):
            status, payload = "invalid_args", {"status": "invalid_args", "message": "Use the declared tool parameters."}
        payload = sanitize(payload)
        formatted = _json(payload)
        if self.remaining is not None and self.counter(formatted) > self.remaining:
            # Omit lower-ranked evidence before resorting to a budget status.
            list_key = next((key for key, value in payload.items() if isinstance(value, list)), None)
            while list_key and len(payload[list_key]) > 1 and self.counter(formatted) > self.remaining:
                if list_key == "path_steps":
                    # Never make a partial path look like it reached its target.
                    break
                payload[list_key].pop()
                formatted = _json(payload)
            if self.counter(formatted) > self.remaining:
                status, payload = "budget_exhausted", {"status": "budget_exhausted"}
                formatted = _json(payload)
                if self.counter(formatted) > self.remaining:
                    payload, formatted = {}, ""
        used = self.counter(formatted)
        if self.remaining is not None:
            self.remaining -= used
            if status == "budget_exhausted":
                self.remaining = 0
        return ToolCallObservation(
            call_id=request.call_id, tool_name=request.tool_name, status=status,
            payload=payload, formatted_text=formatted, token_estimate=used,
            latency_ms=(perf_counter() - started) * 1000,
        )

    def _query(self, args):
        if isinstance(args, Locate):
            values = self.slot.locate_state(self.obs, args.focus, args.scope, args.top_k, audit=True)
            return {"matches": [item.model_dump(exclude_none=True, mode="json") for item in values]}
        if isinstance(args, Outcomes):
            values = self.slot.query_action_outcomes(self.obs, args.candidate_actions, args.mode, audit=True)
            return {"matched_state_cluster": self.slot._source_state(self.obs),
                    "outcomes": [item.model_dump(exclude_none=True, mode="json") for item in values]}
        if isinstance(args, Trace):
            values = self.slot.trace_path(self.obs, args.target_query, args.max_hops, args.allow_inferred)
            return {"found": bool(values), "inferred_hops": sum(it.evidence_type == "inferred" for it in values),
                    "path_steps": [item.model_dump(exclude_none=True, mode="json") for item in values]}
        values = self.slot.search_rules(self.obs, args.query, args.category, args.top_k)
        return {"rules": [item.model_dump(exclude={"metadata"}, mode="json") for item in values]}
