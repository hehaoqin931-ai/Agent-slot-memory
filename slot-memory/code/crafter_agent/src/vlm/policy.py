"""Decision schemas, strict parsing, and the bounded policy loop."""
from dataclasses import dataclass
import json
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..core.schemas import (ActionDecision, CRAFTER_ACTIONS, InvocationMode, NonThinkingOutputStyle,
                            ReActEnvelope, ReActProtocol, ReActStepTrace, ReActTurn, ToolCallRequest)
from ..memory.base import count_tokens, fit_lines
from ..memory.slot_tools import SlotToolExecutor, TOOLS, tool_specs
from .client import split_reasoning
from .prompts import messages_for


class ModeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: InvocationMode = InvocationMode.PASSIVE_STRUCTURED
    memory_budget_tokens: int = Field(600, ge=0, le=600)
    nonthinking_output_style: NonThinkingOutputStyle = NonThinkingOutputStyle.GROUNDED_COMPACT
    react_protocol: ReActProtocol = ReActProtocol.STRUCTURED_JSON_REACT
    max_react_turns: int = Field(3, ge=1, le=4)
    token_budget_mode: Literal["shared_600", "unconstrained"] = "shared_600"
    header_max_tokens: int = Field(80, ge=0, le=80)
    total_tool_budget_tokens: int = Field(600, ge=0, le=600)
    enable_thinking: bool = False
    temperature: float | None = Field(None, ge=0, le=2)
    max_tokens: int | None = Field(None, ge=1)
    max_retries: int = Field(2, ge=0, le=2)

    @property
    def compact(self):
        return self.mode == InvocationMode.NONTHINKING_INJECT

    def budget(self):
        return min(self.memory_budget_tokens, 350) if self.compact and "memory_budget_tokens" not in (
            self.model_fields_set
        ) else min(self.memory_budget_tokens, 450 if self.compact else 600)

    def generation_options(self):
        output_max = self.max_tokens or (280 if self.mode == InvocationMode.REACT_TOOL_CALL else 400)
        if self.compact:
            output_max = 32 if self.nonthinking_output_style == NonThinkingOutputStyle.ACTION_ONLY else 96
        return dict(thinking=False if self.compact else self.enable_thinking,
                    temperature=self.temperature if self.temperature is not None else (0.0 if self.compact else 0.2),
                    max_tokens=output_max)


def strict_json(text):
    def unique(pairs):
        result = {}
        for key, val in pairs:
            if key in result:
                raise ValueError("Duplicate JSON field")
            result[key] = val
        return result

    text = text.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    value = json.loads(text, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def action_schema(options, actions):
    keys = ["action_name"]
    if not options.compact:
        keys = ["memory_check", "precondition_check", "current_subgoal", "reasoning", *keys]
    elif options.nonthinking_output_style == NonThinkingOutputStyle.GROUNDED_COMPACT:
        keys = ["mem_ref", "subgoal", *keys]
    properties = {key: {"type": "string"} for key in keys}
    if actions:
        properties["action_name"]["enum"] = actions
    return {"type": "object", "properties": properties, "required": keys, "additionalProperties": False}


def envelope_schema(action, forced):
    action_branch = {"thought": {"type": "string"}, "decision_type": {"const": "env_action"},
                     "tool_call": {"type": "null"}, "env_action": action}
    tool_branch = {"thought": {"type": "string"}, "decision_type": {"const": "tool_call"},
                   "tool_call": {"type": "object", "properties": {
                       "name": {"type": "string", "enum": list(TOOLS)},
                       "arguments": {"type": "object"},
                   }, "required": ["name", "arguments"], "additionalProperties": False},
                   "env_action": {"type": "null"}}
    # Root object keeps OpenAI validators compatible; branch constraints apply locally too.
    merged = {key: {"anyOf": [action_branch[key], tool_branch[key]]} for key in action_branch}
    if forced:
        merged = action_branch
    return {"type": "object", "properties": merged, "required": list(merged), "additionalProperties": False}


def _action(payload, schema):
    if set(payload) != set(schema["required"]) or any(not isinstance(val, str) for val in payload.values()):
        raise ValueError("Incorrect JSON fields")
    action = payload["action_name"]
    if not action.strip() or ("enum" in schema["properties"]["action_name"]
                              and action not in schema["properties"]["action_name"]["enum"]):
        raise ValueError("Action outside the current action vocabulary")
    if len(payload.get("subgoal", "").split()) > 10:
        raise ValueError("Subgoal exceeds ten words")
    return payload


def _header(slot, obs, options, counter):
    budget = min(options.header_max_tokens, options.total_tool_budget_tokens)
    matches = slot.locate_state(obs, top_k=1)
    top = matches[0] if matches else None
    rules = [item for item in slot.rules.items if item.scope == "semantic"
             and (item.episode_id, item.step_id) <= (obs.episode_id, obs.step_id)]
    row = (f"nodes={len(slot.visible_nodes(obs))} observed_edges={len(slot.visible_edges(obs))} "
           f"semantic_rules={len(rules)} phase_gate={'ready' if slot.phase_ready(obs) else 'cold'} "
           f"no_effect_streak={slot.streak} max_tool_turns={options.max_react_turns}")
    if top is not None:
        row += f" top={top.combined_score:.2f}/{top.origin}"
    return fit_lines([row, "tools=" + ",".join(TOOLS)], budget, counter)


@dataclass
class DecisionResult:
    decision: ActionDecision | None
    memory_tokens: int
    memory_latency_ms: float
    calls: int


class DecisionSession:
    """One environment step. Tool and repair calls share the ReAct call cap."""

    def __init__(self, options, obs, memory, subgoal="", *, task="", crafter=True, counter=count_tokens, recall_enabled=True):
        self.options, self.obs, self.memory = options, obs, memory
        self.react = options.mode == InvocationMode.REACT_TOOL_CALL
        self.native = self.react and options.react_protocol == ReActProtocol.NATIVE_TOOLS
        self.legal = obs.legal_actions if obs.legal_actions is not None else (CRAFTER_ACTIONS if crafter else None)
        self.schema = action_schema(options, self.legal)
        self.started = perf_counter()
        if self.react:
            block = _header(memory, obs, options, counter)
            budget = options.total_tool_budget_tokens - counter(block)
            if options.token_budget_mode == "unconstrained":
                budget = None
            self.executor = SlotToolExecutor(memory, obs, budget, counter)
            self.trace = ReActStepTrace()
        else:
            kwargs = {}
            if hasattr(memory, "locate_state"):
                kwargs = dict(compact=options.compact, legacy=options.mode == InvocationMode.LEGACY_ACTION_HINT)
            recall = memory.recall(obs, subgoal, **kwargs) if recall_enabled else None
            block = recall.formatted_prompt_block if recall is not None else ""
            block = fit_lines(block.splitlines(), options.budget(), counter)
            self.trace = None
        self.memory_tokens = counter(block)
        self.memory_latency = (perf_counter() - self.started) * 1000
        self.messages = messages_for(obs, block, subgoal, options, self.schema,
                                     warning=getattr(memory, "streak", 0) >= 3,
                                     tools=json.dumps(tool_specs(), separators=(",", ":")) if self.react and not self.native else "",
                                     task=task, crafter=crafter)
        self.calls = self.errors = self.reasoning_only = self.prompt_tokens = self.completion_tokens = 0
        self.pending = None
        self.result = None
        self.raw_response = ""
        self.force_announced = False

    def _forced(self):
        return self.react and (self.calls >= self.options.max_react_turns or (
            self.executor.remaining is not None and self.executor.remaining <= 40))

    async def actor(self, transport):
        forced = self._forced()
        if forced and not self.force_announced:
            self.trace.forced_termination = True
            self.messages.append({"role": "user", "content":
                "[SYSTEM BUDGET NOTICE: Memory tool budget or turn limit reached. You MUST output final env_action now.]"})
            self.force_announced = True
        schema, tools, choice = self.schema, None, None
        if self.native:
            submit = {"type": "function", "function": {"name": "submit_env_action",
                      "description": "Submit one final environment action.", "parameters": self.schema}}
            tools = [submit] if forced else [*tool_specs(), submit]
            choice = {"type": "function", "function": {"name": "submit_env_action"}} if forced else "required"
        elif self.react:
            schema = envelope_schema(self.schema, forced)
        else:
            schema = self.schema
        reply = await transport.generate(list(self.messages), schema=schema, tools=tools, tool_choice=choice,
                                         **self.options.generation_options())
        self.calls += 1
        self.prompt_tokens += reply.prompt_tokens
        self.completion_tokens += reply.completion_tokens
        final, reason = split_reasoning(reply.final_text, reply.reasoning_text)
        self.raw_response = final
        if reply.finish_reason == "length" and not final and reason:
            self.reasoning_only += 1
        try:
            if self.native:
                if len(reply.tool_calls or []) != 1:
                    raise ValueError("Expected exactly one tool or submit call")
                native_call = reply.tool_calls[0]
                name = native_call["function"]["name"]
                args = strict_json(native_call["function"]["arguments"])
                if name == "submit_env_action":
                    return self._finish(_action(args, self.schema), reply)
                if forced:
                    raise ValueError("Only submit_env_action is available")
                request = ToolCallRequest(call_id=native_call["id"], tool_name=name, arguments=args)
                self.messages.append({"role": "assistant", "content": final or None, "tool_calls": [native_call]})
                self.pending = (request, reply)
                return "tool"
            if self.options.compact and "\n" in final:
                raise ValueError("Compact mode requires a single JSON line")
            payload = strict_json(final)
            if self.react:
                envelope = ReActEnvelope.model_validate(payload)
                if set(payload) != {"thought", "decision_type", "tool_call", "env_action"}:
                    raise ValueError("The ReAct envelope requires all four fields")
                if envelope.decision_type == "env_action":
                    return self._finish(_action(envelope.env_action, self.schema), reply)
                if forced or set(envelope.tool_call) != {"name", "arguments"}:
                    raise ValueError("Tool call unavailable or malformed")
                request = ToolCallRequest(call_id=str(self.calls), tool_name=envelope.tool_call["name"],
                                          arguments=envelope.tool_call["arguments"])
                self.messages.append({"role": "assistant", "content": final})
                self.pending = (request, reply)
                return "tool"
            return self._finish(_action(payload, self.schema), reply)
        except (ValueError, ValidationError, KeyError, TypeError):
            self.errors += 1
            if self.errors > self.options.max_retries or (
                self.react and self.calls >= self.options.max_react_turns + 1
            ):
                return self._finish(None, reply)
            self.messages.append({"role": "user", "content":
                "The previous output was invalid. Follow the current response schema and legal action list."})
            return "repair"

    def tool(self):
        request, reply = self.pending
        result = self.executor.execute(request)
        self.trace.total_tool_calls += 1
        self.trace.duplicate_calls_blocked += int(result.status == "cached_duplicate")
        self.trace.total_tool_tokens += result.token_estimate
        self.trace.turns.append(ReActTurn(
            turn_index=self.calls, decision_type="tool_call", tool_call=request,
            tool_observation=result, prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens, latency_ms=reply.latency_ms,
        ))
        self.memory_tokens += result.token_estimate
        self.memory_latency += result.latency_ms
        if self.native:
            self.messages.append({"role": "tool", "tool_call_id": request.call_id, "content": result.formatted_text})
        else:
            self.messages.append({"role": "user", "content": result.formatted_text})
        self.pending = None

    def _finish(self, payload, reply):
        if self.trace is not None:
            self.trace.turns.append(ReActTurn(turn_index=self.calls, decision_type="env_action",
                prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens, latency_ms=reply.latency_ms))
        failed = payload is None
        payload = payload or {}
        fallback = "noop" if self.legal and "noop" in self.legal else ""
        action = payload.get("action_name", fallback)
        self.result = DecisionResult(
            ActionDecision(action_name=action, action_id=self.legal.index(action) if self.legal and action else -1,
                           current_subgoal=payload.get("current_subgoal", payload.get("subgoal", "")),
                           memory_check=payload.get("memory_check", ""), precondition_check=payload.get("precondition_check", ""),
                           reasoning=payload.get("reasoning", ""), raw_response=self.raw_response,
                           invocation_mode=self.options.mode, mem_ref=payload.get("mem_ref", ""),
                           parse_error=failed, reasoning_only_truncation=self.reasoning_only,
                           react_trace=self.trace, prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens,
                           latency_ms=(perf_counter() - self.started) * 1000),
            self.memory_tokens, self.memory_latency, self.calls,
        )
        return "done"


async def decide(options, obs, memory, transport, subgoal="", **kwargs):
    session = DecisionSession(options, obs, memory, subgoal, **kwargs)
    while session.result is None:
        if await session.actor(transport) == "tool":
            session.tool()
    return session.result
