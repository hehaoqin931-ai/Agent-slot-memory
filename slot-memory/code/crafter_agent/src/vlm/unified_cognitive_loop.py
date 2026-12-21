"""Shared perception prefix and bounded automatic or tool-driven decisions."""
from dataclasses import dataclass, field
import json

from ..core.perception_and_memory_api import (
    DIRECTIONS, VISUAL_VOCAB, PerceptionOutput, evidence_block, evidence_safe, perception_json,
)
from .policy import strict_json

_STRING = {"type": "string"}


def _object(properties, optional=()):
    return {"type": "object", "properties": properties, "additionalProperties": False,
            "required": [key for key in properties if key not in optional]}


def _enum(values):
    return {"type": "string", "enum": list(values)}


def _integer(lo, hi):
    return {"type": "integer", "minimum": lo, "maximum": hi}


def _array(items, lo, hi):
    return {"type": "array", "items": items, "minItems": lo, "maxItems": hi}


PERCEPTION_SCHEMA = _object({
    "facing_dir": _enum(DIRECTIONS), "facing_tile": _enum(VISUAL_VOCAB),
    "adjacent": _object({name: _enum(VISUAL_VOCAB) for name in DIRECTIONS}),
    "nearby_visible": _array(_enum(VISUAL_VOCAB), 0, 6), "analysis": _STRING,
})


def action_schema(actions):
    return _object({"action_name": _enum(actions), "rationale": _STRING})


def react_schema(actions, force_act):
    branches = {"act": action_schema(actions)}
    if not force_act:
        branches.update(
            memory_search=_object({"query": _STRING, "top_k": _integer(1, 6)}, ("top_k",)),
            memory_rollout=_object({
                "sequences": _array(_array(_enum(actions), 1, 3), 1, 4),
                "depth": _integer(1, 3),
            }, ("depth",)),
        )
    # XGrammar selects the union branch without applying sibling constraints.
    # Each branch therefore describes the entire envelope, with a disjoint call.
    return {"oneOf": [
        _object({"thought": _STRING, "call": {"type": "string", "const": name}, "args": args})
        for name, args in branches.items()
    ]}


def react_calls(schema):
    return tuple(branch["properties"]["call"]["const"] for branch in schema.get("oneOf", ()))


def terse_schema(schema):
    """Constrain free-text reasoning fields so a retry cannot truncate again."""
    if not isinstance(schema, dict):
        return schema
    result = dict(schema)
    properties = schema.get("properties")
    if isinstance(properties, dict):
        rewritten = {}
        for key, value in properties.items():
            if key in {"analysis", "thought", "rationale"} and isinstance(value, dict) and value.get("type") == "string":
                rewritten[key] = {"type": "string", "const": ""}
            else:
                rewritten[key] = terse_schema(value)
        result["properties"] = rewritten
    for key in ("oneOf", "anyOf", "allOf"):
        if isinstance(result.get(key), list):
            result[key] = [terse_schema(item) for item in result[key]]
    if isinstance(result.get("items"), dict):
        result["items"] = terse_schema(result["items"])
    return result


class SchemaViolation(ValueError):
    """A parsed response does not satisfy the requested protocol."""


def validate(value, schema):
    """Validate the subset of JSON Schema used by the decision protocol locally."""
    if "oneOf" in schema:
        call = value.get("call") if isinstance(value, dict) else None
        if not isinstance(call, str) or call not in react_calls(schema):
            raise SchemaViolation("The call must be one of the requested operations")
        branch = next(branch for branch in schema["oneOf"] if branch["properties"]["call"]["const"] == call)
        validate(value, branch)
        return
    if "const" in schema and value != schema["const"]:
        raise SchemaViolation("Wrong call discriminator")
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            raise SchemaViolation("Expected a JSON object")
        props = schema.get("properties", {})
        if not set(schema.get("required", ())) <= value.keys():
            raise SchemaViolation("Missing required field")
        if schema.get("additionalProperties") is False and value.keys() - props.keys():
            raise SchemaViolation("Unexpected field")
        for key in value.keys() & props.keys():
            validate(value[key], props[key])
    elif expected == "array":
        if not isinstance(value, list) or not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise SchemaViolation("Invalid array size or type")
        for item in value:
            validate(item, schema["items"])
    elif expected == "integer":
        if type(value) is not int or not schema["minimum"] <= value <= schema["maximum"]:
            raise SchemaViolation("Invalid integer parameter")
    elif expected == "string":
        if not isinstance(value, str) or ("enum" in schema and value not in schema["enum"]):
            raise SchemaViolation("Invalid string or closed-vocabulary value")


def _clip(text, words=24):
    return " ".join(text.split()[:words])[:480]


class SafeDecisionParser:
    def parse(self, text, schema):
        value = strict_json(text)
        validate(value, schema)
        for key in ("analysis", "thought", "rationale", "query"):
            if key in value:
                value[key] = _clip(value[key])
            if key in value.get("args", {}):
                value["args"][key] = _clip(value["args"][key])
        if value.get("call") == "memory_search" and not value["args"]["query"]:
            raise SchemaViolation("The memory query must be nonempty")
        return value


@dataclass(frozen=True)
class OutputBudgetPolicy:
    enable_thinking: bool = False
    temperature: float = 0.2
    thinking_budget: int = 1024
    perception_tokens: int = 128
    auto_inject_decision_tokens: int = 192
    react_turn_tokens: int = 320
    thinking_answer_reserve: int = 256
    enforce_thinking_budget: bool = False

    def generation_kwargs(self, stage):
        answer = {"perception": self.perception_tokens, "auto": self.auto_inject_decision_tokens,
                  "react": self.react_turn_tokens}[stage]
        kwargs = dict(thinking=self.enable_thinking, temperature=self.temperature, max_tokens=answer)
        if self.enable_thinking:
            reasoning = 512 if stage == "perception" else self.thinking_budget
            if stage == "auto":
                answer = max(answer, self.thinking_answer_reserve)
            kwargs["max_tokens"] = reasoning + answer
            if self.enforce_thinking_budget:
                kwargs["thinking_token_budget"] = reasoning
        return kwargs


@dataclass
class StageMetrics:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    repairs: int = 0
    parse_failures: int = 0
    reasoning_only_truncations: int = 0
    output_truncations: int = 0
    invalid_json_replies: int = 0
    schema_invalid_replies: int = 0
    empty_final_replies: int = 0


@dataclass
class DecisionTrace:
    action_name: str
    rationale: str
    memory_tokens: int
    tool_turns: int
    attempted_tools: int
    evidence_returns: int
    metrics: StageMetrics
    evidence: list[str] = field(default_factory=list)
    recalled_memory_ids: tuple[str, ...] = ()


def _text(content):
    return {"role": "user", "content": content}


def perception_messages(obs):
    system = ("You are an autonomous survival agent in Crafter. Stay alive and unlock achievements. "
              f"Legal action names: {json.dumps(obs.legal_actions)}. "
              f"Use only these visual category names: {', '.join(VISUAL_VOCAB)}. "
              f"Directions: {', '.join(DIRECTIONS)}.")
    content = []
    for frame in obs.frames:
        if frame.action_taken:
            content.append({"type": "text", "text": f"Action: {frame.action_taken}. Result: {frame.action_outcome}"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{frame.image_b64}"}})
    visible = {"step": obs.step_id, "episode": obs.episode_id, "vitals": obs.stats,
               "inventory": obs.inventory, "unlocked": list(obs.achievements)}
    example = ('{"facing_dir":"east","facing_tile":"grass","adjacent":{"north":"tree",'
               '"south":"grass","east":"water","west":"stone"},"nearby_visible":["cow"],'
               '"analysis":"Drink is low."}')
    content.append({"type": "text", "text": f"Visible HUD and achievement events: {json.dumps(visible)}\n"
                    "Inspect the four images in chronological order and describe the current local view. "
                    f"Return JSON using this format, with your own observations: {example}"})
    return [{"role": "system", "content": system}, _text(content)]


class UnifiedCognitiveActor:
    def __init__(self, transport, memory, *, invocation_mode, budget_policy, count_tokens,
                 memory_budget=600, max_react_turns=3, max_retries_per_turn=1, enable_recall=True):
        self.transport = transport
        self.memory = memory
        self.mode = invocation_mode
        self.budget = budget_policy
        self.count_tokens = count_tokens
        self.memory_budget = memory_budget
        self.max_react_turns = max_react_turns
        self.max_retries = max_retries_per_turn
        self.enable_recall = enable_recall
        self.parser = SafeDecisionParser()

    async def _ask(self, messages, schema, stage, metrics):
        request = list(messages)
        extra_tokens = 0
        failure_reason = None
        use_terse = False
        for attempt in range(self.max_retries + 1):
            kwargs = self.budget.generation_kwargs(stage)
            if extra_tokens:
                kwargs["max_tokens"] += extra_tokens
            request_schema = terse_schema(schema) if use_terse else schema
            reply = await self.transport.generate(request, schema=request_schema, **kwargs)
            metrics.requests += 1
            metrics.prompt_tokens += reply.prompt_tokens
            metrics.completion_tokens += reply.completion_tokens
            failure_reason = None
            if not reply.final_text.strip():
                metrics.empty_final_replies += 1
                if self.budget.enable_thinking and reply.finish_reason == "length" and reply.reasoning_text:
                    metrics.reasoning_only_truncations += 1
                    failure_reason = "reasoning_only_truncation"
                elif reply.finish_reason == "length":
                    failure_reason = "empty_output_truncation"
                else:
                    failure_reason = "empty_final_reply"
            if reply.finish_reason == "length":
                metrics.output_truncations += 1
                if failure_reason != "reasoning_only_truncation":
                    failure_reason = failure_reason or "output_truncation"
            try:
                return self.parser.parse(reply.final_text, schema)
            except ValueError as error:
                schema_error = isinstance(error, SchemaViolation)
                if schema_error:
                    metrics.schema_invalid_replies += 1
                    failure_reason = f"schema_invalid: {error}"
                elif reply.final_text.strip():
                    metrics.invalid_json_replies += 1
                    failure_reason = f"invalid_json: {error}"
                if attempt < self.max_retries:
                    metrics.repairs += 1
                    if reply.finish_reason == "length" or not reply.final_text.strip():
                        extra_tokens += 256
                    if not schema_error or reply.finish_reason == "length" or not reply.final_text.strip():
                        use_terse = True
                    if not reply.final_text.strip():
                        instruction = "Return the final JSON object now."
                    elif schema_error:
                        instruction = str(error)
                    else:
                        instruction = "Return a single valid JSON object."
                    if use_terse:
                        instruction += " Keep analysis, thought and rationale empty."
                    request = [*request, _text(f"Format error. {instruction}")]
        metrics.parse_failures += 1
        print(f"ACTOR_PARSE_FAILURE stage={stage} reason={failure_reason} reason_fr={reply.finish_reason} "
              f"final_chars={len(reply.final_text)} reasoning_chars={len(reply.reasoning_text)} "
              f"final_sample={reply.final_text[-160:]!r}", flush=True)
        return None

    async def perceive(self, obs):
        messages = perception_messages(obs)
        metrics = StageMetrics()
        value = await self._ask(messages, PERCEPTION_SCHEMA, "perception", metrics)
        if value is None:
            value = dict(facing_dir="unknown", facing_tile="unknown", nearby_visible=[],
                         adjacent=dict.fromkeys(DIRECTIONS, "unknown"), analysis="")
        if not evidence_safe(value["analysis"]):
            value["analysis"] = ""
        value["nearby_visible"] = tuple(value["nearby_visible"])
        return PerceptionOutput(**value), messages, metrics

    def decision_messages(self, perception, prefix):
        return [*prefix, {"role": "assistant", "content": perception_json(perception)}]

    def memory_observation(self, obs):
        return obs

    async def step_decide(self, obs, perception, prefix):
        messages = self.decision_messages(perception, prefix)
        lookup = self.memory_observation(obs)
        metrics = StageMetrics()
        remaining = self.memory_budget
        used = turns = attempts = returns = 0
        seen = set()
        evidence = []
        recalled = []

        def add_evidence(rows):
            nonlocal remaining, used, returns
            block, tokens, items = evidence_block(rows, remaining, self.count_tokens)
            if block:
                messages.append(_text(block))
                evidence.append(block)
                recalled.extend(items)
                remaining -= tokens
                used += tokens
                returns += 1
            return bool(block)

        if self.mode == "auto_inject":
            if self.enable_recall:
                add_evidence(self.memory.build_local_evidence(lookup, perception))
            messages.append(_text("Decide your next action from the current view and any evidence. "
                                  "Return JSON with action_name first and a brief rationale (under 20 words)."))
            decision = await self._ask(messages, action_schema(obs.legal_actions), "auto", metrics)
        else:
            messages.append(_text("Return JSON with thought, call, and args. "
                                  "Use memory_search with query and optional top_k, memory_rollout "
                                  "with sequences and optional depth, or act with action_name first and brief rationale. "
                                  "Keep thought and rationale under 20 words. "
                                  "You may act immediately. Use tools only when they can inform the decision."))
            while True:
                force = not self.enable_recall or attempts >= self.max_react_turns or remaining <= 40
                if force:
                    messages.append(_text("Return an act call now."))
                envelope = await self._ask(messages, react_schema(obs.legal_actions, force), "react", metrics)
                if envelope is None or envelope["call"] == "act":
                    decision = envelope["args"] if envelope else None
                    break
                name, args = envelope["call"], envelope["args"]
                attempts += 1
                signature = json.dumps([name, args], sort_keys=True)
                # Charge duplicates as attempts, while retaining a separate successful-tool counter.
                messages.append({"role": "assistant", "content": json.dumps(envelope)})
                if signature in seen:
                    messages.append(_text("This query was already answered."))
                else:
                    seen.add(signature)
                    if name == "memory_search":
                        rows = self.memory.search(lookup, perception, args["query"], args.get("top_k", 4))
                    else:
                        rows = self.memory.rollout(lookup, perception, args["sequences"], args.get("depth", 2))
                    turns += 1
                    if not add_evidence(rows):
                        messages.append(_text("No memory evidence fits this query and budget."))

        fallback = "noop" if "noop" in obs.legal_actions else obs.legal_actions[0]
        return DecisionTrace(decision["action_name"] if decision else fallback,
                             decision["rationale"] if decision else "", used, turns, attempts,
                             returns, metrics, evidence, tuple(dict.fromkeys(recalled)))
