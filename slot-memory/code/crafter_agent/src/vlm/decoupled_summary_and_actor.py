"""Dedicated observation summaries and shared automatic/ReAct decision protocol."""
from collections import Counter, deque
import json
import re

from ..core.state_card_and_memory_api import MemoryObservation, UniversalStateCard, safe_card
from .client import Reply
from .policy import strict_json
from .unified_cognitive_loop import UnifiedCognitiveActor, SchemaViolation, StageMetrics, validate, _object

STR = {"type": "string"}
FACTS = {"type": "array", "items": STR, "minItems": 0, "maxItems": 24}
CARD_SCHEMA = _object(
    {"view_context": STR, "agent_state": FACTS, "world_facts": FACTS,
     "uncertainties": FACTS, "last_delta": STR}, optional=("uncertainties",),
)

_COUNTER_FACT_RE = re.compile(
    r"^(?:episode|ep|step|turn|frame)[\s_:\-]*\d+|(?:^|[\s,:])(?:episode|step)_\d+(?:$|[\s,])",
    re.IGNORECASE,
)
_ZERO_INVENTORY_RE = re.compile(
    r"^(?!health|food|drink|energy)([a-z][a-z0-9_]*)(?:_0|\s*:\s*0)$",
    re.IGNORECASE,
)


def _sanitize_facts(facts):
    return tuple(
        item for item in facts
        if not _COUNTER_FACT_RE.search(item) and not _ZERO_INVENTORY_RE.match(item)
    )


def _sanitize_view(text):
    return "local view" if _COUNTER_FACT_RE.search(text) else text


def _domain_summary_guidance(domain):
    if domain.strip().casefold() == "crafter":
        return (
            "Use canonical 'key: value' facts from the LATEST (4th) image and HUD. "
            "Always update spatial facts when the agent moves or turns: facing (north|south|east|west), "
            "front (<tile>), north/south/east/west (<tile>), nearby (<concise 2-3 word token like tree_northeast; no long prose>), "
            "vitals (health/food/drink/energy: <n>), and non-zero inventory (<item>: <n>). "
            "Never copy Previous State Card unchanged if the latest image differs. "
            "Never output episode/step counters, coordinates, or zero-count inventory items. "
            'Example: {"view_context":"grass clearing","agent_state":["facing: east","health: 9",'
            '"food: 9","drink: 9","energy: 9"],"world_facts":["front: tree","north: grass",'
            '"south: water","east: tree","west: grass"],"uncertainties":[],"last_delta":""}'
        )
    return (
        "Use canonical 'key: value' facts from the LATEST observation and HUD. "
        "Update state facts whenever objects, vitals, or local surroundings change instead of copying Previous State Card. "
        "Never output episode/step counters, coordinates, or zero-count inventory items."
    )


def _domain_actor_guidance(domain):
    if domain.strip().casefold() == "crafter":
        return (
            "Crafter action rules: move_* turns/moves one tile if unblocked; do interacts with the tile "
            "directly in front (chop tree, mine stone/coal/iron, drink water, attack mob, harvest plant); "
            "sleep restores energy; place_table needs 2 wood; make_wood_pickaxe/sword needs a nearby table and wood. "
            "Avoid repeating noop or ineffective craft actions."
        )
    return ""


def public_content(obs, *, include_counters=True, max_frames=None):
    frames = obs.frames[-max_frames:] if max_frames is not None and max_frames > 0 else obs.frames
    content = []
    for frame in frames:
        if frame.action_taken:
            content.append({"type": "text", "text": f"Action: {frame.action_taken}. Result: {frame.action_outcome}"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{frame.image_b64}"}})
    if include_counters:
        hud = {"episode": obs.episode_id, "step": obs.step_id, "vitals": obs.stats,
               "inventory": obs.inventory, "achievements": sorted(obs.achievements)}
    else:
        hud = {"vitals": obs.stats,
               "inventory": {key: value for key, value in obs.inventory.items() if value},
               "achievements": sorted(obs.achievements)}
    content.append({"type": "text", "text": "Visible HUD: " + json.dumps(hud)})
    return content


class SummaryVLM:
    def __init__(self, transport, *, domain, goal, recent_window, entity_cap, tokens, thinking=False,
                 enforce_thinking_budget=True, max_retries=1, fact_guidance=None):
        self.transport, self.domain, self.goal = transport, domain, goal
        self.recent = deque(maxlen=recent_window)
        self.entities = Counter()
        self.entity_cap, self.tokens, self.thinking = entity_cap, tokens, thinking
        self.enforce_thinking_budget = enforce_thinking_budget
        self.max_retries = max(0, int(max_retries))
        self.fact_guidance = _domain_summary_guidance(domain) if fact_guidance is None else fact_guidance
        self.previous = None

    def messages(self, obs):
        header = (f"1. Domain & Goal: {self.domain} | {self.goal} | legal actions {list(obs.legal_actions)}\n"
                  f"2. Previous State Card: {json.dumps(self.previous.snapshot()) if self.previous else 'episode start'}\n"
                  f"3. Known Entities: {json.dumps([name for name, _ in self.entities.most_common(self.entity_cap)])}\n"
                  f"4. Recent Trajectory: {json.dumps(list(self.recent))}\n"
                  "5. Current Observation: four chronological images and visible HUD.")
        system = ("Summarize the CURRENT state using short atomic entity, attribute or relation facts. "
                  "Use prior context to resolve names. Keep older events out of the state snapshot. "
                  "Use last_delta only for changes due to the most recent action, or an empty string at reset. "
                  "Put unobserved details in uncertainties. Omit global coordinates. "
                  + self.fact_guidance + " Return one JSON object.")
        return [{"role": "system", "content": system},
                {"role": "user", "content": [{"type": "text", "text": header}, *public_content(obs, include_counters=False)]}]

    async def summarize(self, obs):
        if obs.step_id == 0:
            self.recent.clear()
            self.entities.clear()
            self.previous = None
        else:
            frame = obs.frames[-1]
            self.recent.append((obs.step_id - 1, frame.action_taken, frame.action_outcome))
        request = self.messages(obs)
        metrics = StageMetrics()
        extra_tokens = 0
        card = None
        for attempt in range(self.max_retries + 1):
            options = {"thinking": self.thinking, "temperature": 0.0,
                       "max_tokens": self.tokens + extra_tokens + (512 if self.thinking else 0)}
            if self.thinking and self.enforce_thinking_budget:
                options["thinking_token_budget"] = 512
            reply = await self.transport.generate(request, schema=CARD_SCHEMA, **options)
            empty = not reply.final_text.strip()
            capped = reply.finish_reason == "length"
            empty_reasoning = self.thinking and capped and empty and bool(reply.reasoning_text)
            metrics.requests += 1
            metrics.prompt_tokens += reply.prompt_tokens
            metrics.completion_tokens += reply.completion_tokens
            metrics.reasoning_only_truncations += int(empty_reasoning)
            metrics.output_truncations += int(capped and not empty_reasoning)
            metrics.empty_final_replies += int(empty)
            try:
                payload = strict_json(reply.final_text)
                validate(payload, CARD_SCHEMA)
                parsed = safe_card(payload)
                cleaned_view = _sanitize_view(parsed.view_context)
                cleaned_agent = _sanitize_facts(parsed.agent_state)
                cleaned_world = _sanitize_facts(parsed.world_facts)
                if not cleaned_view and not (cleaned_agent or cleaned_world):
                    raise ValueError("Empty state card")
                card = UniversalStateCard(
                    cleaned_view, cleaned_agent, cleaned_world,
                    parsed.uncertainties, parsed.last_delta,
                    parsed.visual_anchor, valid=True,
                )
                break
            except ValueError as error:
                schema_error = isinstance(error, SchemaViolation)
                if schema_error:
                    metrics.schema_invalid_replies += 1
                elif not empty:
                    metrics.invalid_json_replies += 1
                if attempt < self.max_retries:
                    metrics.repairs += 1
                    extra_tokens += 128
                    request = [*request, {"role": "user", "content": "Format error. Return one concise valid JSON state card now."}]
        if card is None:
            metrics.parse_failures = 1
            facts = tuple(f"{key}: {value}" for key, value in (obs.stats | obs.inventory).items() if value)
            card = UniversalStateCard("Visible HUD only", facts, (), valid=False)
        if card.valid:
            self.previous = card
            counts = Counter()
            for fact in card.normalized_facts():
                key, _, value = fact.partition(": ")
                counts[key] += 1
                if value and value[0].isalpha() and len(value.split()) <= 3:
                    counts[value] += 1
            self.entities = Counter(dict((self.entities + counts).most_common(self.entity_cap)))
        return card, metrics


class DecoupledActor(UnifiedCognitiveActor):
    def __init__(self, transport, memory, *, summary, actor_image_frames=4, task_guidance=None, **kwargs):
        super().__init__(transport, memory, **kwargs)
        self.summary = summary
        self.actor_image_frames = actor_image_frames
        self.task_guidance = _domain_actor_guidance(summary.domain) if task_guidance is None else task_guidance

    async def perceive(self, obs):
        card, metrics = await self.summary.summarize(obs)
        prompt = ("Choose one legal action for the task. Use current observations and historical evidence "
                  "when available. Some aspects may be unknown. ")
        if self.task_guidance:
            prompt += self.task_guidance + " "
        prompt += "Legal actions: " + json.dumps(obs.legal_actions)
        context = {"domain": self.summary.domain, "goal": self.summary.goal,
                   "state_card": card.snapshot(), "last_delta": card.last_delta}
        prefix = [{"role": "system", "content": prompt},
                  {"role": "user", "content": [*public_content(obs, include_counters=True, max_frames=self.actor_image_frames),
                   {"type": "text", "text": "Current state card: " + json.dumps(context)}]}]
        return card, prefix, metrics

    def memory_observation(self, obs):
        return MemoryObservation.from_actor(obs)

    def decision_messages(self, perception, prefix):
        # The independent summary is already in the actor's user message.
        return list(prefix)


class MockSummaryTransport:
    thinking_param_supported = True

    async def generate(self, messages, **kwargs):
        hud = messages[1]["content"][-1]["text"].removeprefix("Visible HUD: ")
        step = json.loads(hud)
        card = {"view_context": "Scripted local observation",
                "agent_state": [f"{name}: {value}" for name, value in
                                (step["vitals"] | step["inventory"]).items() if value],
                "world_facts": [], "last_delta": ""}
        return Reply(final_text=json.dumps(card))

    async def close(self):
        pass
