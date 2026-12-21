"""Bridge public LangGraph observations and receipts into the shared Slot kernel."""
from dataclasses import replace
import json
from types import SimpleNamespace

from PIL import Image

from crafter_agent.src.core.schemas import ActionDecision, CRAFTER_ACTIONS
from crafter_agent.src.core.verifier import GroundTruthVerifier
from crafter_agent.src.env.crafter_wrapper import image_b64, VITALS
from crafter_agent.src.memory.embedder import build_embedder
from crafter_agent.src.memory.slot_memory_backend import SlotMemoryBackend, SlotMemoryConfig
from crafter_agent.src.vlm.policy import DecisionSession, ModeConfig


class FrameworkRuntime:
    def __init__(self, runtime):
        self.runtime = runtime
        self.cfg = runtime.cfg
        self.banks, self.episodes = {}, {}
        self.embed = build_embedder(self.cfg.slot_framework_embedding)
        self.verifier = GroundTruthVerifier()
        self.mode = ModeConfig(
            mode=self.cfg.slot_invocation_mode, nonthinking_output_style=self.cfg.slot_nonthinking_style,
            react_protocol=self.cfg.slot_react_protocol, max_react_turns=self.cfg.slot_react_max_turns,
            token_budget_mode=self.cfg.slot_react_budget_mode, enable_thinking=self.cfg.actor.thinking,
            max_retries=min(self.cfg.recovery_retries, 2),
        )

    def same_seed_crafter(self, spec):
        return (spec["environment"] == "crafter"
                and self.cfg.slot_framework_options.get("continual_mode") == "within_seed_continual")

    def stream_key(self, spec):
        key = (spec["environment"], spec.get("memory_stream", ""))
        return (*key, spec["seed"]) if self.same_seed_crafter(spec) else key

    def reset(self, state):
        domain = state["spec"]["environment"]
        stream = self.stream_key(state["spec"])
        same_seed = self.same_seed_crafter(state["spec"])
        continuing = self.cfg.slot_scope == "continual"
        sequence, bank = self.banks.get(stream, (-1, None)) if continuing else (-1, None)
        if bank is None:
            config = dict(
                transition_model=self.cfg.slot_transition_model, readout_mode=self.cfg.slot_readout_mode,
                max_inferred_distance=self.cfg.slot_max_inferred_distance, margin_ratio=self.cfg.slot_margin_ratio,
                layout_persistent=same_seed or (self.cfg.slot_layout_persistent and domain != "crafter"),
                use_coordinates=not same_seed,
                enable_phase=self.cfg.slot_read_phase, merge_threshold=getattr(self.cfg, "slot_merge_threshold", 0.985),
                memory_batch=self.cfg.memory_batch, replay_capacity=self.cfg.slot_replay_capacity,
            )
            overrides = dict(self.cfg.slot_framework_options)
            overrides.pop("continual_mode", None)
            config.update(overrides)
            if same_seed:
                if not continuing:
                    raise ValueError("Within-seed Crafter memory requires slot_scope=continual")
                config.update(layout_persistent=True, use_coordinates=False)
            elif domain == "crafter" and config["layout_persistent"]:
                raise ValueError("Crafter graph reuse requires explicit within_seed_continual mode")
            bank = SlotMemoryBackend(SlotMemoryConfig.model_validate(config), self.embed,
                token_budget=self.mode.budget())
        sequence += 1
        bank.reset()
        if continuing:
            self.banks[stream] = sequence, bank
        self.episodes[state["episode_id"]] = SimpleNamespace(
            sequence=sequence, bank=bank, decision=None, feedback=[], subgoal="",
        )

    def _observation(self, state, idx):
        from crafter_agent.src.core.schemas import StepObservation

        episode = self.episodes[state["episode_id"]]
        archive = self.runtime.archives[state["episode_id"]]
        packet = archive.read_observation(idx)
        public, audit = packet["public"], packet["audit"]
        binding = self.runtime._binding(state)
        text = public.get("text") or ""
        actions = None
        if binding.mini:
            actions = ["LEFT", "RIGHT", "FORWARD"]
        elif self.cfg.action_mode == "admissible_exact":
            actions = public.get("admissible") or []
        crafter = state["spec"]["environment"] == "crafter"
        stats, inv, achievements = {}, {}, {}
        pos, facing = (0, 0), (0, 0)
        if crafter:
            actions = CRAFTER_ACTIONS
            inv = {key: val for key, val in audit["inventory"].items() if key not in VITALS}
            stats = {key: audit["inventory"][key] for key in VITALS}
            achievements = audit["achievements"]
            if not self.same_seed_crafter(state["spec"]):
                pos = tuple(audit["player_pos"])
            facing = tuple(audit.get("facing", (0, 0)))
        image = ""
        if public.get("frame_path"):
            frame = Image.fromarray(archive.frame(idx))
            if crafter:
                frame = frame.resize((256, 256), Image.Resampling.NEAREST)
            image = image_b64(frame)
        phase = public.get("navigation_phase")
        hud = f"Step={idx}" + (" | Return to the demonstration start." if phase == "return" else "")
        return StepObservation(episode_id=episode.sequence, step_id=idx, image_b64=image,
            player_pos=pos, facing=facing, stats=stats, inventory=inv, achievements=achievements,
            hud_summary=hud, public_text=text, legal_actions=actions, sleeping=bool(audit.get("sleeping", False)))

    async def actor(self, state):
        episode = self.episodes[state["episode_id"]]
        idx = state["step"]
        if episode.decision is None:
            forced = state["observation"].get("forced_action")
            if forced:
                return {"framework_route": "execute", "decision": {"action": forced, "payload": {"forced": True}},
                        "generation": {"final_text": json.dumps({"action": forced}), "finish_reason": "environment_action"}}
            obs = self._observation(state, idx)
            episode.decision = DecisionSession(self.mode, obs, episode.bank, episode.subgoal,
                task=state["task_text"], crafter=state["spec"]["environment"] == "crafter")
        session = episode.decision
        previous = session.calls

        async def generate(messages, *, thinking, temperature, max_tokens, schema, tools, tool_choice):
            audit = [{**message, "content": [part for part in message["content"] if part["type"] != "image_url"]}
                     if isinstance(message["content"], list) else message for message in messages]
            endpoint = self.runtime.registry.endpoints[state["lease"]["endpoint_name"]]
            extra = dict(self.cfg.actor.extra_body)
            if tools:
                extra.update(tools=tools, tool_choice=tool_choice)
            elif schema:
                if endpoint.backend == "vllm":
                    extra["structured_outputs"] = {"json": schema}
                else:
                    extra["response_format"] = {"type": "json_schema", "json_schema":
                        {"name": "agent_decision", "schema": schema, "strict": endpoint.backend == "openai" and "decision_type" not in schema.get("properties", {})}}
            return await self.runtime._generate(state, "actor" if previous == 0 else "slot_actor_followup",
                messages, audit, replace(self.cfg.actor, thinking=thinking, temperature=temperature,
                                         max_tokens=max_tokens, extra_body=extra))

        route = await session.actor(SimpleNamespace(generate=generate))
        if route != "done":
            return {"framework_route": route}
        result = session.result
        action = result.decision
        archive = self.runtime.archives[state["episode_id"]]
        archive.event("slot_decision", {"step": idx, "memory_tokens": result.memory_tokens,
            "calls": result.calls, "decision": action.model_dump(mode="json")})
        if action.reasoning_only_truncation:
            archive.event("reasoning_only_truncation", {"step": idx, "count": action.reasoning_only_truncation})
        errors = dict(state["parse_errors"])
        if session.errors:
            errors["slot_decision"] = errors.get("slot_decision", 0) + session.errors
        legal = session.legal
        name = action.action_name
        if action.parse_error and self.cfg.fallback_action and (legal is None or self.cfg.fallback_action in legal):
            name = self.cfg.fallback_action
        return {
            "framework_route": "execute" if name else "finish",
            "generation": {"final_text": action.raw_response, "finish_reason": "stop"},
            "decision": {"action": name, "payload": action.model_dump(mode="json")} if name else None,
            "end_reason": None if name else "format_failure",
            "requests": state["requests"] + result.calls, "prompt_tokens": state["prompt_tokens"] + action.prompt_tokens,
            "completion_tokens": state["completion_tokens"] + action.completion_tokens,
            "reasoning_only_truncation": state["reasoning_only_truncation"] + action.reasoning_only_truncation,
            "parse_errors": errors, "fallback_used": state["fallback_used"] or (action.parse_error and bool(name)),
            "recovered": state["recovered"] or (bool(session.errors) and not action.parse_error),
        }

    async def tool(self, state):
        self.episodes[state["episode_id"]].decision.tool()
        return {}

    def write(self, state, action, reward, done):
        idx = state["step"]
        episode = self.episodes[state["episode_id"]]
        session = episode.decision
        prev, nxt = self._observation(state, idx), self._observation(state, idx + 1)
        if session is None:
            decision = ActionDecision(action_name=action, action_id=-1, memory_check="",
                precondition_check="", current_subgoal="", reasoning="", raw_response="")
        else:
            decision = session.result.decision.model_copy(update={"action_name": action})
        effect = None
        if self.same_seed_crafter(state["spec"]):
            archive = self.runtime.archives[state["episode_id"]]
            audits = [archive.read_observation(step)["audit"] for step in (idx, idx + 1)]
            before, after = [obs.model_copy(update={"player_pos": tuple(audit["player_pos"])})
                             for obs, audit in zip((prev, nxt), audits)]
            effect = self.verifier.verify(before, decision, after, reward, done).action_effective
        elif state["spec"]["environment"] != "crafter":
            packet = self.runtime.archives[state["episode_id"]].read_observation(idx + 1)
            receipt = packet["public"].get("feedback")
            if isinstance(receipt, str) and receipt.startswith("{"):
                try:
                    receipt = json.loads(receipt)
                except ValueError:
                    receipt = {}
            status = str(receipt.get("result", "") if isinstance(receipt, dict) else "").casefold()
            if status in {"moved", "turned", "effect", "success"}:
                effect = True
            elif status in {"blocked", "failed", "invalid", "no_effect"}:
                effect = False
            else:
                # Public interaction text is evidence of the reply, not proof of task success.
                effect = reward > 0 or (prev.public_text != nxt.public_text and bool(nxt.public_text)
                    and not any(word in nxt.public_text.casefold() for word in ("invalid action", "unknown command",
                                                                               "you can't", "nothing happens")))
        feedback = self.verifier.verify(prev, decision, nxt, reward, done, public_effect=effect)
        stats = episode.bank.write_and_maintain(feedback)
        episode.feedback.append(feedback)
        episode.subgoal = decision.current_subgoal
        episode.decision = None
        return stats

    def finish(self, state):
        episode = self.episodes[state["episode_id"]]
        episode.bank.on_episode_end(episode.sequence, episode.feedback, {})
        return {"scope": self.cfg.slot_scope, **episode.bank.telemetry()}
