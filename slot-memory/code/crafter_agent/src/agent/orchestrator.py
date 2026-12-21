"""The observation → recall → act → verify → write loop for Crafter."""
import asyncio
import json
from pathlib import Path
from time import perf_counter

from langgraph_agent.artifacts import write_json

from ..core.verifier import GroundTruthVerifier
from ..env.crafter_wrapper import CrafterEnvWrapper
from ..eval.metrics import episode_metrics, summarize
from ..vlm.policy import decide


class AgentOrchestrator:
    def __init__(self, memory, mode, transport, *, output, max_steps=200, cross_episode=True,
                 recall=True, env=None, model_info=None):
        self.memory, self.mode, self.transport = memory, mode, transport
        self.output = Path(output)
        self.max_steps = max_steps
        self.cross_episode = cross_episode
        self.env = env or CrafterEnvWrapper(max_steps)
        self.verifier = GroundTruthVerifier()
        self.recall = recall
        self.model_info = model_info or {}

    async def run(self, seeds):
        seeds = list(seeds)
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output / "episodes").exists():
            raise FileExistsError("Use an empty output directory")
        episodes = []
        try:
            for episode, seed in enumerate(seeds):
                self.memory.reset(clear_semantic=not self.cross_episode or episode == 0)
                obs = self.env.reset(episode, seed)
                root = self.output / "episodes" / f"{episode:04d}"
                root.mkdir(parents=True)
                trajectory, decisions = [], []
                info = {}
                subgoal = ""
                started = perf_counter()
                with (root / "trajectory.jsonl").open("x") as trace:
                    for _ in range(self.max_steps):
                        result = await decide(self.mode, obs, self.memory, self.transport, subgoal,
                                              recall_enabled=self.recall)
                        decision = result.decision
                        nxt, reward, done, info = self.env.step(decision.action_id)
                        feedback = self.verifier.verify(obs, decision, nxt, reward, done)
                        maintenance = await asyncio.to_thread(self.memory.write_and_maintain, feedback)
                        trace.write(json.dumps(dict(
                            feedback=feedback.model_dump(mode="json", exclude={
                                "prev_obs": {"image_b64"}, "next_obs": {"image_b64"}}),
                            request_count=result.calls, memory_tokens=result.memory_tokens,
                            memory_latency_ms=result.memory_latency_ms, maintenance=maintenance,
                        ), ensure_ascii=False) + "\n")
                        trajectory.append(feedback)
                        decisions.append(result)
                        obs, subgoal = nxt, decision.current_subgoal
                        if done:
                            break
                reads = self.memory.telemetry() if hasattr(self.memory, "telemetry") else {}
                metrics = dict(seed=seed, episode_id=episode, **episode_metrics(trajectory, decisions, obs, info, reads))
                metrics["avg_step_wall_ms"] = (perf_counter() - started) * 1000 / max(len(trajectory), 1)
                await asyncio.to_thread(self.memory.on_episode_end, episode, trajectory, metrics)
                if hasattr(self.memory, "telemetry"):
                    metrics["episode_end_slot"] = self.memory.telemetry()
                write_json(root / "metrics.json", metrics)
                episodes.append(metrics)
        finally:
            self.env.close()
        result = summarize(episodes)
        write_json(self.output / "metrics.json", result)
        write_json(self.output / "run.json", {
            "seeds": list(seeds), "max_steps": self.max_steps, "invocation": self.mode.model_dump(mode="json"),
            "memory_backend": type(self.memory).__name__, "cross_episode_memory": self.cross_episode,
            "thinking_param_supported": self.transport.thinking_param_supported,
            **self.model_info,
        })
        return result
