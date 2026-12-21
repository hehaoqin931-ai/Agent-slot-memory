"""Causal Crafter streams with isolated memory and seed-paired metrics."""
import asyncio
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from ..core.perception_and_memory_api import StepTransitionFeedback
from ..env.unified_crafter import UnifiedCrafterEnv
from ..eval.metrics import crafter_score


def _dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


class WithinSeedContinualRunner:
    def __init__(self, env_factory, stack_factory, *, seed_workers, max_steps, output):
        self.env_factory, self.stack_factory = env_factory, stack_factory
        self.seed_workers, self.max_steps, self.output = seed_workers, max_steps, Path(output)

    def memory_feedback(self, feedback):
        return feedback

    def episode_diagnostics(self, trajectory, rows, terminal_metrics):
        return {}

    async def _episode(self, env, actor, memory, writer, seed, episode_id, stream_dir, *,
                       stream_seed, learn=True, phase="continual", episode_in_phase=None):
        started = perf_counter()
        if episode_in_phase is None:
            episode_in_phase = episode_id
        obs, audit = env.reset(episode_id, seed)
        trajectory = []
        rows = []
        audits = [asdict(audit)]
        perception, prefix, perception_metrics = await actor.perceive(obs)
        terminal_metrics = None
        while True:
            step_started = perf_counter()
            trace = await actor.step_decide(obs, perception, prefix)
            nxt, audit, reward, env_done, receipt = env.step(trace.action_name)
            done = env_done or nxt.step_id >= self.max_steps
            next_perception, next_prefix, next_metrics = await actor.perceive(nxt)
            feedback = StepTransitionFeedback(obs, perception, trace.action_name, nxt, next_perception,
                                              reward, done, **receipt,
                                              recalled_memory_ids=trace.recalled_memory_ids)
            memory_input = self.memory_feedback(feedback)
            if learn:
                if writer is None:
                    memory.write_and_maintain(memory_input)
                else:
                    await asyncio.to_thread(memory.write_and_maintain, memory_input)
            trajectory.append(memory_input)
            audits.append(asdict(audit))
            rows.append({**feedback.receipt(), "perception": asdict(perception),
                         "perception_metrics": asdict(perception_metrics), "decision": asdict(trace),
                         "reward": reward, "done": done, "wall_ms": (perf_counter() - step_started) * 1000,
                         "next_perception": asdict(next_perception) if done else None})
            if done:
                terminal_metrics = next_metrics
                break
            obs, perception, prefix, perception_metrics = nxt, next_perception, next_prefix, next_metrics
        stages = [stage for row in rows for stage in (row["perception_metrics"], row["decision"]["metrics"])]
        stages.append(asdict(terminal_metrics))
        counters = Counter()
        for stage in stages:
            counters.update(stage)
        steps = len(rows)
        rewards = [row["reward"] for row in rows]
        report = {
            "seed": seed, "stream_seed": stream_seed, "episode_id": episode_id,
            "phase": phase, "episode_in_phase": episode_in_phase, "memory_updated": learn,
            "survival_steps": steps,
            "total_reward": sum(rewards), "mean_reward": sum(rewards) / steps,
            "achievements": nxt.achievements, "unlocked_names": sorted(nxt.achievements),
            "unlocked_count": len(nxt.achievements), "health": nxt.stats["health"],
            "dead": nxt.stats["health"] <= 0, "invalid_actions": sum(not row["effective"] for row in rows),
            "parse_error_rate": mean(bool(row["perception_metrics"]["parse_failures"] or
                                         row["decision"]["metrics"]["parse_failures"]) for row in rows),
            "decision_parse_error_rate": mean(bool(row["decision"]["metrics"]["parse_failures"]) for row in rows),
            "perception_parse_error_rate": mean(bool(row["perception_metrics"]["parse_failures"]) for row in rows),
            "avg_memory_tokens": mean(row["decision"]["memory_tokens"] for row in rows),
            "tool_call_rate": mean(row["decision"]["attempted_tools"] > 0 for row in rows),
            "tool_attempts": sum(row["decision"]["attempted_tools"] for row in rows),
            "tool_calls": sum(row["decision"]["tool_turns"] for row in rows),
            "tool_evidence_returns": sum(row["decision"]["evidence_returns"] for row in rows)
            if actor.mode == "react" else 0,
            "actor": dict(counters),
        }
        report["invalid_action_rate"] = report["invalid_actions"] / steps
        report["crafter_score"] = crafter_score([report])
        if not learn:
            report["memory"] = {"frozen": True}
            if writer is not None:
                report["writer"] = writer.drain_metrics()
        elif writer is None:
            report["memory"] = memory.on_episode_end(episode_id, trajectory, report)
        else:
            report["memory"] = await asyncio.to_thread(memory.on_episode_end, episode_id, trajectory, report)
            report["writer"] = writer.drain_metrics()
        report.update(self.episode_diagnostics(trajectory, rows, terminal_metrics))
        report["wall_seconds"] = perf_counter() - started
        episode_dir = stream_dir / f"episode-{episode_id:02d}"
        episode_dir.mkdir()
        (episode_dir / "trajectory.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        _dump(episode_dir / "audit.json", audits)
        _dump(episode_dir / "metrics.json", report)
        return report

    async def _stream(self, anchor, seeds, continual, semaphore):
        async with semaphore:
            memory, actor, writer = self.stack_factory(anchor)
            env = self.env_factory(self.max_steps)
            stream_dir = self.output / f"seed-{anchor}"
            stream_dir.mkdir()
            try:
                results = []
                for episode_id, seed in enumerate(seeds):
                    memory.reset(clear_all=episode_id == 0 or not continual)
                    results.append(await self._episode(env, actor, memory, writer, seed, episode_id,
                                                       stream_dir, stream_seed=anchor))
                return results
            finally:
                env.close()

    async def run(self, streams, *, continual):
        self.output.mkdir(parents=True, exist_ok=False)
        semaphore = asyncio.Semaphore(self.seed_workers)
        tasks = {}
        async with asyncio.TaskGroup() as group:
            for anchor, sequence in streams.items():
                tasks[anchor] = group.create_task(self._stream(anchor, sequence, continual, semaphore))
        paired = {anchor: summarize_seed(task.result()) for anchor, task in tasks.items()}
        result = {"seeds": paired, "episodes": [row for task in tasks.values() for row in task.result()]}
        _dump(self.output / "summary.json", result)
        return result


def summarize_seed(rows):
    prefix = rows[:2]
    suffix = rows[-2:] if len(rows) >= 4 else []
    summary = {
        "prefix_unlocked_count": mean(row["unlocked_count"] for row in prefix),
        "prefix_crafter_score": crafter_score(prefix),
        "final_unlocked_count": rows[-1]["unlocked_count"],
        "final_crafter_score": rows[-1]["crafter_score"],
    }
    if suffix:
        summary.update(
            suffix_unlocked_count=mean(row["unlocked_count"] for row in suffix),
            suffix_crafter_score=crafter_score(suffix),
            suffix_any_death=any(row["dead"] for row in suffix),
            suffix_any_achievement=any(row["unlocked_count"] > 0 for row in suffix),
        )
        for metric in ("unlocked_count", "crafter_score"):
            summary[f"delta_learn_{metric}"] = summary[f"suffix_{metric}"] - summary[f"prefix_{metric}"]
    return summary
