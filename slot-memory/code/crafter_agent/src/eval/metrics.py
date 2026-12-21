from collections import Counter
from math import exp, log1p

from .stats import linear_slope


def crafter_score(episodes):
    if not episodes:
        return 0.0
    counts = Counter()
    for episode in episodes:
        counts.update(key for key, count in episode["achievements"].items() if count > 0)
    return exp(sum(log1p(100 * count / len(episodes)) for count in counts.values()) / 22) - 1


def episode_metrics(trajectory, decisions, obs, info, read_stats):
    steps = len(trajectory)
    denominator = max(steps, 1)
    traces = [item.decision.react_trace for item in decisions if item.decision.react_trace is not None]
    queries = [turn.tool_observation for trace in traces for turn in trace.turns if turn.tool_observation]
    valid = [query for query in queries if query.status == "ok"]
    hits = sum(bool(query.payload.get("matches") or query.payload.get("found") or
                    query.payload.get("rules") or any(item["evidence_type"] != "uncertain"
                    for item in query.payload.get("outcomes", []))) for query in valid)
    cited_hits = 0
    for result in decisions:
        action = result.decision
        if action.react_trace is None:
            continue
        for turn in action.react_trace.turns:
            query = turn.tool_observation
            if query is None or query.status != "ok":
                continue
            relevant = any(item["evidence_type"] != "uncertain" and item["action_name"] == action.action_name
                           for item in query.payload.get("outcomes", []))
            references = query.payload.get("rules", []) + query.payload.get("matches", [])
            citations = [item.get("memory_id") or item.get("node_id") for item in references]
            relevant |= any(citation and citation in action.memory_check for citation in citations)
            path = query.payload.get("path_steps", [])
            relevant |= bool(path and path[0]["action_name"] == action.action_name and
                             path[-1]["to_state"] in action.memory_check)
            cited_hits += int(relevant)
    metrics = {
        "survival_steps": steps, "achievements": obs.achievements,
        "achievements_unlocked": sum(value > 0 for value in obs.achievements.values()),
        "dead": info.get("discount") == 0,
        "invalid_action_rate": sum(not item.action_effective for item in trajectory) / denominator,
        "tool_call_rate": sum(trace.total_tool_calls > 0 for trace in traces) / denominator,
        "tool_argument_valid_rate": sum(query.status != "invalid_args" for query in queries) / max(len(queries), 1),
        "tool_evidence_return_rate": hits / max(len(valid), 1),
        "tool_hit_rate": cited_hits / max(len(queries), 1),
        "duplicate_call_rate": sum(trace.duplicate_calls_blocked for trace in traces) / max(len(queries), 1),
        "parse_error_rate": sum(item.decision.parse_error for item in decisions) / denominator,
        "reasoning_only_truncation": sum(item.decision.reasoning_only_truncation for item in decisions),
        "avg_memory_tokens": sum(item.memory_tokens for item in decisions) / denominator,
        "avg_total_tokens_per_step": sum(item.decision.prompt_tokens + item.decision.completion_tokens
                                         for item in decisions) / denominator,
        "avg_vlm_calls_per_step": sum(item.calls for item in decisions) / denominator,
        "avg_memory_latency_ms": sum(item.memory_latency_ms for item in decisions) / denominator,
        "inferred_gate_pass_rate": read_stats.get("inferred_gate_passes", 0) / max(
            read_stats.get("inferred_attempts", 0), 1),
        **read_stats,
    }
    metrics["crafter_score"] = crafter_score([metrics])
    return metrics


def summarize(episodes):
    return {
        "crafter_score": crafter_score(episodes),
        "episodes": episodes,
        "prefix": crafter_score(episodes[:3]),
        "suffix": crafter_score(episodes[7:10]) if len(episodes) >= 10 else None,
        "learning_slope_unlocked_per_episode": linear_slope([item["achievements_unlocked"] for item in episodes]),
        "transfer": "new_seed_same_task",
    }
