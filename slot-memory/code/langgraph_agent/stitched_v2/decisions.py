"""P3 interventions, full-route cursor and final-request auditing."""
from dataclasses import dataclass
import json

from ..bindings import strict_object
from ..eval_diagnostics import _moves, _oracle_distances
from ..minigrid import floor_graph
from .public import ACTIONS, TASK, digest, move, poses
from .simulator import designated, observation, pose, rollout
from .public import route

SYSTEM_ADDITION = (
    "Use the current view, recent actions, and movement feedback to choose one action. "
    "The memory field may contain a route reconstructed from earlier demonstrations. A route is a "
    "proposal. When its next action is consistent with your current observations and recent feedback, "
    "use it to move toward the target. If a move was blocked, a turn differed from the route, or a "
    "visible landmark contradicts the route, reassess using the current view. If there is no route, "
    "choose an action using the available evidence. Never report a proposed action as already "
    "executed. Follow the original one-action output format."
)


@dataclass(frozen=True)
class Plan:
    actions: tuple
    feedback: tuple
    views: tuple

    @classmethod
    def stitched(cls, demos, seam):
        i, j = seam
        trace = demos[0][:i+1] + demos[1][j+1:]
        return cls(tuple(o.action for o in trace[1:]), tuple(o.feedback for o in trace[1:]),
                   tuple(o.structure for o in trace))


class Cursor:
    def __init__(self, plan):
        self.plan = plan
        self.index = 0
        self.valid = plan is not None
        self.started = False
        self.status = "freshly_planned" if self.valid else "abstain"

    def observe_start(self, initial):
        self.started = True
        self.local = (0, 0, 0)
        if self.plan and initial.structure != self.plan.views[0]:
            self.valid = False
            self.status = "abstain"

    def remaining(self):
        return self.plan.actions[self.index:] if self.valid else ()

    def advance(self, obs):
        if not self.started:
            raise RuntimeError("cursor needs an initial public observation")
        self.local = move(self.local, obs.action, obs.feedback)
        self.status = "abstain"
        if not self.plan:
            return
        if (self.remaining() and obs.action == self.remaining()[0]
                and obs.feedback != "blocked" and obs.feedback == self.plan.feedback[self.index]
                and obs.structure == self.plan.views[self.index+1]):
            self.index += 1
            self.status = "cursor_reused"
            return
        self.valid = False
        # Use only dead reckoning since the publicly associated start and
        # observed views along the proposed path. No forced forward progress.
        local = (0, 0, 0)
        matches = []
        for i, (action, feedback) in enumerate(zip(self.plan.actions, self.plan.feedback)):
            if local == self.local and self.plan.views[i] == obs.structure:
                matches.append(i)
            local = move(local, action, feedback)
        if len(matches) == 1 and obs.feedback != "blocked":
            self.index = matches[0]
            self.valid = True
            self.status = "relocalized"


def advice(actions, fixed):
    if not actions:
        return None
    result = {"next_action": actions[0],
              "expected_feedback": "check_movement" if actions[0] == "FORWARD" else "turned"}
    if not fixed:
        result["preview"] = list(actions[:3])
    return {"recommended_plan": result}


def text_memory(demos, budget, schemas=None):
    trace = []
    for i in range(max(map(len, demos))):
        for d, demo in enumerate(demos):
            if i >= len(demo):
                continue
            evidence = schemas[d][i] if schemas else None
            entry = {"demo": d+1, "step": i, "action": demo[i].action,
                     "feedback": demo[i].feedback, "target_beacon": demo[i].beacon,
                     "writer_evidence": evidence}
            if len(json.dumps({"demonstrations": [*trace, entry]}, ensure_ascii=False).encode()) > budget:
                return {"demonstrations": trace}
            trace.append(entry)
    return {"demonstrations": trace}


def parse_action(text):
    try:
        data = strict_object(text)
        if set(data) == {"action"} and data["action"] in ACTIONS:
            return data["action"]
    except (ValueError, TypeError):
        pass
    return None


def scripted_actor(request):
    memory = json.loads(request["sent_memory"])
    action = (memory or {}).get("recommended_plan", {}).get("next_action", "FORWARD")
    return {"text": json.dumps({"action": action}), "replica": "scripted"}


def request_actor(actor, prefix, frames, memory, *, budget=12288, evidence_prompt=True):
    serialized = json.dumps(memory, ensure_ascii=False, sort_keys=True)
    sent_memory = serialized if len(serialized.encode()) <= budget else "null"
    from vlm_miniworld_lora_ppo.nav_history import Frame, Window
    from vlm_miniworld_lora_ppo.nav_prompts import build_actor_messages
    start = max(0, len(prefix)-4)
    recent = prefix[start:]
    window = Window(start, tuple(Frame(start+i, frames[o.rgb], o.rgb) for i, o in enumerate(recent)),
                    tuple(o.action for o in recent[1:]), tuple({"result": o.feedback} for o in recent[1:]))
    messages, _ = build_actor_messages(
        window, json.loads(sent_memory), TASK, thinking=False, actor_mode="json_line",
        semantics="LEFT and RIGHT each turn 90 degrees in place. FORWARD advances one grid tile "
                  "when the tile ahead is open. It stays in place when blocked. Reach the green goal tile.")
    if evidence_prompt:
        messages[0] = {**messages[0], "content": messages[0]["content"] + "\n" + SYSTEM_ADDITION}
    proposed = (memory or {}).get("recommended_plan", {}).get("next_action")
    in_messages = any(
        f"memory = {sent_memory}" in item.get("text", "")
        for m in messages if isinstance(m["content"], list) for item in m["content"])
    sent = proposed if in_messages and sent_memory != "null" else None
    req = dict(messages=messages, frames=[frames[o.rgb] for o in recent], sent_memory=sent_memory)
    result = actor(req)
    action = parse_action(result["text"])
    return action, dict(result, sent_memory=sent_memory, sent_memory_bytes=len(sent_memory.encode()),
                        prompt_digest=digest(messages), prompt_messages=messages,
                        frame_refs=[o.rgb for o in recent],
                        context_digest=digest([(o.rgb,o.action,o.feedback) for o in recent]),
                        request_id=digest([messages, [o.rgb for o in recent]]),
                        next_action_sent=sent, advice_present=proposed is not None,
                        sent=sent is not None, adopted=sent is not None and action == sent,
                        parse_ok=action is not None, chosen_action=action, forced=False,
                        truncated_keys=list(memory or {}) if serialized != sent_memory else [])


def oracle_actions(graph, distances, pos):
    state = pos[:2], pos[2]
    moves = _moves(graph, "minigrid", state)
    optimum = tuple(a for a in ACTIONS if distances[moves[a]] == distances[state]-1)
    nonoptimal = tuple(a for a in ACTIONS if a not in optimum and moves[a] != state)
    return moves, optimum, nonoptimal


def prepare(trial, demos, truth, frames):
    adapter, _ = trial.reset("query")
    try:
        graph = floor_graph(adapter.env)
    finally:
        adapter.close()
    distances = _oracle_distances(graph, "minigrid", tuple(trial.trial["query"]["goal"]))
    actions = route(demos, designated(trial, demos, truth))
    trace, states, reason = rollout(trial, "query", actions, frames=frames)
    if reason != "success":
        raise ValueError("P3 source prefix route does not execute")
    turns = [i for i, action in enumerate(actions) if action != "FORWARD"]
    turn = next((i for i, state in enumerate(states[:-1])
                 if "FORWARD" not in oracle_actions(graph, distances, state)[1]), None)
    demo_a, demo_b = [tuple(o.action for o in d[1:]) for d in demos]
    divergence = next((i for i, (a,b) in enumerate(zip(demo_a, demo_b)) if a != b), None)
    prefixes = {i for i in (0, turn, divergence, turns[-1] if turns else None)
                if i is not None and i < len(actions)}
    return graph, distances, trace, states, sorted(prefixes)


def fixed_prefixes(trial, demos, truth, plans, frames, actor, schemas=None, *,
                   evidence_prompt=True):
    graph, distances, trace, states, prefixes = prepare(trial, demos, truth, frames)
    for step in prefixes:
        moves, optimal, wrong = oracle_actions(graph, distances, states[step])
        memory = {"W": None, "TXT": text_memory(demos, 12288, schemas), "O+": advice(optimal, True),
                  "O-": advice(wrong, True)}
        for arm, plan in plans.items():
            cursor = Cursor(plan)
            cursor.observe_start(trace[0])
            for obs in trace[1:step+1]:
                cursor.advance(obs)
            memory[arm] = advice(cursor.remaining(), True)
        for arm, context in memory.items():
            base = dict(arm=arm, step=step, prefix_id=digest([o.rgb for o in trace[:step+1]]),
                        optimal_set_size=len(optimal))
            if arm == "O-" and not wrong:
                yield dict(base, action_correct=None, reason="no_executable_nonoptimal_action")
                continue
            action, audit = request_actor(actor, trace[:step+1], frames, context,
                                          evidence_prompt=evidence_prompt)
            yield dict(base, **audit, plan_id=digest([base["prefix_id"], context]), correct=audit["next_action_sent"] in optimal if audit["sent"] else None,
                       action_correct=action in optimal,
                       distance_delta=distances[(states[step][:2], states[step][2])]
                                      - distances[moves[action]] if action else None)


def closed_loop(trial, demos, plans, frames, actor, schemas=None, *,
                evidence_prompt=True):
    adapter, _ = trial.reset("query")
    try:
        graph = floor_graph(adapter.env)
    finally:
        adapter.close()
    distances = _oracle_distances(graph, "minigrid", tuple(trial.trial["query"]["goal"]))
    for arm in ("W", "TXT", "O+", *plans):
        adapter, packet = trial.reset("query")
        trace = [observation(packet, frames=frames)]
        cursor = Cursor(plans.get(arm))
        cursor.observe_start(trace[0])
        reason, events = "budget", []
        optimum = trial.trial["query"]["optimal_action_steps"]
        try:
            for step in range(trial.trial["query"]["decision_limit"]):
                moves, optimal, _ = oracle_actions(graph, distances, pose(packet))
                state = pose(packet)
                if arm == "O+":
                    here, suffix = (state[:2], state[2]), []
                    while distances[here] and len(suffix) < 3:
                        a = next(a for a in ACTIONS if distances[_moves(graph, "minigrid", here)[a]]
                                 == distances[here]-1)
                        suffix.append(a)
                        here = _moves(graph, "minigrid", here)[a]
                    memory = advice(suffix, False)
                elif arm == "TXT":
                    memory = text_memory(demos, 12288, schemas)
                else:
                    memory = advice(cursor.remaining(), False)
                action, event = request_actor(actor, trace, frames, memory,
                                              evidence_prompt=evidence_prompt)
                event.update(step=step, cursor=cursor.index, status=cursor.status,
                             correct=event["next_action_sent"] in optimal if event["sent"] else None,
                             action_correct=action in optimal,
                             prefix_id=digest([o.rgb for o in trace]), plan_id=digest(memory))
                events.append(event)
                if action is None:
                    reason = "format_failure"
                    break
                packet = adapter.step(action)
                obs = observation(packet, action, frames=frames)
                trace.append(obs)
                event["feedback"] = obs.feedback
                cursor.advance(obs)
                if packet["terminated"] or packet["truncated"]:
                    reason = "success" if packet["audit"]["success"] else "environment_ended"
                    break
            for i, event in enumerate(events):
                if event["sent"] and event["chosen_action"] and not event["adopted"]:
                    follow = events[i+1:i+5]
                    event["recovered_within_4"] = any(
                        x["status"] in {"relocalized", "cursor_reused"} and x["adopted"]
                        and x["correct"] for x in follow) or (reason == "success" and len(events)-i-1 <= 4)
                    event["recovery_window_complete"] = len(follow) == 4
            used = len(trace)-1
            for event in events:
                errors = []
                if event["advice_present"] and not event["sent"]:
                    errors.append("advice_not_sent")
                if not event["parse_ok"]:
                    errors.append("format_failure")
                if event["correct"] and not event["adopted"]:
                    errors.append("rejected_correct_advice")
                if event["correct"] is False and event["adopted"]:
                    errors.append("adopted_nonoptimal_advice")
                if event.get("feedback") == "blocked":
                    errors.append("blocked")
                if event.get("recovered_within_4") is False:
                    errors.append("not_recovered")
                event["failure_events"] = errors
            first_error = next((e["failure_events"][0] for e in events if e["failure_events"]), None)
            yield dict(arm=arm, actor_success=reason == "success", steps=used, end_reason=reason,
                       first_error=first_error, infra_error=False,
                       SPL=optimum/max(used, optimum) if reason == "success" else 0, decisions=events)
        finally:
            adapter.close()
