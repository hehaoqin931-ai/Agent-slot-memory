"""Causal shortest paths over observed actions and cross-episode state matches."""

from collections import defaultdict, deque

import torch
from torch.nn.functional import normalize

from .slot_binding import _is_blocked_feedback
from .stitched_navigation import BEACON


@torch.inference_mode()
def stitched_route(bank, episode, step, sources, *, read_phase, threshold=0.88, max_hops=48):
    audit = dict(stitched_pairs_count=0, planned_route_found=False,
                 planned_route_hops=None, cross_episode_stitch_used=False)
    if not bank.nodes or not sources:
        return None, audit
    keys, rows, phases, observations = bank.index()
    eligible = [key for key in keys if key[0] != episode or key[1] <= step]
    targets = {key for key in eligible if BEACON in bank.nodes[key].feedback.casefold()}
    if not targets:
        return None, audit
    allowed = set(eligible)
    edges = defaultdict(list)
    for edge in bank.outgoing.values():
        if (edge.source in allowed and edge.target in allowed
                and not _is_blocked_feedback(bank.nodes[edge.target].feedback)):
            edges[edge.source].append((edge.target, edge.action))
    anchors = [key for key in eligible if bank.nodes[key].is_anchor]
    if anchors:
        indices = [rows[key] for key in anchors]
        embeddings = normalize(observations[indices], dim=-1)
        scores = embeddings @ embeddings.T
        if read_phase and bank.optimizer_steps > 0:
            angles = phases[indices]
            unit = torch.cat((angles.cos(), angles.sin()), dim=-1)
            scores = 0.35 * scores + 0.65 * (unit @ unit.T / angles.shape[-1])
        for i, j in (scores >= threshold).triu(1).nonzero().tolist():
            a, b = anchors[i], anchors[j]
            if a[0] == b[0]:
                continue
            left, right = bank.nodes[a], bank.nodes[b]
            if not (left.observation.any() and right.observation.any()):
                continue
            if left.schema_slots is not None or right.schema_slots is not None:
                if (left.schema_slots is None or right.schema_slots is None or
                        not left.schema_slots.get('view_exits') or
                        not right.schema_slots.get('view_exits') or
                        not bank._compatible_schema(left.schema_slots, right)):
                    continue
            else:
                # Require the raw directional view to agree as well as phase.
                # Phase alone cannot authorize a zero-cost turn.
                if float(embeddings[i] @ embeddings[j]) < threshold:
                    continue
            edges[a].append((b, None))
            edges[b].append((a, None))
            audit['stitched_pairs_count'] += 1
    starts = list(dict.fromkeys(key for key in sources if key in allowed))
    parents = {key: None for key in starts}
    distance = dict.fromkeys(starts, 0)
    queue = deque((key, 0) for key in starts)
    while queue:
        here, cost = queue.popleft()
        if cost != distance[here]:
            continue
        if here in targets:
            actions, seams = [], []
            end = here
            while parents[here] is not None:
                previous, action = parents[here]
                if action is None:
                    seams.append({'from': list(previous), 'to': list(here)})
                else:
                    actions.append(action)
                here = previous
            if not actions:
                continue
            actions.reverse()
            audit.update(planned_route_found=True, planned_route_hops=cost,
                         cross_episode_stitch_used=any(s['from'][0] != episode and s['to'][0] != episode
                                                       for s in seams))
            return {'mode': 'goal_route', 'source': 'stitched_slot_graph', 'next_action': actions[0],
                    'actions': actions[:12], 'estimated_steps': cost, 'total_steps': cost,
                    'stitched_via': list(reversed(seams)), 'target_episode_id': end[0],
                    'landmarks_at_end': [BEACON]}, audit
        for target, action in edges[here]:
            candidate = cost + int(action is not None)
            if candidate > max_hops or candidate >= distance.get(target, max_hops + 1):
                continue
            parents[target] = here, action
            distance[target] = candidate
            (queue.appendleft if action is None else queue.append)((target, candidate))
    return None, audit
