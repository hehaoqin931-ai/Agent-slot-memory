"""Public-only evidence and deterministic stitching."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json

ACTIONS = ("FORWARD", "LEFT", "RIGHT")
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
TASK = ("You begin at the same position and facing direction as the start of the first "
        "demonstration. Reach the location marked target_beacon at the end of the second "
        "demonstration. The first demonstration ends at a different location.")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Observation:
    rgb: str
    structure: str
    action: str | None
    feedback: str | None
    beacon: bool = False


def move(pose, action, feedback):
    x, y, heading = pose
    if action in ("LEFT", "RIGHT"):
        heading = (heading + (1 if action == "RIGHT" else -1)) % 4
    if action == "FORWARD" and feedback == "moved":
        dx, dy = DIRECTIONS[heading]
        x, y = x + dx, y + dy
    return x, y, heading


def poses(trace):
    result = [(0, 0, 0)]
    for obs in trace[1:]:
        result.append(move(result[-1], obs.action, obs.feedback))
    return result


def transform(source, target):
    angle = (source[2] - target[2]) % 4
    x, y = target[:2]
    for _ in range(angle):
        x, y = -y, x
    return angle, source[0] - x, source[1] - y


def action_trace(trace):
    return tuple(obs.action for obs in trace[1:])


def route(demos, seam):
    i, j = seam
    return action_trace(demos[0])[:i] + action_trace(demos[1])[j:]


def candidate_pairs(demos, signature):
    return [(i, j) for i, a in enumerate(demos[0]) for j, b in enumerate(demos[1])
            if signature is None or getattr(a, signature) == getattr(b, signature)]


def groups(demos, pairs):
    a, b = map(poses, demos)
    result = defaultdict(lambda: defaultdict(list))
    for i, j in pairs:
        result[transform(a[i], b[j])][a[i][:2]].append((i, j))
    return result


def select_rule(demos, pairs, vote):
    if not pairs:
        return None
    support = {seam: len(cells) for cells in groups(demos, pairs).values()
               for seams in cells.values() for seam in seams} if vote else {}
    return min(pairs, key=lambda seam: (-support.get(seam, 0), len(route(demos, seam)), seam))
