from __future__ import annotations

from collections import deque
from copy import deepcopy
import hashlib
from typing import Any, Iterable

import gymnasium as gym
import numpy as np
from minigrid.core.constants import DIR_TO_VEC, OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import WorldObj
from minigrid.minigrid_env import MiniGridEnv

__all__ = [
    "make_env", "pixels", "snapshot", "restore", "map_hash", "visible_cells",
    "shortest_actions", "relative_direction", "local_map", "score_map",
]

_MISSION = "explore and return to the start"
_MAP_SIZE = 9
_MAP_SYMBOLS = frozenset("WFU")
Point = tuple[int, int]


def make_env(seed: int, env_id: str = "MiniGrid-FourRooms-v0") -> MiniGridEnv:
    """Use the factory for fresh episodes; raw reset regenerates native Goals."""
    env = gym.make(env_id, render_mode=None).unwrapped
    if not isinstance(env, MiniGridEnv):
        env.close()
        raise TypeError("env_id must identify a MiniGridEnv")
    # Set these on the base env: some variants hard-code constructor kwargs
    # such as see_through_walls=True and reject a duplicate keyword.
    env.max_steps = 10000
    env.see_through_walls = False
    env.agent_view_size = 7
    env.observation_space.spaces["image"] = gym.spaces.Box(
        low=0, high=255, shape=(7, 7, 3), dtype=np.uint8
    )
    env.reset(seed=seed)
    for x in range(env.width):
        for y in range(env.height):
            cell = env.grid.get(x, y)
            if cell is not None and cell.type == "goal":
                env.grid.set(x, y, None)
    env.mission = _MISSION
    env.observation_space.spaces["mission"] = MissionSpace(
        mission_func=lambda: _MISSION
    )
    env.action_space = gym.spaces.Discrete(3, seed=seed)
    return env


def pixels(env: MiniGridEnv) -> np.ndarray:
    """Return the opaque-wall POV from get_pov_render(32), uint8 RGB 224x224."""
    image = env.get_pov_render(32)
    if image.shape != (224, 224, 3) or image.dtype != np.uint8:
        raise ValueError("pilot pixels require a seven-cell MiniGrid POV")
    return image


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def snapshot(env: MiniGridEnv) -> dict[str, Any]:
    return _jsonable({
        "grid": env.grid.encode(),
        "agent_pos": env.agent_pos,
        "agent_dir": env.agent_dir,
        "step_count": env.step_count,
        "np_random_state": deepcopy(env.np_random.bit_generator.state),
        "seed": env.np_random_seed,
        "mission": env.mission,
        "max_steps": env.max_steps,
        "see_through_walls": env.see_through_walls,
        "agent_view_size": env.agent_view_size,
        "carrying": None if env.carrying is None else env.carrying.encode(),
    })


def restore(env: MiniGridEnv, state: dict[str, Any]) -> None:
    """Restore a trusted snapshot in place, without reset or random draws."""
    grid, _ = Grid.decode(np.asarray(state["grid"], dtype=np.uint8))
    rng_state = deepcopy(state["np_random_state"])
    bit_generator = getattr(np.random, rng_state["bit_generator"])(0)
    bit_generator.state = rng_state

    env.grid = grid
    env.width, env.height = grid.width, grid.height
    env.agent_pos = tuple(int(v) for v in state["agent_pos"])
    env.agent_dir = int(state["agent_dir"])
    env.step_count = int(state["step_count"])
    env.np_random = np.random.Generator(bit_generator)
    # Gymnasium's public RNG setter deliberately replaces the seed with -1.
    env._np_random_seed = int(state["seed"])
    env.mission = state["mission"]
    env.max_steps = int(state["max_steps"])
    env.see_through_walls = bool(state["see_through_walls"])
    env.agent_view_size = int(state["agent_view_size"])
    env.carrying = (
        None if state["carrying"] is None
        else WorldObj.decode(*state["carrying"])
    )


def map_hash(env: MiniGridEnv) -> str:
    """SHA256 of dimensions and x-major wall occupancy, never pose or color."""
    walls = (env.grid.encode()[:, :, 0] == OBJECT_TO_IDX["wall"]).astype(np.uint8)
    dimensions = f"{env.grid.width}x{env.grid.height}:".encode("ascii")
    return hashlib.sha256(dimensions + walls.tobytes(order="C")).hexdigest()


def visible_cells(env: MiniGridEnv) -> set[Point]:
    """Exclude synthetic out-of-map walls introduced by MiniGrid slicing."""
    _, mask = env.gen_obs_grid()
    size = env.agent_view_size
    origin = (
        np.asarray(env.agent_pos)
        + (size - 1) * env.dir_vec - (size // 2) * env.right_vec
    )
    cells = set()
    for view_x, view_y in np.argwhere(mask):
        x, y = origin + view_x * env.right_vec - view_y * env.dir_vec
        if 0 <= x < env.width and 0 <= y < env.height:
            cells.add((int(x), int(y)))
    return cells


def _passable(env: MiniGridEnv, x: int, y: int) -> bool:
    if not (0 <= x < env.width and 0 <= y < env.height):
        return False
    cell = env.grid.get(x, y)
    return cell is None or cell.can_overlap()


def shortest_actions(env: MiniGridEnv, target: Point) -> list[int] | None:
    """Orientation-aware BFS; turns cost one, final direction is unrestricted."""
    tx, ty = target
    start = (int(env.agent_pos[0]), int(env.agent_pos[1]), int(env.agent_dir))
    if start[:2] == (tx, ty):
        return []
    if not _passable(env, tx, ty):
        return None
    parents = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        x, y, direction = node
        if (x, y) == (tx, ty):
            actions = []
            while parents[node] is not None:
                node, action = parents[node]
                actions.append(action)
            return actions[::-1]
        transitions = [
            (0, (x, y, (direction - 1) % 4)),
            (1, (x, y, (direction + 1) % 4)),
        ]
        dx, dy = DIR_TO_VEC[direction]
        nx, ny = int(x + dx), int(y + dy)
        if _passable(env, nx, ny):
            transitions.append((2, (nx, ny, direction)))
        for action, successor in transitions:
            if successor not in parents:
                parents[successor] = (node, action)
                queue.append(successor)
    return None


def relative_direction(env: MiniGridEnv, target: Point) -> str:
    """Classify displacement by signs of forward/right projections (9 labels)."""
    delta = np.asarray(target) - np.asarray(env.agent_pos)
    forward = int(delta @ env.dir_vec)
    right = int(delta @ env.right_vec)
    vertical = "front" if forward > 0 else "back" if forward < 0 else ""
    horizontal = "right" if right > 0 else "left" if right < 0 else ""
    return "_".join(part for part in (vertical, horizontal) if part) or "here"


def local_map(
    env: MiniGridEnv, start: Point, start_dir: int, seen: Iterable[Point]
) -> list[str]:
    """Initial-facing coordinates; unseen and out-of-map cells stay unknown."""
    if start_dir not in range(4):
        raise ValueError("start_dir must be a MiniGrid direction in 0..3")
    forward = DIR_TO_VEC[start_dir]
    right = np.array((-forward[1], forward[0]))
    origin = np.asarray(start)
    seen = set(seen)
    rows = []
    for row in range(_MAP_SIZE):
        symbols = []
        for column in range(_MAP_SIZE):
            x, y = origin + (4 - row) * forward + (column - 4) * right
            if not (0 <= x < env.width and 0 <= y < env.height):
                symbols.append("U")
            elif (int(x), int(y)) not in seen:
                symbols.append("U")
            else:
                cell = env.grid.get(int(x), int(y))
                symbols.append("W" if cell is not None and cell.type == "wall" else "F")
        rows.append("".join(symbols))
    return rows


def _valid_map(value: Any) -> bool:
    return (
        type(value) is list and len(value) == _MAP_SIZE
        and all(
            type(row) is str and len(row) == _MAP_SIZE
            and set(row) <= _MAP_SYMBOLS
            for row in value
        )
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_map(prediction: Any, truth: list[str]) -> dict[str, bool | float | None]:
    """Unknown abstentions are incorrect on visible cells; never coerce output."""
    if not _valid_map(truth):
        raise ValueError("truth must be a list of nine nine-character W/F/U strings")
    result = {
        "format_valid": _valid_map(prediction),
        "visible_accuracy": None,
        "wall_accuracy": None,
        "free_accuracy": None,
        "answer_coverage": None,
        "unseen_assertion_rate": None,
    }
    if not result["format_valid"]:
        return result
    pairs = list(zip("".join(prediction), "".join(truth)))
    wall_count = sum(actual == "W" for _, actual in pairs)
    free_count = sum(actual == "F" for _, actual in pairs)
    visible_count = wall_count + free_count
    unseen_count = len(pairs) - visible_count
    wall_correct = sum(predicted == actual == "W" for predicted, actual in pairs)
    free_correct = sum(predicted == actual == "F" for predicted, actual in pairs)
    result.update(
        visible_accuracy=_ratio(wall_correct + free_correct, visible_count),
        wall_accuracy=_ratio(wall_correct, wall_count),
        free_accuracy=_ratio(free_correct, free_count),
        answer_coverage=_ratio(
            sum(predicted != "U" and actual != "U" for predicted, actual in pairs),
            visible_count,
        ),
        unseen_assertion_rate=_ratio(
            sum(predicted != "U" and actual == "U" for predicted, actual in pairs),
            unseen_count,
        ),
    )
    return result
