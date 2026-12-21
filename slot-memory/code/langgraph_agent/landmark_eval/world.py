"""Private world generation and labels. Never pass a World or a cell to a predictor."""
from collections import Counter, deque
from dataclasses import dataclass
import random

from vlm_miniworld_lora_ppo.junction_env import PALETTE, SHAPES, junction_config
from vlm_miniworld_lora_ppo.maze import MazeGeometry
from .public import View, DIRS, MOVES


def heading(a, b):
    return DIRS.index((b[0]-a[0], b[1]-a[1]))


def advance(cell, h):
    dx, dy = DIRS[h]
    return cell[0]+dx, cell[1]+dy


def exits(g, cell, h):
    return ''.join('1' if advance(cell, (h+i)%4) in g.adjacency[cell] else '0'
                   for i in range(4))


def layout(seed):
    base = MazeGeometry(junction_config(layout_seed=seed))
    rng = random.Random(seed)
    options = [(a, advance(a, h)) for a in base.cells for h in (0, 1)
               if advance(a, h) in base.cells and advance(a, h) not in base.adjacency[a]]
    for _ in range(500):
        edges = sorted(list(base.edges) + rng.sample(options, 8))
        g = MazeGeometry(base.cfg, edges=edges)
        hist = Counter(map(len, g.adjacency.values()))
        if hist[3] >= 12 and hist[3]+hist[4] <= 20:
            return g
    raise ValueError(f"no eligible layout at seed {seed}")


def marks(g, level):
    if level == 'L0':
        return {}
    rng = random.Random(100000+g.cfg.layout_seed)
    palette = [(c, rgb, s) for c, rgb in PALETTE for s in SHAPES]
    rng.shuffle(palette)
    if level == 'L2':
        codes = dict(zip(g.cells, palette))
    elif level == 'L1':
        # Force actual T junction aliases, irrespective of the seed.
        hubs = [a for a in g.cells if len(g.adjacency[a]) == 3]
        others = [a for a in g.cells if a not in hubs]
        rng.shuffle(hubs)
        rng.shuffle(others)
        codes = {a: palette[i%5] for i, a in enumerate(hubs)}
        codes.update({a: palette[i%10] for i, a in enumerate(others)})
    else:
        raise ValueError(level)
    return {a: dict(id=c+'_'+s, color=c, rgb=rgb, shape=s)
            for a, (c, rgb, s) in codes.items()}


def pose_path(path):
    return [(a, heading(path[max(0, i-1)], path[max(i, 1)])) for i, a in enumerate(path)]


def observe(g, markers, path, writer=None):
    trace = []
    for i, (cell, h) in enumerate(pose_path(path)):
        code = markers.get(cell, {}).get('id', 'none')
        if writer is not None and not hasattr(writer, 'audit'):
            code = writer(cell, h, code)  # Legacy single-frame callback.
        elif writer is not None:
            # Only the text arm receives a verbalization of the local visible attributes.
            from .recognition import caption
            text = caption(code) if writer.writer == 'text' else None
            prediction = writer.write(cell, h, description=text)
            writer.audit(cell, h, code)
            code = prediction
        move = MOVES[(h-prev)%4] if i else ''
        trace.append(View(code, exits(g, cell, h), move))
        prev = h
    return tuple(trace)


def support(g):
    """Greedy coverage, with random tie breaking. No queries in collection."""
    rng = random.Random(200000+g.cfg.layout_seed)
    visits, counts = Counter(), Counter()
    demos = []
    for _ in range(16):
        path = [min(g.cells, key=lambda a: (visits[a], rng.random()))]
        visits[path[0]] += 1
        for _ in range(14):
            a = path[-1]
            def cost(b):
                return (b in path[-2:], counts[tuple(sorted((a, b)))],
                        counts[a, b, 'directed'], rng.random())
            b = min(g.adjacency[a], key=cost)
            counts[tuple(sorted((a, b)))] += 1
            counts[a, b, 'directed'] += 1
            visits[b] += 1
            path.append(b)
        demos.append(tuple(path))
    return tuple(demos)


def routes(g, start):
    """Shortest paths and the set of possible optimal first exits."""
    paths = {start: (start,)}
    first = {start: set()}
    queue = deque([start])
    while queue:
        a = queue.popleft()
        for b in g.adjacency[a]:
            if b not in paths:
                paths[b] = paths[a]+(b,)
                first[b] = set()
                queue.append(b)
            if len(paths[b]) == len(paths[a])+1:
                first[b].update(first[a] if a != start else {b})
    return paths, first


def min_demos(demos, path):
    owners = [{i for i, demo in enumerate(demos)
               if (a, b) in zip(demo, demo[1:]) or (b, a) in zip(demo, demo[1:])}
              for a, b in zip(path, path[1:])]
    # Minimum number of contiguous fragments, allowing reversible edges.
    cost = {}
    for j, ids in enumerate(owners):
        cost = {i: min(cost.get(i, 999), min(cost.values(), default=0)+1)
                for i in ids} if j == 0 or cost else {}
    return min(cost.values(), default=0)


@dataclass(frozen=True)
class Pair:
    prefix: tuple
    left: tuple
    right: tuple
    label_order: int


def queries(g, demos, n):
    rng = random.Random(300000+g.cfg.layout_seed)
    markers = marks(g, 'L1')
    pool = []
    for j in g.cells:
        if len(g.adjacency[j]) != 3:
            continue
        h = next(h for h in range(4) if advance(j, h) not in g.adjacency[j])
        p = advance(j, (h+2)%4)
        if not any(x != j and len(g.adjacency[x]) == 3 and markers[x] == markers[j]
                   for x in g.cells):
            continue
        prefixes = [(a, p, j) for a in g.adjacency[p] if a != j]
        if not prefixes:
            continue
        # Identical T and marker, disambiguated by the previous two public observations.
        def contexts(c):
            f = next(i for i in range(4) if advance(c, i) not in g.adjacency[c])
            b = advance(c, (f+2)%4)
            return [observe(g, markers, (a, b, c)) for a in g.adjacency[b] if a != c]
        rivals = [t for c in g.cells if c != j and len(g.adjacency[c]) == 3
                  and markers[c] == markers[j] for t in contexts(c)]
        prefixes = [q for q in prefixes if observe(g, markers, q) not in rivals]
        if not prefixes:
            continue
        paths, first = routes(g, j)
        arms = [[], []]
        for goal, path in paths.items():
            if len(first[goal]) != 1 or not 3 <= len(path)-1 <= 8 or p in path:
                continue
            if min_demos(demos, path) < 2 or any(j in d and goal in d for d in demos):
                continue
            for k, turn in enumerate((-1, 1)):
                if path[1] == advance(j, (h+turn)%4):
                    arms[k].append(path)
        choices = [(q, l, r) for l in arms[0] for r in arms[1] for q in prefixes
                   if not set(q[:-1]).intersection(l+r) and abs(len(l)-len(r)) <= 2]
        rng.shuffle(choices)
        choices.sort(key=lambda t: abs(len(t[1])-len(t[2])))
        if choices:
            pool.append(choices)
    rng.shuffle(pool)
    # Select different goals before taking more prefixes of a given pair.
    selected, seen = [], set()
    for rows in zip_longest_rows(pool):
        for q, l, r in rows:
            if (q[-1], l[-1], r[-1]) in seen:
                continue
            selected.append(Pair(q, l, r, rng.randrange(2)))
            seen.add((q[-1], l[-1], r[-1]))
            if len(selected) == n:
                return selected
    raise ValueError(f"seed {g.cfg.layout_seed}: only {len(selected)} pairs, requested {n}")


def zip_longest_rows(pool):
    for i in range(max(map(len, pool), default=0)):
        yield [p[i] for p in pool if i < len(p)]


def renderer(g, markers):
    """Instantiate the real JunctionMazeEnv, with an inert off-map goal."""
    import sys
    if sys.platform == "linux":
        import pyglet
        pyglet.options["headless"] = True
    from vlm_miniworld_lora_ppo.junction_env import junction_env_class
    from vlm_miniworld_lora_ppo.rewards import AreaGrid

    class ProbeEnv(junction_env_class(g.cfg)):
        def _gen_world(self):
            super()._gen_world()
            self.landmarks = markers
            self.entities.remove(self.box)
            self.box.pos[:] = 1e6
            self._placement["goal"] = (-1, -1)

        def is_target_visible(self):
            return False

    ProbeEnv.geometry = g
    ProbeEnv.area_grid = AreaGrid(g, g.cfg.area_grid)
    env = ProbeEnv(obs_width=g.cfg.obs_size, obs_height=g.cfg.obs_size)
    env.reset(seed=g.cfg.layout_seed)
    return env


def at(env, cell, h):
    import math
    x, z = env.geometry.cell_center(cell)
    env.agent.pos[:] = [x, 0., z]
    env.agent.dir = -h * math.pi / 2
    env.area_tracker.reset(env.agent.pos)
    env.step_count = 0
    return env.render_obs().copy()
