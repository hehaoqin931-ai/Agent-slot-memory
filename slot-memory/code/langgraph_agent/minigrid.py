"""Fixed-wall MiniGrid FourRooms with a movable native goal and RGB-only input."""

from minigrid.core.world_object import Goal

from vlm_minigrid.environment import make_env, map_hash, pixels


def floor_graph(env):
    floor = {(x, y) for x in range(env.width) for y in range(env.height)
             if env.grid.get(x, y) is None or env.grid.get(x, y).type == 'goal'}
    offsets = ((0, 1), (0, -1), (1, 0), (-1, 0))
    return {(x, y): sorted((x + dx, y + dy) for dx, dy in offsets if (x + dx, y + dy) in floor)
            for x, y in sorted(floor)}


class MiniGridAdapter:
    def __init__(self, options):
        cfg = options['env_config']
        self.env = make_env(cfg['layout_seed'], 'MiniGrid-FourRooms-v0')
        self.layout_hash = map_hash(self.env)
        self.goal = None

    def reset(self, spec):
        options = spec['options']
        if options['layout_sha256'] != self.layout_hash:
            raise ValueError('MiniGrid wall layout differs from the pinned manifest')
        if self.goal is not None:
            self.env.grid.set(*self.goal, None)
        start, goal = tuple(options['start']), tuple(options['goal'])
        if start == goal or any(self.env.grid.get(*cell) is not None for cell in (start, goal)):
            raise ValueError('MiniGrid endpoints must be distinct open tiles')
        self.env.grid.set(*goal, Goal())
        self.goal = goal
        self.env.agent_pos = start
        self.env.agent_dir = int(options['heading'])
        self.env.carrying = None
        self.env.step_count = 0
        return {'public': {'frame': pixels(self.env), 'task': spec['task']},
                'audit': {'layout_sha256': self.layout_hash, 'success': False, 'pos': tuple(self.env.agent_pos), 'agent_dir': int(self.env.agent_dir)},
                'terminated': False, 'truncated': False, 'reward': 0.0}

    def step(self, action):
        before = tuple(self.env.agent_pos)
        _, reward, terminated, truncated, _ = self.env.step({'LEFT': 0, 'RIGHT': 1, 'FORWARD': 2}[action])
        result = 'turned' if action != 'FORWARD' else 'blocked' if before == tuple(self.env.agent_pos) else 'moved'
        return {'public': {'frame': pixels(self.env), 'feedback': {'result': result}},
                'audit': {'success': bool(terminated and tuple(self.env.agent_pos) == self.goal),
                          'pos': tuple(self.env.agent_pos), 'agent_dir': int(self.env.agent_dir)},
                'terminated': bool(terminated), 'truncated': bool(truncated), 'reward': float(reward)}

    def close(self):
        self.env.close()
