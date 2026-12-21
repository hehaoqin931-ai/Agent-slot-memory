import multiprocessing as mp
import threading

from cognitive_map_e0sem.agent_runtime.env_pool import EnvPool as BaseEnvPool
from cognitive_map_e0sem.agent_runtime.env_pool import _info, build_atlas, render

from .p0 import Observation, local_context


def _worker(conn, shard, tile, env_id):
    import gymnasium as gym
    import minigrid  # noqa: F401
    atlas = build_atlas(tile)
    envs = [gym.make(env_id) for _ in range(shard)]
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == 'close':
                return
            slot, arg = payload
            env = envs[slot]
            if cmd == 'reset':
                env.reset(seed=int(arg))
            else:
                _, reward, terminated, truncated, _ = env.step(int(arg))
            unwrapped = env.unwrapped
            partial = unwrapped.gen_obs()['image']
            obs = Observation(render(partial, atlas, self_marker=False),
                              local_context(partial, unwrapped.carrying))
            info = _info(unwrapped)
            if cmd == 'reset':
                conn.send((obs, info))
            else:
                conn.send((obs, reward, terminated or truncated, info))
    finally:
        for env in envs:
            env.close()
        conn.close()


class EnvPool(BaseEnvPool):
    def __init__(self, n_envs, n_workers, tile=32):
        self.n_envs = n_envs
        self.n_workers = min(n_workers, n_envs)
        ctx = mp.get_context('spawn')
        self.conns, self.procs, self.locks = [], [], []
        self.owner, self.slot = [], []
        sizes = [n_envs // self.n_workers + (i < n_envs % self.n_workers)
                 for i in range(self.n_workers)]
        for worker, size in enumerate(sizes):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_worker, args=(child, size, tile,
                                  'MiniGrid-DoorKey-8x8-v0'), daemon=True)
            process.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(process)
            self.locks.append(threading.Lock())
            for slot in range(size):
                self.owner.append(worker)
                self.slot.append(slot)
        self._seed = 0
