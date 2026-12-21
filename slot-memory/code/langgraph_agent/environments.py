"""Process-isolated environment actors with local exactly-once step receipts."""
from __future__ import annotations

import importlib
import json
import multiprocessing as mp
import threading
import uuid
from collections import OrderedDict


class NativeAdapter:
    def __init__(self, kind, options):
        self.kind, self.options = kind, options
        dependency_path = options.get("dependency_path")
        if dependency_path:
            import sys
            sys.path.insert(0, dependency_path)
        if kind == "scienceworld":
            if options.get('java_bin'):
                import os
                os.environ['PATH'] = options['java_bin'] + os.pathsep + os.environ.get('PATH', '')
            from text_agent.envs.scienceworld_env import ScienceWorldAdapter
            self.env = ScienceWorldAdapter(options.get("asset_dir"), options.get("jar"),
                                          options.get("simplifications", ""))
        elif kind == 'alfworld':
            from text_agent.envs.alfworld_env import AlfWorldAdapter
            self.env = AlfWorldAdapter(options['alfworld_config'], options['alfworld_eval'])
        elif kind == "miniworld":
            from vlm_miniworld_lora_ppo.config import EnvConfig
            from vlm_miniworld_lora_ppo.env import make_env
            self.cfg = EnvConfig(**options.get("env_config", {}))
            self.env = make_env(self.cfg)
        else:
            raise ValueError(kind)

    def reset(self, spec):
        if self.kind == "scienceworld":
            from text_agent.contracts import EpisodeSpec
            options = spec.get("options", {})
            self.obs = self.env.reset(EpisodeSpec(spec["episode_id"], "scienceworld",
                spec["task"], spec["variation"], options.get("split", "dev"), spec["max_steps"],
                options.get("simplifications", self.options.get("simplifications", ""))))
            return {"public": {"text": self.obs.observation_text, "task": self.obs.task_text,
                                "admissible": self.obs.admissible_commands},
                    "audit": {"score": self.env._env.lastStepScore, "success": False},
                    "terminated": False, "truncated": False, "reward": 0.0}
        if self.kind == 'alfworld':
            from text_agent.contracts import EpisodeSpec
            options = spec['options']
            obs = self.env.reset(EpisodeSpec(spec['episode_id'], 'alfworld', spec['task'],
                spec['variation'], options['alfworld_eval'], spec['max_steps'],
                metadata={'game_files': options['game_files']}))
            return {'public': {'text': obs.observation_text, 'task': obs.task_text,
                               'admissible': obs.admissible_commands},
                    'audit': {'success': False}, 'terminated': False, 'truncated': False, 'reward': 0.0}
        options = spec.get("options", {})
        expected_layout = options.get('layout_sha256')
        if expected_layout and self.env.unwrapped.geometry.layout_sha256 != expected_layout:
            raise ValueError('MiniWorld layout differs from the pinned manifest')
        frame, info = self.env.reset(seed=spec["seed"], options={
            "start": tuple(options.get("start", (0, 0))),
            "goal": tuple(options.get("goal", (7, 7))),
            "heading": float(options.get("heading", 0.0))})
        self.xy = info["agent_xy"].copy()
        self.map_summary = None
        if self.options.get("memory_representation") == "egocentric_map":
            if self.cfg.action_mode != "junction":
                raise ValueError("egocentric_map requires the junction environment")
            # The UI mapper assumes square camera/map aspect. Keep this first
            # experiment on the square 5x5/8x8 tasks it was built for.
            if self.cfg.rows != self.cfg.cols or frame.shape[0] != frame.shape[1]:
                raise ValueError("egocentric_map currently requires square maze and RGB frames")
            from .egocentric_summary import EgocentricSummary
            self.map_summary = EgocentricSummary(self.env, self.options.get("map_max_pixels", 512))
        summary = self.map_summary.observe() if self.map_summary else {}
        return {"public": {"frame": frame, "task": spec["task"] or "Find and reach the red cube.", **summary},
                "audit": info, "terminated": False, "truncated": False, "reward": 0.0}

    def step(self, action):
        if self.kind in {'scienceworld', 'alfworld'}:
            result = self.env.step(action)
            return {"public": {"text": result.observation_text,
                                "admissible": result.admissible_commands},
                    "audit": {"score": result.score, "success": result.success,
                              "reason": result.reason}, "reward": result.reward,
                    "terminated": result.terminated, "truncated": result.truncated}
        import numpy as np
        code = {"LEFT": 0, "RIGHT": 1, "FORWARD": 2}[action]
        frame, reward, terminated, truncated, info = self.env.step(code)
        moved = np.linalg.norm(info["agent_xy"] - self.xy)
        feedback = {"result": "turned" if code != 2 else
                    ("moved" if moved >= self.cfg.forward_step / 2 else "blocked")}
        self.xy = info["agent_xy"].copy()
        summary = self.map_summary.observe() if self.map_summary else {}
        return {"public": {"frame": frame, "feedback": feedback, **summary}, "audit": info,
                "reward": float(reward), "terminated": terminated, "truncated": truncated}

    def close(self):
        self.env.close()


class FakeAdapter:
    def __init__(self, kind, options):
        self.kind, self.options = kind, options
        self.count = 0

    def observation(self):
        if self.kind in {"fake_miniworld", "fake_minigrid"}:
            import numpy as np
            return {"frame": np.full((224, 224, 3), self.count % 255, dtype=np.uint8),
                    "feedback": {"result": "moved"}, "task": "scripted maze"}
        return {"text": f"counter={self.count}", "task": "advance the counter",
                "admissible": ["advance", "look"]}

    def reset(self, spec):
        self.count = 0
        return {"public": self.observation(), "audit": {"counter": 0, "private_token": "AUDIT_ONLY_DO_NOT_PROMPT"}, "reward": 0,
                "terminated": False, "truncated": False}

    def step(self, action):
        self.count += 1
        done = self.count >= self.options.get("success_after", 3)
        return {"public": self.observation(), "audit": {"counter": self.count, "success": done, "private_token": "AUDIT_ONLY_DO_NOT_PROMPT"},
                "reward": float(done), "terminated": done, "truncated": False}

    def close(self):
        pass


def create_adapter(kind, options):
    if kind == 'crafter' and not options.get('factory'):
        from .crafter_env import CrafterAdapter
        return CrafterAdapter(options)
    if kind == 'memory_decision':
        from .memory_decision import MemoryDecisionAdapter
        return MemoryDecisionAdapter()
    if kind.startswith("fake_"):
        return FakeAdapter(kind, options)
    if kind in {"scienceworld", 'alfworld'}:
        return NativeAdapter(kind, options)
    if kind in {'miniworld', 'minigrid'}:
        if kind == 'minigrid':
            from .minigrid import MiniGridAdapter
            adapter = MiniGridAdapter(options)
        else:
            adapter = NativeAdapter(kind, options)
        if options.get('navigation_protocol') == 'return':
            from .return_navigation import ReturnNavigation
            return ReturnNavigation(kind, adapter)
        if options.get('navigation_protocol') in {'stitched_demo', 'stitched_query'}:
            from .stitched_navigation import StitchedNavigation
            return StitchedNavigation(adapter)
        return adapter
    factory = options.get("factory")
    if not factory:
        raise ValueError("custom environment requires options.factory='module:factory'")
    module, name = factory.split(':', 1)
    return getattr(importlib.import_module(module), name)(options)


def _worker(connection, kind, options):
    adapter = None
    session = uuid.uuid4().hex
    episode_id = None
    receipts = OrderedDict()
    seen_actions = {}
    initial = None
    try:
        while True:
            command, payload = connection.recv()
            if command == "close":
                break
            try:
                if adapter is None:
                    adapter = create_adapter(kind, options)
                if command == "reset":
                    if episode_id != payload["episode_id"]:
                        initial = adapter.reset(payload)
                        episode_id = payload["episode_id"]
                        receipts = OrderedDict()
                        seen_actions = {}
                    result = {**initial, "session_id": session}
                elif command == "step":
                    if payload["episode_id"] != episode_id:
                        raise RuntimeError("step belongs to another episode")
                    key = payload["transition_id"]
                    if key in receipts:
                        old_action, result = receipts[key]
                        if old_action != payload["action"]:
                            raise RuntimeError("same transition id supplied with another action")
                    elif key in seen_actions:
                        raise RuntimeError('receipt expired; refusing to re-execute an older transition')
                    else:
                        result = {**adapter.step(payload["action"]), "session_id": session}
                        receipts[key] = (payload["action"], result)
                        seen_actions[key] = payload['action']
                        while len(receipts) > max(1, options.get('receipt_cache_size', 32)):
                            receipts.popitem(last=False)
                else:
                    raise ValueError(command)
                connection.send({"ok": True, "result": result})
            except Exception as exc:
                connection.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    except (EOFError, BrokenPipeError):
        pass
    finally:
        if adapter:
            adapter.close()
        connection.close()


class EnvProcess:
    def __init__(self, kind, options=None, timeout_s=60):
        self.kind, self.options, self.timeout_s = kind, options or {}, timeout_s
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        self.connection = parent
        self.process = ctx.Process(target=_worker, args=(child, kind, self.options), daemon=False)
        self.process.start()
        child.close()
        self.lock = threading.Lock()

    def _rpc(self, command, payload):
        with self.lock:
            if not self.process.is_alive():
                raise RuntimeError("environment process is dead; automatic step replay is forbidden")
            self.connection.send((command, payload))
            if not self.connection.poll(self.timeout_s):
                raise TimeoutError("environment RPC timeout; do not retry a step automatically")
            reply = self.connection.recv()
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def reset(self, spec):
        return self._rpc("reset", spec)

    def step(self, episode_id, transition_id, action):
        return self._rpc("step", {"episode_id": episode_id,
                         "transition_id": transition_id, "action": action})

    def close(self):
        if self.process.is_alive():
            try:
                self.connection.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
            self.process.join(3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(3)
        self.connection.close()
