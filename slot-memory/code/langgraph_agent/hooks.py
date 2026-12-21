"""Explicit seams for future rewards, learners and versioned model updates."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Protocol

from .config import Endpoint


class RewardHook(Protocol):
    def __call__(self, before: dict, action: str, after: dict, audit: dict) -> dict[str, float]: ...


class WeightUpdateHook(Protocol):
    async def __call__(self, endpoint: Endpoint, requested_version: str) -> None:
        """Load, invalidate backend caches, and confirm version before returning."""
        ...


class TrajectorySink(Protocol):
    async def write(self, episode_id: str, transition: dict) -> None:
        """Idempotent on (episode_id, transition['index'])."""
        ...


class JsonlTrajectorySink:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.seen = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                obj = json.loads(line)
                self.seen[(obj['episode_id'], obj['transition']['index'])] = obj['transition']['action']
        self.lock = asyncio.Lock()

    async def write(self, episode_id, transition):
        key = (episode_id, transition['index'])
        async with self.lock:
            if key in self.seen:
                if self.seen[key] != transition['action']:
                    raise RuntimeError('trajectory sink received conflicting action for one transition')
                return
            with self.path.open('a') as handle:
                handle.write(json.dumps({'episode_id': episode_id, 'transition': transition}, ensure_ascii=False) + '\n')
            self.seen[key] = transition['action']
