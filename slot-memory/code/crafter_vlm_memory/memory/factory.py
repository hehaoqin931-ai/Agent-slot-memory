"""Factory mapping config backend names to MemoryBackend classes."""

from __future__ import annotations

from typing import Any, Dict

from .base import MemoryBackend
from .hipporag_backend import HippoRagBackend
from .incontext_rag_backend import InContextRagBackend
from .mem0_backend import Mem0Backend
from .memorybank_backend import MemoryBankBackend
from .no_memory import NoMemoryBackend
from .reflexion_backend import ReflexionBackend

BACKENDS = {
    'none': NoMemoryBackend,
    'incontext_rag': InContextRagBackend,
    'mem0': Mem0Backend,
    'memorybank': MemoryBankBackend,
    'hipporag': HippoRagBackend,
    'reflexion': ReflexionBackend,
}


def create_memory_backend(
    memory_config: Dict[str, Any],
    llm_client: Any,
    embedder: Any,
    backend: str | None = None,
) -> MemoryBackend:
    config = dict(memory_config or {})
    name = backend or str(config.get('backend', 'none'))
    if name not in BACKENDS:
        raise ValueError(f'unknown memory backend: {name!r}; expected one of {sorted(BACKENDS)}')
    return BACKENDS[name](config, llm_client, embedder)
