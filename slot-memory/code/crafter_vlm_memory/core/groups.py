"""Memory architecture comparison and ablation group definitions."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

# (group name, memory backend, config overrides)
GROUPS: List[Tuple[str, str, Dict[str, Any]]] = [
    ('B0_no_memory', 'none', {}),
    ('B1_write_only_no_recall', 'mem0', {'memory': {'enable_recall': False}}),
    ('B2_no_maintenance', 'mem0', {'memory': {'enable_maintenance': False}}),
    ('B3_single_episode_only', 'mem0', {'experiment': {'cross_episode_memory': False}}),
    ('M1_incontext_rag', 'incontext_rag', {}),
    ('M2_mem0', 'mem0', {}),
    ('M3_memorybank', 'memorybank', {}),
    ('M4_hipporag', 'hipporag', {}),
    ('M5_reflexion', 'reflexion', {}),
]

GROUPS_BY_NAME: Dict[str, Tuple[str, str, Dict[str, Any]]] = {
    name: (name, backend, overrides) for name, backend, overrides in GROUPS
}
