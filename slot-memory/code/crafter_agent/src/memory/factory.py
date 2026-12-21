from .base import count_tokens
from .baselines import (
    HippoRAGBackend, InContextRAG, Mem0Backend, MemoryBankBackend, NoMemory, ReflexionBackend,
)
from .embedder import build_embedder
from .slot_memory_backend import SlotMemoryBackend, SlotMemoryConfig

BASELINES = {
    "none": NoMemory, "incontext_rag": InContextRAG, "mem0": Mem0Backend,
    "memorybank": MemoryBankBackend, "hipporag": HippoRAGBackend, "reflexion": ReflexionBackend,
}


def make_memory(name, options, *, embedding_name="all-MiniLM-L6-v2", slot_config=None,
                counter=count_tokens, embedder=None, writer=None, maintenance=True, unverified_semantic_ablation=False):
    if name == "none":
        return NoMemory(None, options.budget(), counter=counter)
    embedder = embedder or build_embedder(embedding_name)
    if name == "slot_memory":
        cfg = SlotMemoryConfig.model_validate({**(slot_config or {}),
                                              "enable_maintenance": maintenance})
        concrete = SlotMemoryBackend
        if unverified_semantic_ablation:
            from .unverified_ablation import UnverifiedSemanticAblation
            concrete = UnverifiedSemanticAblation
        return concrete(cfg, embedder, token_budget=options.budget(), counter=counter)
    return BASELINES[name](embedder, options.budget(), counter=counter, writer=writer,
                           maintenance=maintenance)
