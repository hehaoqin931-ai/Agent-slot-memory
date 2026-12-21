"""Coordinate-free state cards and order-invariant atomic embeddings."""
from collections import OrderedDict
from dataclasses import dataclass
import re

import torch
from torch.nn.functional import normalize

from .perception_and_memory_api import evidence_safe


def canonical(text):
    return re.sub(r"\s*:\s*", ": ", " ".join(text.casefold().split()))


@dataclass(frozen=True)
class MemoryObservation:
    """Only the public metadata required by the legacy text rankers."""
    episode_id: int
    step_id: int
    stats: dict[str, int]
    inventory: dict[str, int]
    legal_actions: tuple[str, ...]

    @property
    def address(self):
        return self.episode_id, self.step_id

    @classmethod
    def from_actor(cls, obs):
        return cls(obs.episode_id, obs.step_id, obs.stats, obs.inventory, obs.legal_actions)


@dataclass(frozen=True)
class VisualAnchor:
    raw_snapshot_b64: str | None = None
    aligned_vision_emb: tuple[float, ...] | None = None
    vlm_sae_vec: tuple[float, ...] | None = None


@dataclass(frozen=True)
class UniversalStateCard:
    view_context: str
    agent_state: tuple[str, ...]
    world_facts: tuple[str, ...]
    uncertainties: tuple[str, ...] = ()
    last_delta: str = ""
    visual_anchor: VisualAnchor | None = None
    valid: bool = True

    def normalized_facts(self):
        return tuple(sorted({canonical(fact) for fact in (*self.agent_state, *self.world_facts)
                             if fact.strip()}))

    def snapshot(self):
        return {"view_context": self.view_context, "agent_state": self.agent_state,
                "world_facts": self.world_facts, "uncertainties": self.uncertainties}

    def query(self):
        return " | ".join((self.view_context, *self.normalized_facts()))


class CanonicalFactEmbedder:
    def __init__(self, base_embed, *, cache_size=16384, mode="atomic"):
        self.base = base_embed
        self.width = base_embed.width
        self.mode = mode
        self.cache = OrderedDict()
        self.cache_size = cache_size

    def __call__(self, texts):
        return self.base(texts)

    def encode(self, card):
        if card.visual_anchor is not None:
            raise ValueError("Visual anchors are reserved for the multimodal phase")
        facts = card.normalized_facts()
        view = canonical(card.view_context) or "<empty>"
        if self.mode == "whole":
            import json
            return self.base([json.dumps(card.snapshot(), ensure_ascii=False)])[0]
        keys = tuple(dict.fromkeys((*facts, view)))
        missing = [text for text in keys if text not in self.cache]
        if missing:
            self.cache.update(zip(missing, self.base(missing)))
        for key in keys:
            self.cache.move_to_end(key)
        view_emb = self.cache[view]
        if facts:
            fact_mean = torch.stack([self.cache[text] for text in facts]).mean(0)
            # Each atomic vector is normalized by FixedEmbedding. Normalize only
            # the final mixture so disagreement between atoms keeps its magnitude.
            result = normalize(.8 * fact_mean + .2 * view_emb, dim=0)
        else:
            result = view_emb
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return result


def safe_card(data):
    clean = {}
    for name, value in data.items():
        if isinstance(value, str):
            if not evidence_safe(value):
                raise ValueError("Unsafe state card text")
            clean[name] = value.strip()
        else:
            if any(not evidence_safe(item) for item in value):
                raise ValueError("Unsafe state card fact")
            clean[name] = tuple(item.strip() for item in value if item.strip())
    return UniversalStateCard(**clean)
