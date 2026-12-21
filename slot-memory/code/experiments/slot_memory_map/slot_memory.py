"""External content memory with a learned phase index and an observed action graph."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
from typing import Callable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .run import wrap
from .transition_map import PhaseTransition, axis_penalty, phase_features


class FixedEmbedding:
    """Adapt a frozen text embedding provider to a fixed-width batch tensor."""

    def __init__(self, provider: Callable[[Sequence[str]], Tensor], width: int, name: str):
        if width < 1:
            raise ValueError('Embedding width must be positive.')
        self.provider = provider
        self.width = width
        self.name = name

    def __call__(self, texts: Sequence[str]) -> Tensor:
        if not texts:
            return torch.empty((0, self.width))
        vectors = torch.as_tensor(self.provider(texts), dtype=torch.float32).detach().cpu()
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not 0 < vectors.shape[1] <= self.width:
            raise ValueError('Expected one fixed-width embedding per text, within the configured width.')
        if not vectors.isfinite().all() or (vectors.norm(dim=-1) == 0).any():
            raise ValueError('Embedding vectors must be finite and nonzero.')
        return F.pad(F.normalize(vectors, dim=-1), (0, self.width - vectors.shape[1]))


def local_embedding(width: int = 512) -> FixedEmbedding:
    """Deterministic lexical baseline for offline experiments."""
    token_pattern = re.compile(r'[\u3400-\u9fff]|[a-zA-Z_]\w*|-?\d+|[^\s]', re.ASCII)

    def encode(texts):
        vectors = torch.zeros(len(texts), width)
        for row, text in enumerate(texts):
            tokens = token_pattern.findall(text.lower())
            features = tokens or ['<empty>']
            # Unigrams handle arbitrary prose. ASCII bigrams retain field/value
            # pairs and word order without imposing a task-specific schema.
            features = features + [a + ' ' + b for a, b in zip(tokens, tokens[1:])
                                   if a.isascii() and b.isascii()]
            for feature, count in Counter(features).items():
                key = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), 'little')
                vectors[row, key % width] += (1 if key >> 63 else -1) * (1 + math.log1p(count))
        return vectors

    return FixedEmbedding(encode, width, 'lexical-hash-v1')


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    text: str
    embedding: Tensor


class TextMemory:
    """Minimal in-memory content store with exact IDs and cosine retrieval."""

    def __init__(self, embed: FixedEmbedding):
        self.embed = embed
        self.records: dict[str, MemoryRecord] = {}

    def add(self, texts: Sequence[str]) -> list[str]:
        ids = [hashlib.sha256(text.encode()).hexdigest()[:24] for text in texts]
        missing = {key: text for key, text in zip(ids, texts) if key not in self.records}
        if missing:
            vectors = self.embed(list(missing.values()))
            for (key, text), vector in zip(missing.items(), vectors):
                self.records[key] = MemoryRecord(key, text, vector)
        return ids

    def get(self, memory_id: str) -> MemoryRecord:
        return self.records[memory_id]

    def rank(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if k < 1:
            raise ValueError('k must be positive.')
        if not self.records:
            return []
        ids = list(self.records)
        scores = torch.stack([self.get(key).embedding for key in ids]) @ self.embed([query])[0]
        values, indices = scores.topk(min(k, len(ids)))
        return [(ids[index], value) for index, value in zip(indices.tolist(), values.tolist())]


class PhaseBinder(nn.Module):
    """Bind frozen embeddings to periodic slot addresses."""

    def __init__(self, width: int, slots: int):
        super().__init__()
        if slots < 2:
            raise ValueError('Expected at least two slots.')
        self.width = width
        self.slots = slots
        self.router = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, slots))

    def bind(self, embeddings: Tensor) -> Tensor:
        return wrap(self.router(embeddings))


class SlotBinder(PhaseBinder):
    """Phase binder with a fixed action vocabulary for discrete-action experiments."""

    def __init__(self, width: int, slots: int, actions: Sequence[str], conditional: bool):
        super().__init__(width, slots)
        if not actions or len(set(actions)) != len(actions):
            raise ValueError('Expected a nonempty unique action vocabulary.')
        self.actions = tuple(actions)
        self.action_ids = {name: index for index, name in enumerate(actions)}
        self.conditional = conditional
        self.transition = PhaseTransition(len(actions), slots, conditional=conditional)

    def checkpoint(self, embedding_name: str) -> dict:
        return {'width': self.width, 'slots': self.slots, 'actions': self.actions,
                'conditional': self.conditional, 'embedding_name': embedding_name,
                'state_dict': self.state_dict()}


def train_binder(model: SlotBinder, content: TextMemory, edges, updates: int, sparsity: float,
                 optimizer: torch.optim.Optimizer | None = None,
                 generator: torch.Generator | None = None):
    """Train solely on observed edge endpoints, with contrastive node retrieval."""
    if not edges or updates < 1:
        raise ValueError('Training requires observed transitions and positive updates.')
    node_ids = sorted({key for source, _, target in edges for key in (source, target)})
    rows = {key: index for index, key in enumerate(node_ids)}
    vectors = torch.stack([content.get(key).embedding for key in node_ids])
    pairs = torch.tensor([(rows[source], model.action_ids[action], rows[target])
                          for source, action, target in edges])
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    model.train()
    for _ in range(updates):
        source, action, target = pairs[torch.randint(len(pairs), (96,), generator=generator)].T
        negatives = torch.randperm(len(vectors), generator=generator)[:128]
        candidates, inverse = torch.cat((target, source, negatives)).unique(return_inverse=True)
        anchors = model.bind(vectors[candidates])
        expected = anchors[inverse[:len(target)]]
        prediction, delta = model.transition(anchors[inverse[len(target):2 * len(target)]], action)
        logits = phase_features(prediction) @ phase_features(anchors).T / 0.08
        loss = (F.cross_entropy(logits, inverse[:len(target)])
                + (1 - (prediction - expected).cos()).mean()
                + sparsity * axis_penalty(delta))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@dataclass(frozen=True)
class Transition:
    source: str
    action: str
    target: str
    evidence: str
    visits: int | None = None
    phase_distance: float | None = None


class SlotMemory:
    """Coordinates and edges contain IDs. Text is resolved through the content store."""

    def __init__(self, content: TextMemory, binder: SlotBinder):
        if content.embed.width != binder.width:
            raise ValueError('The embedding and binder widths differ.')
        self.content = content
        self.binder = binder.eval()
        self.addresses: dict[str, Tensor] = {}
        self.edges: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))

    @torch.inference_mode()
    def index(self, memory_ids: Sequence[str]):
        pending = list(dict.fromkeys(key for key in memory_ids if key not in self.addresses))
        if pending:
            embeddings = torch.stack([self.content.get(key).embedding for key in pending])
            self.addresses.update(zip(pending, self.binder.bind(embeddings)))

    def remember(self, texts: Sequence[str]) -> list[str]:
        memory_ids = self.content.add(texts)
        self.index(memory_ids)
        return memory_ids

    @torch.inference_mode()
    def rebind(self):
        """Refresh the existing index after a binder update."""
        keys = list(self.addresses)
        if keys:
            embeddings = torch.stack([self.content.get(key).embedding for key in keys])
            self.addresses.update(zip(keys, self.binder.bind(embeddings)))

    def observe(self, source: str, action: str, target: str):
        if action not in self.binder.action_ids:
            raise KeyError(action)
        self.index([source, target])
        self.edges[source][action][target] += 1

    def record_episode(self, observations: Sequence[str], actions: Sequence[str]) -> list[str]:
        if len(observations) != len(actions) + 1:
            raise ValueError('An episode needs one more observation than actions.')
        if any(action not in self.binder.action_ids for action in actions):
            raise ValueError('An episode contains an unregistered action.')
        keys = self.remember(observations)
        for source, action, target in zip(keys, actions, keys[1:]):
            self.observe(source, action, target)
        return keys

    @torch.inference_mode()
    def address(self, text: str) -> Tensor:
        return self.binder.bind(self.content.embed([text]))[0]

    def rank(self, phase: Tensor, k: int = 5, candidates: Sequence[str] | None = None):
        if k < 1:
            raise ValueError('k must be positive.')
        keys = list(self.addresses if candidates is None else candidates)
        if not keys:
            return []
        delta = torch.stack([self.addresses[key] for key in keys]) - phase
        distances = (2 * (1 - delta.cos()).sum(-1)).clamp_min(0).sqrt()
        values, indices = distances.topk(min(k, len(keys)), largest=False)
        return [(keys[index], value) for index, value in zip(indices.tolist(), values.tolist())]

    @torch.inference_mode()
    def transition_candidates(self, source: str, action: str, k: int = 5,
                              candidates: Sequence[str] | None = None,
                              max_distance: float | None = None) -> list[Transition]:
        if k < 1:
            raise ValueError('k must be positive.')
        action_id = self.binder.action_ids[action]
        observed = self.edges.get(source, {}).get(action, {})
        allowed = None if candidates is None else set(candidates)
        known = [(target, count) for target, count in sorted(observed.items(), key=lambda item: -item[1])
                 if allowed is None or target in allowed]
        if known:
            return [Transition(source, action, target, 'observed', visits=count)
                    for target, count in known[:k]]
        predicted, _ = self.binder.transition(self.addresses[source][None], torch.tensor([action_id]))
        return [Transition(source, action, target, 'inferred', phase_distance=distance)
                for target, distance in self.rank(predicted[0], k, candidates)
                if max_distance is None or distance <= max_distance]

    def plan(self, start: str, goals: Sequence[str], budget: int | None = None,
             slot_priority: bool = True, inferred_max_distance: float | None = None,
             inferred_actions: Sequence[str] | None = None) -> tuple[list[Transition] | None, int]:
        """Minimize inferred edges, then hops. Break ties by phase distance."""
        goals = set(goals)
        if not goals or start not in self.addresses or not goals <= self.addresses.keys():
            raise ValueError('Planning requires indexed start and goal IDs.')
        if budget is not None and budget < 0:
            raise ValueError('Planning budget must be nonnegative.')
        if inferred_max_distance is not None:
            if budget is None or not math.isfinite(inferred_max_distance) or inferred_max_distance < 0:
                raise ValueError('Inferred planning requires a finite distance bound and an expansion budget.')
        actions = self.binder.actions if inferred_actions is None else inferred_actions
        goal_addresses = torch.stack([self.addresses[key] for key in sorted(goals)])
        parents = {start: None}
        costs = {start: (0, 0)}
        queue = [(0, 0, 0.0, start)]
        expanded = 0
        while queue:
            inferred, depth, _, node = heapq.heappop(queue)
            if costs[node] != (inferred, depth):
                continue
            if node in goals:
                path = []
                while parents[node] is not None:
                    edge = parents[node]
                    path.append(edge)
                    node = edge.source
                return list(reversed(path)), expanded
            if budget is not None and expanded >= budget:
                break
            expanded += 1
            observed = self.edges.get(node, {})
            successors = [Transition(node, action, target, 'observed', visits=count)
                          for action, targets in observed.items() for target, count in targets.items()]
            if inferred_max_distance is not None:
                successors.extend(edge for action in actions if action not in observed
                                  for edge in self.transition_candidates(
                                      node, action, k=1, max_distance=inferred_max_distance))
            for edge in successors:
                target = edge.target
                cost = (inferred + int(edge.evidence == 'inferred'), depth + 1)
                if target in costs and costs[target] <= cost:
                    continue
                costs[target] = cost
                parents[target] = edge
                hint = float((1 - (goal_addresses - self.addresses[target]).cos()).sum(-1).min())
                heapq.heappush(queue, (*cost, hint if slot_priority else 0.0, target))
        return None, expanded

    def export_graph(self) -> dict:
        return {'addresses': {key: value.tolist() for key, value in self.addresses.items()},
                'edges': [{'source': source, 'action': action, 'target': target, 'count': count}
                          for source, actions in self.edges.items() for action, targets in actions.items()
                          for target, count in targets.items()]}

    @classmethod
    def load(cls, directory: Path, embed: FixedEmbedding):
        checkpoint = torch.load(directory / 'binder.pt', weights_only=True, map_location='cpu')
        if checkpoint['embedding_name'] != embed.name or checkpoint['width'] != embed.width:
            raise ValueError('Load with the embedding provider and width used to fit the binder.')
        binder = SlotBinder(checkpoint['width'], checkpoint['slots'], checkpoint['actions'],
                            checkpoint['conditional'])
        binder.load_state_dict(checkpoint['state_dict'])
        memory = cls(TextMemory(embed), binder)
        payload = json.loads((directory / 'content.json').read_text(encoding='utf-8'))
        if memory.content.add(list(payload.values())) != list(payload):
            raise ValueError('Content IDs do not match their stored texts.')
        graph = json.loads((directory / 'slot_graph.json').read_text(encoding='utf-8'))
        for key, address in graph['addresses'].items():
            memory.content.get(key)
            memory.addresses[key] = torch.tensor(address)
        for edge in graph['edges']:
            memory.edges[edge['source']][edge['action']][edge['target']] = edge['count']
        return memory
