"""Shared phase operators and the observed graph for slot-map experiments."""

from collections import Counter
from hashlib import sha256

import numpy as np
import torch
from torch import nn

from .run import wrap


def phase_features(address):
    return torch.stack((address.cos(), address.sin()), dim=-1).flatten(-2)


class PhaseTransition(nn.Module):
    def __init__(self, n_actions, slots, conditional=False):
        super().__init__()
        self.rotations = nn.Embedding(n_actions, slots)
        nn.init.normal_(self.rotations.weight, std=0.15)
        self.context = None
        if conditional:
            self.context = nn.Sequential(
                nn.Linear(3 * slots, 128), nn.GELU(), nn.Linear(128, slots)
            )

    def forward(self, address, action):
        control = self.rotations(action)
        if self.context is not None:
            features = torch.cat((phase_features(address), control), dim=-1)
            control = control + self.context(features)
        delta = wrap(control)
        return wrap(address + delta), delta


def axis_penalty(delta):
    """Mean movement outside the strongest slot, with exchangeable slots."""
    absolute = delta.abs()
    return (absolute.sum(-1) - absolute.amax(-1)).mean() / (delta.shape[-1] - 1)


def rgb_keys(frames, progress):
    return [sha256(frame.tobytes() + bytes((int(stage),))).hexdigest()[:24]
            for frame, stage in zip(frames, progress)]


class ObservedMap:
    def __init__(self, node_ids, phases, edges):
        self.node_ids = list(node_ids)
        self.features = phase_features(phases)
        self.phases = phases
        self.edges = Counter(edges)
        successors = {}
        for source, action, target in self.edges:
            key = (source, action)
            if key in successors and successors[key] != target:
                successors[key] = None
            else:
                successors[key] = target
        self.successors = successors
        distances = torch.cat([
            self._distances_to_other_nodes(start, min(start + 256, len(phases)))
            for start in range(0, len(phases), 256)
        ])
        self.radii = 0.45 * distances

    def _pairwise_distances(self, features):
        return (2 * (self.phases.shape[-1] - features @ self.features.T)).clamp_min(0).sqrt()

    def _distances_to_other_nodes(self, start, end):
        distances = self._pairwise_distances(self.features[start:end])
        indices = torch.arange(end - start)
        distances[indices, indices + start] = float('inf')
        return distances.min(-1).values

    def lookup(self, addresses, require_support=True):
        results = []
        for block in addresses.split(256):
            distances = self._pairwise_distances(phase_features(block))
            if not require_support:
                results.extend(self.node_ids[i] for i in distances.argmin(-1).tolist())
                continue
            accepted = distances <= self.radii
            choice = distances.masked_fill(~accepted, float('inf')).argmin(-1)
            results.extend(self.node_ids[index] if found else None
                           for index, found in zip(choice.tolist(), accepted.any(-1).tolist()))
        return results

    def export(self):
        return {
            'nodes': [{'id': node, 'phase_rad': phase, 'support_radius_joint_chord': radius}
                      for node, phase, radius in zip(self.node_ids, self.phases.tolist(), self.radii.tolist())],
            'observed_edges': [{'source': src, 'action_id': int(action), 'target': dst, 'visits': visits}
                               for (src, action, dst), visits in sorted(self.edges.items())],
        }


def horizon_metrics(hits, counts):
    return {str(i + 1): {'correct': int(hit), 'total': int(count)}
            for i, (hit, count) in enumerate(zip(hits, counts)) if count}


def effect_summary(delta):
    absolute = np.abs(np.asarray(delta))
    mean = absolute.mean(axis=0)
    return {'count': len(absolute), 'mean_abs_rad_by_slot': mean.tolist(),
            'dominant_slot': int(mean.argmax()), 'dominant_share': float(mean.max() / max(mean.sum(), 1e-9))}
