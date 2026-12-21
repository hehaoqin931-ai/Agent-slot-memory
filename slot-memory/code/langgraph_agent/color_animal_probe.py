"""Closed-set phase forecasts on the existing color/animal split, without LLMs."""

from collections import Counter

import torch

from experiments.slot_memory_map.run import ACTIONS, make_split, sample_walks
from experiments.slot_memory_map.transition_map import phase_features

from .slot_binding import MemoryEdge, MemoryNode, SlotBank


@torch.inference_mode()
def _measure(bank, catalog, vectors, cases, observed, ratio_gate=0.7):
    index = {node: i for i, node in enumerate(catalog)}
    phases = bank.binder.bind(vectors)
    slots = phases.shape[-1]
    scores = {}
    for label, edges in cases.items():
        sources = torch.tensor([index[src] for src, _, _ in edges])
        targets = torch.tensor([index[dst] for _, _, dst in edges])
        actions = bank.action_vectors([ACTIONS[action] for _, action, _ in edges])
        predictions = bank.binder.predict(phases[sources], actions)
        similarity = phase_features(predictions) @ phase_features(phases).T
        rank = similarity.topk(3).indices
        # Chord distance on the S-torus: d = sqrt(2 * (S - sum_k cos(delta_k))).
        top2_sim = similarity.topk(2).values
        top2_dist = (2.0 * (slots - top2_sim)).clamp_min(0.0).sqrt()
        accepted = top2_dist[:, 0] <= ratio_gate * top2_dist[:, 1].clamp_min(1e-6)
        hits1 = rank[:, 0] == targets
        scores[label] = {'n': len(edges),
                         'phase_hits_at_1': int(hits1.sum()),
                         'phase_hits_at_3': int((rank == targets[:, None]).any(dim=1).sum()),
                         'gated_accepted': int(accepted.sum()),
                         'gated_hits_at_1': int((hits1 & accepted).sum()),
                         'exact_lookup_hits': sum(observed[(s, a, t)] > 0 for s, a, t in edges)}
    return scores


def run_probe(seed, episode_count, replay_passes, replay_samples=32, repeat_fresh=False):
    split = make_split(seed)
    catalog = sorted({node for s, _, t in split.legal for node in (s, t)})
    cases = {'train_graph': split.train, 'held_edge': split.unseen_edges,
             'held_target': [e for e in split.legal if e[0] not in split.unseen_nodes
                             and e[2] in split.unseen_nodes]}
    demonstrations = sample_walks(split.train, episode_count, seed + 1)
    bank = SlotBank(updates=1, replay_capacity=2048, replay_samples=0 if repeat_fresh else replay_samples)
    raw = bank.embed(catalog)
    vectors = torch.cat((raw, torch.zeros_like(raw), torch.zeros_like(raw)), dim=1)
    lookup = {text: MemoryNode(vectors[i], raw[i], text, [], raw[i]) for i, text in enumerate(catalog)}
    observed = Counter()
    rows = []
    default_marks = (0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    checkpoints = {m for m in default_marks if m <= episode_count} | {episode_count}
    rows.append({'episodes': 0, 'optimizer_steps': 0, 'unique_observed_edges': 0,
                 'train_graph_edges': len(split.train),
                 'split': _measure(bank, catalog, vectors, cases, observed)})
    for i, walk in enumerate(demonstrations, 1):
        sequence = [walk[0][0], *(dst for _, _, dst in walk)]
        nodes = {(str(i), j): lookup[text] for j, text in enumerate(sequence)}
        edges = [MemoryEdge((str(i), j), ACTIONS[action], (str(i), j + 1))
                 for j, (_, action, _) in enumerate(walk)]
        if repeat_fresh:
            bank.updates = 1 + (replay_passes if i > 1 else 0)
            bank.add(nodes, edges)
        else:
            bank.add(nodes, edges, defer_training=True)
            bank.consolidate(edges, replay_passes)
        bank.finish_episode()
        observed.update(walk)
        if i in checkpoints:
            rows.append({'episodes': i, 'optimizer_steps': bank.optimizer_steps,
                         'unique_observed_edges': len(observed),
                         'train_graph_edges': len(split.train),
                         'split': _measure(bank, catalog, vectors, cases, observed)})
    return rows


def run_fixed_data_step_curve(seed, episode_count, step_marks=(0, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024),
                              batch_size=64):
    """Hold observed trajectories fixed at `episode_count` and sweep pure optimizer steps."""
    split = make_split(seed)
    catalog = sorted({node for s, _, t in split.legal for node in (s, t)})
    cases = {'train_graph': split.train, 'held_edge': split.unseen_edges,
             'held_target': [e for e in split.legal if e[0] not in split.unseen_nodes
                             and e[2] in split.unseen_nodes]}
    demonstrations = sample_walks(split.train, episode_count, seed + 1)
    bank = SlotBank(updates=1, replay_capacity=4096, replay_samples=batch_size)
    raw = bank.embed(catalog)
    vectors = torch.cat((raw, torch.zeros_like(raw), torch.zeros_like(raw)), dim=1)
    lookup = {text: MemoryNode(vectors[i], raw[i], text, [], raw[i]) for i, text in enumerate(catalog)}
    observed = Counter()
    for i, walk in enumerate(demonstrations, 1):
        sequence = [walk[0][0], *(dst for _, _, dst in walk)]
        nodes = {(str(i), j): lookup[text] for j, text in enumerate(sequence)}
        edges = [MemoryEdge((str(i), j), ACTIONS[action], (str(i), j + 1))
                 for j, (_, action, _) in enumerate(walk)]
        bank.add(nodes, edges, defer_training=True)
        bank.replay.extend(edges)
        observed.update(walk)
    all_edges = list(bank.replay)
    marks = sorted(set(step_marks))
    rows = []
    done = 0
    for target in marks:
        while done < target:
            batch = bank._sample(all_edges, batch_size)
            bank._fit(batch, len(batch), 1)
            done += 1
        rows.append({'episodes': episode_count, 'optimizer_steps': bank.optimizer_steps,
                     'unique_observed_edges': len(observed),
                     'train_graph_edges': len(split.train),
                     'split': _measure(bank, catalog, vectors, cases, observed)})
    return rows
