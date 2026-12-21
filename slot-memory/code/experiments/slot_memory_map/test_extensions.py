"""Check the benchmark boundaries and the semantics of the observed map."""

import unittest

import numpy as np
import torch

from .minigrid_doorkey import ACTION_NAMES, collect_splits
from .tic_tac_toe import EMPTY, enumerate_graph, legal_moves, outcome, split_graph
from .transition_map import ObservedMap, rgb_keys


class BenchmarkContracts(unittest.TestCase):
    def test_legal_board_graph_stops_at_win(self):
        nodes, edges = enumerate_graph()
        self.assertEqual(len(nodes), 5478)
        self.assertEqual(len(edges), 16167)
        self.assertEqual(len(legal_moves(EMPTY)), 9)
        self.assertEqual(outcome('XXXOO____'), 'X')
        self.assertEqual(legal_moves('XXXOO____'), [])
        for source, action, target in edges:
            self.assertEqual(source[action % 9], '_')
            self.assertEqual(target[action % 9], 'X' if action < 9 else 'O')
            self.assertEqual(sum(a != b for a, b in zip(source, target)), 1)

    def test_board_holdout_disjoint_from_training(self):
        edges, training, held, observed = split_graph(0)
        self.assertTrue(held.isdisjoint(observed))
        self.assertTrue(any(after in held for _, _, after in edges))
        known = set(training)
        self.assertTrue(any(edge[0] in observed and edge[2] in observed and edge not in known for edge in edges))

    def test_doorkey_split_stages_and_pixels(self):
        training, seen, held = collect_splits(3, 2, 0)
        self.assertEqual({ep.layout for ep in training}, {ep.layout for ep in seen})
        self.assertTrue({ep.layout for ep in training}.isdisjoint(ep.layout for ep in held))
        self.assertTrue({ep.topology for ep in training}.isdisjoint(ep.topology for ep in held))
        for episode in training + seen + held:
            self.assertEqual(episode.rgb.shape, (len(episode.actions) + 1, 3, 32, 32))
            self.assertEqual(episode.rgb.dtype, np.uint8)
            self.assertTrue((np.diff(episode.stages) >= 0).all())
            self.assertEqual(set(episode.stages), {0, 1, 2, 3})
            self.assertEqual(int(episode.stages[-1]), 3)
            self.assertTrue(set(episode.actions).issubset(range(len(ACTION_NAMES))))
            self.assertNotEqual(rgb_keys(episode.rgb[:1], [0]), rgb_keys(episode.rgb[:1], [1]))

    def test_forecast_lookup_distinguishes_unseen_and_observed_addresses(self):
        memory = ObservedMap(['a', 'b'], torch.tensor([[0., 0.], [1., 0.]]), [('a', 0, 'b')])
        self.assertEqual(memory.lookup(torch.tensor([[0., 0.], [1., 0.], [0., 2.]])),
                         ['a', 'b', None])
        self.assertEqual(memory.successors[('a', 0)], 'b')


if __name__ == '__main__':
    unittest.main()
