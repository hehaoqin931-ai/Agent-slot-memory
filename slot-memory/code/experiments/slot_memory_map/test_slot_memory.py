"""Regression checks for variable-length content and graph evidence."""

import unittest

import torch

from .slot_memory import FixedEmbedding, SlotBinder, SlotMemory, TextMemory


class SlotMemoryContracts(unittest.TestCase):
    def setUp(self):
        self.embed = FixedEmbedding(
            lambda texts: torch.tensor([[1, len(text), text.count('a') + 1] for text in texts]),
            width=8, name='test-provider',
        )
        self.memory = SlotMemory(TextMemory(self.embed), SlotBinder(8, 2, ('move',), False))

    def test_lengths_and_batch_size_are_independent_of_router_shape(self):
        short, long = 'a', 'Checked the repository.\n' * 50
        vectors = self.embed([short, long])
        self.assertEqual(vectors.shape, (2, 8))
        torch.testing.assert_close(vectors[:, 3:], torch.zeros(2, 5))
        ids = self.memory.remember([short, long])
        torch.testing.assert_close(self.memory.address(short), self.memory.addresses[ids[0]])
        self.assertEqual(self.memory.content.get(ids[1]).text, long)
        self.assertEqual(self.memory.content.rank(long, 1)[0][0], ids[1])

    def test_inference_cannot_write_observed_reachability(self):
        start, goal = self.memory.remember(['start', 'reachable after action'])
        proposal = self.memory.transition_candidates(start, 'move', candidates=[goal])[0]
        self.assertEqual(proposal.evidence, 'inferred')
        self.assertIsNone(self.memory.plan(start, [goal])[0])
        self.assertFalse(self.memory.export_graph()['edges'])
        self.memory.observe(start, 'move', goal)
        self.memory.observe(start, 'move', goal)
        path, _ = self.memory.plan(start, [goal], budget=1)
        self.assertEqual([edge.target for edge in path], [goal])
        self.assertEqual(path[0].visits, 2)
        self.assertEqual(path[0].evidence, 'observed')
        graph = self.memory.export_graph()
        self.assertEqual(set(graph['addresses']), {start, goal})
        self.assertNotIn('reachable after action', repr(graph))


if __name__ == '__main__':
    unittest.main()
