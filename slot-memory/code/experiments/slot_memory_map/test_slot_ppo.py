"""Check graph rollout policy provenance and terminal handling."""

import random
import unittest

import gymnasium as gym
import torch

from .slot_ppo import ENVIRONMENT, ActorCritic, OnlineMap, actor_input, collect, imagine, layout_split, ppo_batch


class SlotPPOContracts(unittest.TestCase):
    def test_current_actor_resamples_graph_without_writing_observations(self):
        torch.manual_seed(0)
        actor = ActorCritic()
        memory = OnlineMap()
        env = gym.make(ENVIRONMENT)
        generator = torch.Generator().manual_seed(4)
        rng = random.Random(4)
        try:
            (train, train_topologies), (_, held_topologies) = layout_split(env)
            self.assertTrue(set(train_topologies).isdisjoint(held_topologies))
            real = collect(env, train[0], actor, 64, generator, rng)
        finally:
            env.close()
        memory.update(real, 2, generator)
        snapshot = memory.memory.export_graph()
        imagined, counts = imagine(memory, actor, 32, 5, rng, generator, infer=False)
        self.assertEqual(counts['imagined_steps'], 32)
        self.assertEqual(counts['imagined_inferred_steps'], 0)
        self.assertEqual(memory.memory.export_graph(), snapshot)
        edges = {(step.source, step.action, step.target) for _, trajectory in real for step in trajectory}
        for _, trajectory in imagined:
            for step in trajectory:
                self.assertIn((step.source, step.action, step.target), edges)
                with torch.no_grad():
                    logits, _ = actor(actor_input(step.source))
                self.assertAlmostEqual(step.log_prob, logits.log_softmax(-1)[step.action].item(), places=6)

    def test_missing_edge_cuts_trace_and_observed_tail_bootstraps(self):
        torch.manual_seed(1)
        actor = ActorCritic()
        env = gym.make(ENVIRONMENT)
        generator = torch.Generator().manual_seed(1)
        try:
            trajectories = collect(env, 0, actor, 1, generator, random.Random(1))
        finally:
            env.close()
        step = trajectories[0][1][0]
        self.assertFalse(step.terminal)
        batch = ppo_batch(actor, trajectories)
        with torch.no_grad():
            _, target_value = actor(actor_input(step.target))
        self.assertAlmostEqual(batch[3][0].item(), step.reward + 0.99 * target_value.item(), places=6)
        memory = OnlineMap()
        memory.update(trajectories, 0, generator)
        source, action = next(iter(memory.edges[0]))
        self.assertIsNone(memory.imagined_step(0, source, (action + 1) % 5, random.Random(1), False))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
