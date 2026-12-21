"""Run with python -B -m unittest discover -s /absolute/path/vlm_minigrid -v."""

import json
import random
import unittest
from unittest.mock import patch

import numpy as np
from minigrid.core.constants import DIR_TO_VEC, OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.world_object import Door, Floor, Goal, Key, Wall
from minigrid.minigrid_env import MiniGridEnv

if __package__:
    from .environment import (
        local_map, make_env, map_hash, pixels, relative_direction, restore,
        score_map, shortest_actions, snapshot, visible_cells,
    )
else:
    from environment import (
        local_map, make_env, map_hash, pixels, relative_direction, restore,
        score_map, shortest_actions, snapshot, visible_cells,
    )


class EnvironmentTests(unittest.TestCase):
    def new_env(self, seed=0, env_id="MiniGrid-FourRooms-v0"):
        env = make_env(seed, env_id)
        self.addCleanup(env.close)
        return env

    def open_env(self, size=15):
        env = self.new_env()
        env.width = env.height = size
        env.grid = Grid(size, size)
        env.grid.wall_rect(0, 0, size, size)
        env.agent_pos = (size // 2, size // 2)
        env.agent_dir = 0
        return env

    def assert_step_equal(self, first, second):
        self.assertEqual(first[1:], second[1:])
        np.testing.assert_array_equal(first[0]["image"], second[0]["image"])
        self.assertEqual(first[0]["mission"], second[0]["mission"])
        self.assertEqual(first[0]["direction"], second[0]["direction"])

    def execute(self, env, actions):
        self.assertIsNotNone(actions)
        for action in actions:
            self.assertIn(action, (0, 1, 2))
            _, reward, terminated, truncated, _ = env.step(action)
            self.assertEqual(reward, 0)
            self.assertFalse(terminated)
            self.assertFalse(truncated)

    def test_100_seeds_opaque_walls_no_goals(self):
        hidden_views = 0
        hashes = set()
        for seed in range(100):
            with self.subTest(seed=seed):
                env = self.new_env(seed)
                self.assertIsInstance(env, MiniGridEnv)
                self.assertIs(env.unwrapped, env)
                self.assertEqual(env.np_random_seed, seed)
                self.assertEqual(env.max_steps, 10000)
                self.assertFalse(env.see_through_walls)
                self.assertEqual(env.step_count, 0)
                self.assertEqual(env.mission, "explore and return to the start")
                self.assertEqual(env.action_space.n, 3)
                self.assertEqual([int(env.actions.left), int(env.actions.right),
                                  int(env.actions.forward)], [0, 1, 2])
                self.assertTrue(env.observation_space.contains(env.gen_obs()))
                walls = 0
                for cell in env.grid.grid:
                    if cell is not None:
                        self.assertNotIsInstance(cell, Goal)
                        if cell.type == "wall":
                            walls += 1
                            self.assertFalse(cell.see_behind())
                self.assertGreater(walls, 0)
                direction = env.agent_dir
                for view_dir in range(4):
                    env.agent_dir = view_dir
                    _, opaque = env.gen_obs_grid()
                    env.see_through_walls = True
                    _, transparent = env.gen_obs_grid()
                    env.see_through_walls = False
                    self.assertTrue(transparent.all())
                    self.assertTrue(np.all(opaque <= transparent))
                    hidden_views += int(not opaque.all())
                env.agent_dir = direction
                hashes.add(map_hash(env))
        self.assertGreater(hidden_views, 0)
        self.assertGreater(len(hashes), 1)

    def test_alternative_env_id(self):
        env = self.new_env(9, "MiniGrid-Empty-8x8-v0")
        self.assertFalse(env.see_through_walls)
        self.assertEqual(env.max_steps, 10000)
        self.assertFalse(any(isinstance(cell, Goal) for cell in env.grid.grid))
        self.assertEqual(pixels(env).shape, (224, 224, 3))

    def test_factory_removes_all_goals(self):
        env = self.new_env()
        original_reset = env.reset

        def reset_with_goals(*, seed):
            original_reset(seed=seed)
            for point in ((1, 1), (2, 1), (3, 1)):
                env.grid.set(*point, Goal())
            return env.gen_obs(), {}

        with patch.object(env, "reset", side_effect=reset_with_goals):
            with patch(f"{make_env.__module__}.gym.make", return_value=env):
                result = make_env(11)
        self.assertIs(result, env)
        self.assertFalse(any(isinstance(cell, Goal) for cell in env.grid.grid))

    def test_fixed_seed_action_and_pixel_replay(self):
        rng = random.Random(42)
        actions = [rng.randrange(3) for _ in range(80)]
        for seed in (0, 7, 99):
            with self.subTest(seed=seed):
                first, second = self.new_env(seed), self.new_env(seed)
                self.assertEqual(snapshot(first), snapshot(second))
                self.assertEqual(map_hash(first), map_hash(second))
                for action in actions:
                    self.assert_step_equal(first.step(action), second.step(action))
                    np.testing.assert_array_equal(pixels(first), pixels(second))
                self.assertEqual(snapshot(first), snapshot(second))

    def test_pixels_are_native_uint8_pov_and_four_turns_match(self):
        for seed in (0, 1, 13, 99):
            env = self.new_env(seed)
            initial_pose = tuple(env.agent_pos), env.agent_dir
            with patch.object(env, "get_pov_render", wraps=env.get_pov_render) as render:
                image = pixels(env)
                render.assert_called_once_with(32)
            self.assertEqual(image.dtype, np.uint8)
            self.assertEqual(image.shape, (224, 224, 3))
            np.testing.assert_array_equal(image, env.get_pov_render(32))
            for rotation in (0, 1):
                self.execute(env, [rotation] * 4)
                np.testing.assert_array_equal(image, pixels(env))
                self.assertEqual((tuple(env.agent_pos), env.agent_dir), initial_pose)
            self.assertEqual(env.step_count, 8)

    def test_json_snapshot_restores_in_place_rng_and_action_pixels(self):
        env = self.new_env(23)
        self.execute(env, [0, 2, 1, 2, 2, 0])
        initial_image = pixels(env)
        saved = json.loads(json.dumps(snapshot(env), allow_nan=False))
        self.assertEqual(np.asarray(saved["grid"]).shape, (19, 19, 3))
        self.assertNotIn(OBJECT_TO_IDX["unseen"], np.asarray(saved["grid"])[:, :, 0])
        actions = [2, 1, 2, 0, 2, 0, 1, 2] * 5
        traces = []
        for action in actions:
            output = env.step(action)
            traces.append((output, pixels(env)))
        final_state = snapshot(env)
        expected_draws = env.np_random.integers(0, 2**31, size=20)

        env.grid.set(0, 0, None)
        env.mission = "changed"
        env.see_through_walls = True
        env.max_steps = 1
        env.agent_view_size = 5
        identity = id(env)
        self.assertIsNone(restore(env, saved))
        self.assertEqual(id(env), identity)
        self.assertEqual(snapshot(env), saved)
        np.testing.assert_array_equal(pixels(env), initial_image)
        for action, (expected_output, expected_image) in zip(actions, traces):
            self.assert_step_equal(env.step(action), expected_output)
            np.testing.assert_array_equal(pixels(env), expected_image)
        self.assertEqual(snapshot(env), final_state)
        np.testing.assert_array_equal(env.np_random.integers(0, 2**31, size=20), expected_draws)

        other = self.new_env(98)
        restore(other, saved)
        self.assertEqual(snapshot(other), saved)
        np.testing.assert_array_equal(pixels(other), initial_image)

    def test_snapshot_copies_data_and_restores_complete_object_encoding(self):
        env = self.open_env()
        env.grid.set(8, 7, Door("yellow", is_open=False, is_locked=True))
        env.grid.set(7, 8, Floor("blue"))
        env.carrying = Key("yellow")
        saved = json.loads(json.dumps(snapshot(env)))
        image = pixels(env)
        env.grid.get(8, 7).is_locked = False
        env.grid.get(8, 7).is_open = True
        env.carrying = None
        self.assertNotEqual(snapshot(env), saved)
        restore(env, saved)
        self.assertEqual(snapshot(env), saved)
        np.testing.assert_array_equal(pixels(env), image)
        saved["grid"][0][0][0] = OBJECT_TO_IDX["empty"]
        self.assertIsInstance(env.grid.get(0, 0), Wall)
        saved["np_random_state"]["state"]["state"] = 0
        self.assertNotEqual(env.np_random.bit_generator.state["state"]["state"], 0)

    def test_snapshot_preserves_time_limit(self):
        env = self.new_env()
        env.step_count = 9999
        saved = json.loads(json.dumps(snapshot(env)))
        result = env.step(0)
        self.assertFalse(result[2])
        self.assertTrue(result[3])
        restore(env, saved)
        self.assert_step_equal(result, env.step(0))

    def test_map_hash_only_wall_layout(self):
        env = self.open_env()
        original = map_hash(env)
        self.assertEqual(len(original), 64)
        int(original, 16)
        self.execute(env, [0, 2, 1])
        env.mission = "different"
        env.grid.get(0, 0).color = "red"
        env.grid.set(8, 8, Floor("green"))
        self.assertEqual(map_hash(env), original)
        env.grid.set(8, 8, Wall())
        self.assertNotEqual(map_hash(env), original)
        env.grid.set(8, 8, None)
        self.assertEqual(map_hash(env), original)

    def test_visibility_coordinates_match_inverse_projection_all_directions(self):
        env = self.new_env(12)
        for position in ((1, 1), (17, 17), (8, 8), (10, 10)):
            env.agent_pos = position
            for direction in range(4):
                with self.subTest(position=position, direction=direction):
                    env.agent_dir = direction
                    before = snapshot(env)
                    _, mask = env.gen_obs_grid()
                    expected = set()
                    for x in range(env.width):
                        for y in range(env.height):
                            vx, vy = env.get_view_coords(x, y)
                            if 0 <= vx < 7 and 0 <= vy < 7 and mask[vx, vy]:
                                expected.add((x, y))
                    actual = visible_cells(env)
                    self.assertEqual(actual, expected)
                    self.assertIn(position, actual)
                    self.assertTrue(all(type(x) is int and type(y) is int for x, y in actual))
                    self.assertEqual(snapshot(env), before)

    def test_visibility_wall_occlusion_and_pixels_do_not_disclose_hidden_truth(self):
        for direction in range(4):
            with self.subTest(direction=direction):
                env = self.open_env()
                env.agent_dir = direction
                start = np.asarray(env.agent_pos)
                forward, right = env.dir_vec, env.right_vec
                for offset in range(-3, 4):
                    wall = start + 2 * forward + offset * right
                    env.grid.set(*wall, Wall())
                wall = tuple(int(v) for v in start + 2 * forward)
                behind = tuple(int(v) for v in start + 3 * forward)
                opaque = visible_cells(env)
                self.assertIn(wall, opaque)
                self.assertNotIn(behind, opaque)
                env.see_through_walls = True
                transparent = visible_cells(env)
                self.assertIn(behind, transparent)
                self.assertLess(opaque, transparent)
                env.see_through_walls = False
                image = pixels(env)
                env.grid.set(*behind, Floor("red"))
                np.testing.assert_array_equal(image, pixels(env))
                self.assertEqual(visible_cells(env), opaque)

    def test_bfs_four_rooms_executes_outbound_and_return_without_mutation(self):
        for seed in (0, 17, 99):
            env = self.new_env(seed)
            start = tuple(env.agent_pos)
            initial = snapshot(env)
            for target in ((1, 1), (17, 1), (1, 17), (17, 17)):
                with self.subTest(seed=seed, target=target):
                    restore(env, initial)
                    route = shortest_actions(env, target)
                    self.assertEqual(snapshot(env), initial)
                    self.execute(env, route)
                    self.assertEqual(tuple(env.agent_pos), target)
                    self.execute(env, shortest_actions(env, start))
                    self.assertEqual(tuple(env.agent_pos), start)

    def test_bfs_minimum_action_counts_all_orientations(self):
        env = self.open_env()
        cases = ((0, 0, 0), (2, 0, 2), (-2, 0, 4), (0, 2, 3),
                 (0, -2, 3), (2, 2, 5), (2, -2, 5), (-2, 2, 6), (-2, -2, 6))
        for direction in range(4):
            for forward_offset, right_offset, expected_length in cases:
                with self.subTest(direction=direction, offsets=(forward_offset, right_offset)):
                    env.agent_pos = (7, 7)
                    env.agent_dir = direction
                    target = np.asarray(env.agent_pos) + forward_offset * env.dir_vec + right_offset * env.right_vec
                    route = shortest_actions(env, tuple(target))
                    self.assertEqual(len(route), expected_length)
                    self.execute(env, route)
                    self.assertEqual(tuple(env.agent_pos), tuple(target))

    def test_bfs_blocked_outside_unreachable_and_open_doors(self):
        env = self.open_env()
        for target in ((0, 0), (-1, 7), (15, 7)):
            self.assertIsNone(shortest_actions(env, target))
        env.grid.vert_wall(8, 1, 13)
        self.assertIsNone(shortest_actions(env, (9, 7)))
        env.grid.set(8, 7, Door("yellow"))
        self.assertIsNone(shortest_actions(env, (9, 7)))
        env.grid.get(8, 7).is_open = True
        self.assertEqual(shortest_actions(env, (9, 7)), [2, 2])
        self.execute(env, [2, 2])
        self.assertEqual(tuple(env.agent_pos), (9, 7))

    def test_relative_direction_all_labels_in_four_frames(self):
        env = self.open_env()
        labels = {
            (0, 0): "here", (2, 0): "front", (-2, 0): "back",
            (0, -2): "left", (0, 2): "right", (2, -1): "front_left",
            (1, 2): "front_right", (-2, -1): "back_left", (-1, 2): "back_right",
        }
        for direction in range(4):
            env.agent_dir = direction
            for (forward, right), expected in labels.items():
                target = np.asarray(env.agent_pos) + forward * env.dir_vec + right * env.right_vec
                self.assertEqual(relative_direction(env, tuple(target)), expected)

    def test_local_map_four_initial_frames_and_fixed_origin(self):
        env = self.open_env()
        # Independent explicit bases, not env.dir_vec or the implementation.
        frames = (((1, 0), (0, 1)), ((0, 1), (-1, 0)),
                  ((-1, 0), (0, -1)), ((0, -1), (1, 0)))
        start = (7, 7)
        for direction, (forward, right) in enumerate(frames):
            env.grid = Grid(15, 15)
            env.grid.wall_rect(0, 0, 15, 15)
            known = {(4, 4): "F", (3, 4): "W", (4, 5): "F",
                     (6, 2): "W", (0, 8): "W", (8, 0): "F"}
            seen = set()
            expected = [list("U" * 9) for _ in range(9)]
            for (row, column), symbol in known.items():
                point = (start[0] + (4 - row) * forward[0] + (column - 4) * right[0],
                         start[1] + (4 - row) * forward[1] + (column - 4) * right[1])
                seen.add(point)
                if symbol == "W":
                    env.grid.set(*point, Wall())
                expected[row][column] = symbol
            env.agent_pos, env.agent_dir = (10, 10), (direction + 2) % 4
            before = snapshot(env)
            actual = local_map(env, start, direction, seen)
            self.assertEqual(actual, ["".join(row) for row in expected])
            self.assertEqual(snapshot(env), before)
            self.assertEqual(local_map(env, start, direction, set()), ["U" * 9] * 9)
        with self.assertRaises(ValueError):
            local_map(env, start, 4, set())

    def test_local_map_outside_is_unknown_even_if_seen(self):
        env = self.open_env(9)
        start = (1, 1)
        seen = {(x, y) for x in range(-8, 17) for y in range(-8, 17)}
        for direction in range(4):
            forward = DIR_TO_VEC[direction]
            right = np.array((-forward[1], forward[0]))
            actual = local_map(env, start, direction, seen)
            for row in range(9):
                for column in range(9):
                    x, y = np.asarray(start) + (4 - row) * forward + (column - 4) * right
                    expected = "U" if not (0 <= x < 9 and 0 <= y < 9) else "W" if x in (0, 8) or y in (0, 8) else "F"
                    self.assertEqual(actual[row][column], expected)


class ScoringTests(unittest.TestCase):
    truth = ["WWWFFFUUU"] * 9
    metric_names = ("visible_accuracy", "wall_accuracy", "free_accuracy",
                    "answer_coverage", "unseen_assertion_rate")

    def test_perfect(self):
        self.assertEqual(score_map(self.truth.copy(), self.truth), {
            "format_valid": True, "visible_accuracy": 1.0,
            "wall_accuracy": 1.0, "free_accuracy": 1.0,
            "answer_coverage": 1.0, "unseen_assertion_rate": 0.0,
        })

    def test_wrong(self):
        result = score_map(["FFFWWWUUU"] * 9, self.truth)
        self.assertTrue(result["format_valid"])
        for name in ("visible_accuracy", "wall_accuracy", "free_accuracy"):
            self.assertEqual(result[name], 0.0)
        self.assertEqual(result["answer_coverage"], 1.0)
        self.assertEqual(result["unseen_assertion_rate"], 0.0)

    def test_unknown_abstentions(self):
        result = score_map(["U" * 9] * 9, self.truth)
        self.assertTrue(result["format_valid"])
        for name in self.metric_names:
            self.assertEqual(result[name], 0.0)

    def test_partial_answers_and_unseen_assertions(self):
        result = score_map(["WUUFUFWUU"] * 9, self.truth)
        self.assertAlmostEqual(result["visible_accuracy"], 3 / 6)
        self.assertAlmostEqual(result["wall_accuracy"], 1 / 3)
        self.assertAlmostEqual(result["free_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["answer_coverage"], 3 / 6)
        self.assertAlmostEqual(result["unseen_assertion_rate"], 1 / 3)
        # Hallucinations do not increase answer coverage on visible cells.
        result = score_map(["UUUUUUWWW"] * 9, self.truth)
        self.assertEqual(result["answer_coverage"], 0.0)
        self.assertEqual(result["unseen_assertion_rate"], 1.0)

    def test_invalid_predictions_not_coerced(self):
        invalid = (
            None, {}, 1, "\n".join(self.truth), json.dumps(self.truth),
            tuple(self.truth), [list(row) for row in self.truth],
            self.truth[:8], self.truth + [self.truth[0]],
            ["W" * 8] * 9, ["W" * 10] * 9, ["w" * 9] * 9,
            [" " + "W" * 8] * 9, ["W" * 8 + "\n"] * 9,
            ["W" * 8 + "X"] * 9, [None] * 9,
        )
        for prediction in invalid:
            with self.subTest(prediction=prediction):
                result = score_map(prediction, self.truth)
                self.assertIs(result["format_valid"], False)
                for name in self.metric_names:
                    self.assertIsNone(result[name])
                json.dumps(result, allow_nan=False)

    def test_invalid_truth_is_a_programming_error(self):
        for truth in (None, ["U" * 9] * 8, ["X" * 9] * 9):
            with self.assertRaises(ValueError):
                score_map(self.truth, truth)

    def test_zero_denominators_are_none(self):
        result = score_map(["U" * 9] * 9, ["U" * 9] * 9)
        for name in self.metric_names[:-1]:
            self.assertIsNone(result[name])
        self.assertEqual(result["unseen_assertion_rate"], 0.0)
        self.assertEqual(score_map(["W" * 9] * 9, ["U" * 9] * 9)["unseen_assertion_rate"], 1.0)
        for symbol, absent_class in (("F", "wall_accuracy"), ("W", "free_accuracy")):
            result = score_map([symbol * 9] * 9, [symbol * 9] * 9)
            self.assertIsNone(result[absent_class])
            self.assertIsNone(result["unseen_assertion_rate"])
            self.assertEqual(result["visible_accuracy"], 1.0)
            self.assertEqual(result["answer_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
