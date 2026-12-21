"""Node navigation acceptance: topology, real room moves, and reachable goals."""
import math

import numpy as np
import pytest

from vlm_miniworld_lora_ppo.junction_env import (
    junction_config, landmark_records, next_cell, node_kind, straight_route)
from vlm_miniworld_lora_ppo.maze import MazeGeometry, heading_error, wrap_angle
from vlm_miniworld_lora_ppo.nav_prompts import action_semantics


def test_node_identity_and_stop_topology():
    geom = MazeGeometry(junction_config())
    marks = landmark_records(geom)
    assert len(marks) == len({(m["color"], m["shape"]) for m in marks.values()})
    assert all(c in marks for c in geom.cells if len(geom.adjacency[c]) >= 3)
    assert all(m["color"] != "red" for m in marks.values())
    for start in geom.cells:
        for heading in (0, math.pi/2, math.pi, -math.pi/2):
            route = straight_route(geom, start, heading, (-1, -1))
            if not route:
                continue
            assert node_kind(geom, route[-1]) != "corridor"
            assert all(node_kind(geom, c) == "corridor" for c in route[:-1])
            for a,b in zip([start]+route, route):
                assert b in geom.adjacency[a]
            # A target in an otherwise skipped straight room must stop early.
            assert straight_route(geom, start, heading, route[0]) == [route[0]]
    text=action_semantics(90, 3.25, "junction", room_step=True)
    assert "90 degrees" in text and "3.25 adjacent room centres" in text
    assert "moves exactly one room ahead" in text and "stays in place" in text


def test_room_step_moves_exactly_one_room_or_blocks():
    pytest.importorskip("miniworld")
    from vlm_miniworld_lora_ppo.env import make_env
    env=make_env(junction_config())
    try:
        env.reset()
        geom=env.geometry
        pitch=env.cfg.pitch
        # Remove the target from the route so every room move is judged only by
        # doorway geometry.
        env.box.pos=np.array([1e6,0.,1e6])
        env._placement["goal"]=(-1,-1)
        moved=blocked=0
        for cell in geom.cells:
            center=geom.cell_center(cell)
            for heading in np.arange(4)*math.pi/2:
                env.agent.pos=np.array([center[0],0.,center[1]])
                env.agent.dir=heading
                env.area_tracker.reset(env.agent.pos)
                count=env.step_count
                target=next_cell(cell, heading)
                _,_,terminated,truncated,info=env.step(2)
                assert env.step_count == count+1
                assert not terminated and not truncated
                if target in geom.adjacency[cell]:
                    dest=geom.cell_center(target)
                    np.testing.assert_allclose(env.agent_xy,np.array(dest),atol=1e-7)
                    assert info["distance_m"] == pytest.approx(pitch)
                    assert info["physical_steps"] == 26
                    assert info["stop_reason"] == "moved"
                    assert info["crossed_cells"] == [target]
                    moved+=1
                else:
                    np.testing.assert_allclose(
                        env.agent_xy,np.array(center),atol=1e-7)
                    assert info["distance_m"] == 0.
                    assert info["physical_steps"] == 0
                    assert info["stop_reason"] == "blocked"
                    assert info["crossed_cells"] == []
                    blocked+=1
                assert not env.intersect(env.agent,env.agent.pos,env.agent.radius)
                np.testing.assert_allclose(env.agent_xy,np.array(
                    geom.cell_center(geom.nearest_cell(env.agent.pos))),atol=1e-7)
                env.step(0)
                assert wrap_angle(env.agent.dir-heading) == pytest.approx(math.pi/2)
                env.step(1)
                assert wrap_angle(env.agent.dir-heading) == pytest.approx(0)
                np.testing.assert_allclose(env.agent_xy,np.array(
                    geom.cell_center(geom.nearest_cell(env.agent.pos))),atol=1e-7)
        assert moved > 0 and blocked > 0
    finally:
        env.close()


def test_real_shortest_paths_reach_goal():
    pytest.importorskip("miniworld")
    from vlm_miniworld_lora_ppo.env import make_env
    env=make_env(junction_config())
    solved=0
    try:
        for start,goal in [((0,0),(7,7)),((7,7),(0,0)),((2,2),(6,6)),((4,1),(1,6))]:
            try:
                env.reset(options={"start":start,"goal":goal,"heading":0.})
            except ValueError:
                continue
            done=False
            path=env.geometry.bfs_path(start,goal)
            for a,b in zip(path,path[1:]):
                desired=heading_error(0,env.geometry.cell_center(a),env.geometry.cell_center(b))
                turns=round(wrap_angle(desired-env.agent.dir)/math.radians(env.cfg.turn_step_deg))
                for _ in range(abs(turns)):
                    env.step(0 if turns>0 else 1)
                assert wrap_angle(env.agent.dir-desired) == pytest.approx(0.,abs=1e-9)
                _,_,done,truncated,info=env.step(2)
                assert info["crossed_cells"] == [b]
                assert not truncated
                if done:
                    # Success triggers on proximity to the box inside the goal
                    # room, so the terminal step may stop short of the centre.
                    assert info["stop_reason"] == "goal"
                    assert 0. < info["distance_m"] <= env.cfg.pitch
                    break
                assert info["stop_reason"] == "moved"
                assert info["distance_m"] == pytest.approx(env.cfg.pitch)
            assert done and env.geometry.room_of(env.agent.pos) == goal
            assert info["stop_reason"] == "goal" and env.reward_goal == 1.
            solved+=1
            with pytest.raises(RuntimeError):
                env.step(2)

        assert solved >= 3
    finally:
        env.close()


def test_local_landmark_visible_and_repeatable_in_all_headings():
    pytest.importorskip("miniworld")
    from vlm_miniworld_lora_ppo.env import make_env
    env = make_env(junction_config())
    try:
        env.reset()
        assert env.agent.cam_dir[1] < 0
        for cell, marker in env.landmarks.items():
            x, z = env.geometry.cell_center(cell)
            env.agent.pos = np.array([x, 0., z])
            color = np.rint(np.asarray(marker["rgb"]) * 255).astype(int)
            for heading in (0, math.pi/2, math.pi, -math.pi/2):
                env.agent.dir = heading
                first = env.render_obs()
                # At the node center the bottom of the view must contain the
                # current floor color and its white glyph, including open exits.
                local = first[-48:].astype(int)
                assert np.sum(np.max(np.abs(local-color), axis=2) <= 3) > 200
                assert np.sum(np.min(local, axis=2) >= 250) > 12
                env.agent.dir += math.pi/2
                env.render_obs()
                env.agent.dir = heading
                np.testing.assert_array_equal(first, env.render_obs())
    finally:
        env.close()
