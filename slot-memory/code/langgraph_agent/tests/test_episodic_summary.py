import asyncio
import json
from pathlib import Path

from langgraph_agent.episodic_summary import adapters
from langgraph_agent.episodic_summary.contracts import Observation, Receipt, Trace
from langgraph_agent.episodic_summary.writer import Settings, SummaryWriter
from langgraph_agent.inference import Generation


def patch(*facts):
    return {"entities": [], "facts": list(facts), "uncertainties": [], "attention": []}


def fact(predicate, value, step):
    return {"subject": "door", "predicate": predicate, "value": value, "evidence": [f"obs:{step}"]}


def trace(image=None):
    return Trace(episode_id="demo", domain="minigrid", goal="Reach the tile.",
                 observations=[Observation(index=i, text=f"View {i}", image=image) for i in range(4)],
                 actions=[Receipt(action="forward"), Receipt(action="right"), Receipt(action="toggle")])


def test_causal_sparse_writes_and_reinspection():
    requests = []

    async def mock(messages, schema):
        content = messages[-1]["content"]
        inputs = json.loads(content[0]["text"])
        step = inputs["target_step"]
        requests.append(inputs)
        assert all(int(o["id"].split(":")[1]) <= step for o in inputs["observations"])
        observations = [p for p in content if p["type"] == "image_url"]
        assert len(observations) <= 2
        output = patch(fact("is_open", step == 3, step))
        if step == 0:
            output["entities"] = [{"ref": "door", "kind": "door", "label": "door",
                                   "evidence": ["obs:0"]}]
        return Generation(json.dumps(output))

    writer = SummaryWriter(mock, Settings(interval=2, max_frames=2), lambda p: "data:image/png;base64,FAKE")
    result = asyncio.run(writer.run(trace(Path("/fake.png")), focus="Does the door status differ?",
                                    extra_evidence=[0]))
    assert [w["end"] for w in result["writes"]] == [0, 2, 3]
    assert requests[-1]["observations"][0]["id"] == "obs:0"
    assert requests[-1]["observations"][0]["image"]
    assert len(result["slot_segments"]) == 1
    assert result["slot_segments"][0]["actions"] == ["toggle"]
    assert "is_open" not in result["slot_states"][0]
    assert result["slot_states"][0] == result["slot_states"][2]


def test_invalid_patch_retries_then_preserves_memory():
    calls = 0

    async def mock(messages, schema):
        nonlocal calls
        calls += 1
        inputs = json.loads(messages[-1]["content"][0]["text"])
        step = inputs["target_step"]
        if step == 0:
            output = patch(fact("open", False, 0))
            output["entities"] = [{"ref": "door", "kind": "door", "label": "door",
                                   "evidence": ["obs:0"]}]
        elif step == 1:
            return Generation('{"facts":[],"facts":[]}')
        else:
            output = patch()
        return Generation(json.dumps(output))

    writer = SummaryWriter(mock, Settings(interval=1))
    result = asyncio.run(writer.run(trace()))
    assert calls == 5
    assert not result["writes"][1]["committed"]
    assert "duplicate" in result["writes"][1]["error"]
    assert 1 not in result["slot_states"]
    assert result["slot_states"][0] == result["slot_states"][2]
    assert [segment["start"] for segment in result["slot_segments"]] == [2]


def test_archive_adapters_exclude_private_fields(tmp_path):
    def save(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))

    world = tmp_path / "sw"
    save(world / "manifest.json", {"episode": {"environment": "scienceworld", "episode_id": "sw"}})
    save(world / "observations/000000.json", {"public": {"text": "room", "task": "Find a cup",
         "admissible": ["look"]}, "audit": {"hidden": "SECRET"}})
    save(world / "observations/000001.json", {"public": {"text": "cup"}, "audit": {"hidden": "SECRET"}})
    save(world / "transitions/000000.json", {"index": 0, "action": "look", "terminated": True,
         "truncated": False, "audit": {"hidden": "SECRET"}})
    save(world / "result.json", {})
    sw = adapters.scienceworld(world)
    assert sw.observations[0].text == "room"
    assert sw.actions[0].action == "look"
    assert "SECRET" not in sw.model_dump_json()

    grid_path = tmp_path / "env_000.jsonl"
    (tmp_path / "frame.png").touch()
    save(grid_path, {"env": 0, "episode": 2, "step": 0, "obs_ref": "frame.png", "action": "toggle",
                     "done": True, "feedback": "blocked", "x": 99,
                     "local_context": {"front": "door", "inventory": None, "hidden": "SECRET"}})
    rgb = adapters.minigrid(grid_path, 2, goal="Reach the tile")
    assisted = adapters.minigrid(grid_path, 2, goal="Reach the tile", view="assisted")
    assert not rgb.observations[0].text and not rgb.actions[0].feedback
    assert assisted.actions[0].feedback == "blocked"
    assert "SECRET" not in assisted.model_dump_json() and '"x"' not in assisted.model_dump_json()

    seen = []

    async def mock(messages, schema):
        seen.append(json.loads(messages[-1]["content"][0]["text"]))
        return Generation(json.dumps(patch()))

    runner = SummaryWriter(mock)
    assert len(asyncio.run(runner.run(sw))["writes"]) == 2
    assert seen[-1]["actions"] == [{"id": "action:0", "action": "look", "feedback": ""}]
    assert "SECRET" not in str(seen)

    result = asyncio.run(SummaryWriter(mock, encode_image=lambda p: "data:image/png;base64,FAKE").run(rgb))
    assert result["source_trace"]["actions"][0]["done"]
    assert not result["slot_segments"]
