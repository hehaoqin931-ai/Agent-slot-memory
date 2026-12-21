"""Run the planned Crafter agent from the repository root."""
import argparse
import asyncio
import json
import os
from pathlib import Path

from .src.agent.config import Experiment, load_yaml, mode_from_config, openai_receipt_writer
from .src.agent.orchestrator import AgentOrchestrator
from .src.core.schemas import InvocationMode
from .src.memory.factory import make_memory
from .src.vlm.client import MockTransport, Reply, VLMClient

BASE = Path(__file__).parent / "configs" / "base.yaml"


def mock_policy(mode):
    def respond(request):
        index = 0
        last = request["messages"][1]["content"]
        text = last[0]["text"] if isinstance(last, list) else last
        import re
        match = re.search(r"(?:Step: |Step=)(\d+)", text)
        if match:
            index = int(match.group(1))
        action = ["move_left", "move_up", "move_right", "do", "move_down"][index % 5]
        full = dict(memory_check="Checked the evidence", precondition_check="Observed public state",
                    current_subgoal="Explore", reasoning="Test the nearby area.", action_name=action)
        if mode.compact:
            payload = {"action_name": action}
            if mode.nonthinking_output_style == "grounded_compact":
                payload.update(mem_ref="none", subgoal="Explore")
            return json.dumps(payload)
        if mode.mode != InvocationMode.REACT_TOOL_CALL:
            return json.dumps(full)
        first = len(request["messages"]) == 2
        name = "slot_query_outcomes" if first else "submit_env_action"
        args = {"candidate_actions": [action, "do"]} if first and action != "do" else (
            {"candidate_actions": ["do"]} if first else full)
        if mode.react_protocol == "native_tools":
            if request["tool_choice"] != "required":
                name, args = "submit_env_action", full
            return Reply(tool_calls=[dict(id="mock", type="function",
                                          function=dict(name=name, arguments=json.dumps(args)))])
        envelope = {"thought": "Check recorded outcomes.", "decision_type": "env_action",
                    "tool_call": None, "env_action": full}
        if first and mode.total_tool_budget_tokens > 80:
            envelope.update(decision_type="tool_call", tool_call={"name": name, "arguments": args}, env_action=None)
        return json.dumps(envelope)

    return MockTransport(respond)


async def run_config(cfg, *, mock=False):
    experiment = Experiment.model_validate(cfg["experiment"])
    mode = mode_from_config(cfg)
    vconfig, mconfig = cfg["vlm"], cfg["memory"]
    if mode.mode == InvocationMode.REACT_TOOL_CALL and mconfig["backend"] != "slot_memory":
        raise ValueError("ReAct requires the SlotMemoryBackend")
    if mode.mode == InvocationMode.REACT_TOOL_CALL and not mconfig.get("enable_recall", True):
        raise ValueError("ReAct requires memory recall")
    model = os.path.expandvars(vconfig["model"])
    if mock:
        transport = mock_policy(mode)
        embedding = "lexical-hash-v1"
    else:
        url = os.path.expandvars(vconfig["base_url"])
        if "${" in url or "${" in model:
            raise ValueError("Resolve VLM_BASE_URL and VLM_MODEL or provide vlm.base_url and vlm.model")
        transport = VLMClient(model, url, backend=vconfig.get("backend", "openai"))
        embedding = mconfig.get("embedding_name", "all-MiniLM-L6-v2")
        vconfig = {**vconfig, "model": model}
    receipt_writer = (openai_receipt_writer(vconfig) if not mock and mconfig["backend"] in
                      {"mem0", "memorybank", "reflexion"} else None)
    try:
        memory = make_memory(mconfig["backend"], mode, embedding_name=embedding, writer=receipt_writer,
                             slot_config=cfg.get("slot_memory"), maintenance=mconfig.get("enable_maintenance", True),
                             unverified_semantic_ablation=mconfig.get("unverified_semantic_ablation", False))
        return await AgentOrchestrator(memory, mode, transport, output=experiment.output_dir,
            max_steps=experiment.max_steps_per_episode, cross_episode=experiment.cross_episode_memory,
            recall=mconfig.get("enable_recall", True), model_info={
                "model": "scripted-mock" if mock else model,
                "backend": "mock" if mock else vconfig.get("backend", "openai"),
                "embedding_name": embedding,
                "slot_memory": memory.cfg.model_dump() if hasattr(memory, "cfg") else None,
            }).run(experiment.seeds)
    finally:
        await transport.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    cfg = load_yaml([BASE, *args.config])
    if args.output is not None:
        cfg["experiment"]["output_dir"] = args.output
    if args.steps is not None:
        cfg["experiment"]["max_steps_per_episode"] = args.steps
    if args.seeds is not None:
        cfg["experiment"]["seeds"] = args.seeds
    result = asyncio.run(run_config(cfg, mock=args.mock))
    print(json.dumps({"episodes": len(result["episodes"]), "crafter_score": result["crafter_score"]}))


if __name__ == "__main__":
    main()
