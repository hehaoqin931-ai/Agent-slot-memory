"""Exercise the production launcher branch against a local OpenAI-compatible server."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from textwrap import dedent

import pytest

from crafter_agent.scripts.primus_v3_preflight import validate_arms


SERVER = """\
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument("--served-model-name")
parser.add_argument("--port", type=int)
args, _ = parser.parse_known_args()

assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"


class Handler(BaseHTTPRequestHandler):
    def send_json(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        assert self.path == "/v1/models"
        self.send_json({"data": [{"id": args.served_model_name}]})

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert request["model"] == args.served_model_name
        thinking = request["chat_template_kwargs"]["enable_thinking"]
        messages = request["messages"]
        schema = request.get("structured_outputs", {}).get("json")
        if schema:
            images = [part for msg in messages if isinstance(msg["content"], list)
                      for part in msg["content"] if part["type"] == "image_url"]
            assert len(images) == 4
            if thinking:
                assert request["thinking_token_budget"] + 256 <= request["max_tokens"]
            else:
                assert "thinking_token_budget" not in request
        if schema and "view_context" in schema.get("properties", {}):
            result = {"view_context": "tree clearing", "agent_state": ["health: 9"],
                      "world_facts": ["north: tree"], "last_delta": ""}
        elif schema and "oneOf" in schema:
            assert set(schema) == {"oneOf"}
            calls = []
            for branch in schema["oneOf"]:
                assert set(branch["required"]) == {"thought", "call", "args"}
                calls.append(branch["properties"]["call"]["const"])
            tools_used = sum(msg["role"] == "assistant" for msg in messages)
            call = calls[0] if len(calls) == 1 else ("memory_search", "memory_rollout", "act")[min(tools_used, 2)]
            options = {"memory_search": {"query": "water"}, "memory_rollout": {"sequences": [["noop"]]},
                       "act": {"action_name": "noop", "rationale": "checked"}}
            result = {"thought": "", "call": call, "args": options[call]}
        elif schema:
            result = {"action_name": "noop", "rationale": "checking"}
        elif "mem0_extract" in messages[-1]["content"]:
            assert thinking is False
            result = {"facts": [{"text": "Tree is north.", "category": "event", "scope": "episodic"}]}
        else:
            assert "mem0_crud" in messages[-1]["content"]
            result = {"operations": [{"op": "ADD", "text": "Tree is north."}]}
        self.send_json({"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(result), "reasoning": "stub" if thinking else None}}], "usage": None})


ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
"""


TIMEOUT = """\
import subprocess
import sys

assert sys.argv[1] == "--kill-after=10s"
try:
    sys.exit(subprocess.run(sys.argv[3:], timeout=int(sys.argv[2])).returncode)
except subprocess.TimeoutExpired:
    sys.exit(124)
"""


def _executable(path, text):
    path.write_text(text, encoding="utf-8")
    path.chmod(0o700)


def test_offline_launcher_runs_real_client_paths_and_validates_artifacts(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    root = Path(__file__).resolve().parents[2]
    bin_path = tmp_path / "bin"
    bin_path.mkdir()
    _executable(bin_path / "vllm", "#!" + sys.executable + "\n" + dedent(SERVER))
    _executable(bin_path / "timeout", "#!" + sys.executable + "\n" + dedent(TIMEOUT))
    _executable(bin_path / "nvidia-smi", "#!/bin/sh\nexit 0\n")
    # A usable local tokenizer and mount manifest, with no downloadable asset.
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"bert"}')
    tok = Tokenizer(WordLevel({"[UNK]": 0, "water": 1}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(model)
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    env = {**os.environ, "PATH": os.pathsep.join((str(bin_path), str(Path(sys.executable).parent), os.environ["PATH"])),
           "PRIMUS_SAVE_CHECKPOINT_DIR": str(tmp_path / "save"), "CA_RUN_STAMP": "fixture",
           "CA_MODEL_PATH": str(model), "CA_PORT": str(port), "CA_INSTALL_DEPS": "0",
           "CA_LOCAL_MOCK": "0", "CA_STEPS": "3", "CA_EPISODES": "2", "CA_SEEDS": "100 101",
           "CA_WORKERS": "2", "CA_WAIT_ITERS": "6", "CA_PREFLIGHT_TIMEOUT_S": "45", "CA_ARM_TIMEOUT_S": "40"}
    env.pop("SUMMARY_VLM_BASE_URL", None)
    env.pop("SUMMARY_VLM_MODEL", None)
    env.pop("CA_ARMS", None)
    env.pop("CA_TIMEOUT_COMMAND", None)
    result = subprocess.run(["bash", str(root / "crafter_agent/launch_unified_v3_primus.sh")],
                            cwd=root, env=env, capture_output=True, text=True, timeout=140)
    assert result.returncode == 0, result.stdout + result.stderr
    run = tmp_path / "save/crafter_unified_v3/fixture"
    probes = json.loads((run / "requests.json").read_text())
    assert {"react_tool_memory_search", "react_tool_memory_rollout"} <= probes.keys()
    assert all(item["parse_failures"] == 0 for item in probes.values())
    report = json.loads((run / "validation_summary.json").read_text())
    assert report["errors"] == [] and len(report["arms"]) == 6
    assert report["arms"]["mem0_auto"]["writer_requests"] > 0
    assert all(row["summary_parse_error_rate"] == row["actor_parse_error_rate"] == 0
               for row in report["arms"].values())

    # Fail a single arm and corrupt an independent receipt. Both must be
    # reported while completed, unaffected arms are still inspected.
    (run / "arms/slot_auto.exit").write_text("124\n")
    data = run / "arms/none_auto/seed-100/episode-00/audit.json"
    audit = json.loads(data.read_text())
    audit[1]["step_id"] = 55
    data.write_text(json.dumps(audit))
    with pytest.raises(SystemExit):
        validate_arms(run, list(report["arms"]), real=True)
    faulty = json.loads((run / "validation_summary.json").read_text())
    assert len(faulty["arms"]) == 4
    assert any("slot_auto" in error and "124" in error for error in faulty["errors"])
    assert any("none_auto" in error and "address mismatch" in error for error in faulty["errors"])
