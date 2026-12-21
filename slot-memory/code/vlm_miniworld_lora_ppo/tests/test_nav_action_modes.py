"""Model-free tests for the two lightweight actor interfaces.

``json_line`` asks for one single-line ``{"action": ...}`` object and parses it;
``logit`` appends a prefill and scores the next-token logits of the three legal
action tokens. Both run with the reasoning region off.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vlm_miniworld_lora_ppo.env as env_module
import vlm_miniworld_lora_ppo.run_nav_baseline as runner
from vlm_miniworld_lora_ppo.config import load_config
from vlm_miniworld_lora_ppo.maze import MazeGeometry
from vlm_miniworld_lora_ppo.nav_agent import NavAgent, parse_actor_reply
from vlm_miniworld_lora_ppo.nav_history import History
from vlm_miniworld_lora_ppo.nav_memory import NavMemoryConfig
from vlm_miniworld_lora_ppo.nav_prompts import (ACTION_PREFILL,
                                               ACTOR_SYSTEM_ACTION_JSON,
                                               ACTOR_SYSTEM_ACTION_ONLY,
                                               build_actor_messages,
                                               prompt_version_for,
                                               render_system)
from vlm_miniworld_lora_ppo.vlm_backend import (ScoreResult, VLLMVLM,
                                                resolve_action_candidates)

CFG = NavMemoryConfig()


def _frame(value: int = 0) -> np.ndarray:
    return np.full((8, 8, 3), value, np.uint8)


def _history(length: int = 4) -> History:
    history = History()
    history.start(_frame(0))
    for index in range(length - 1):
        history.append("FORWARD" if index % 3 else "LEFT", _frame(index + 1))
    return history


def _requests(length: int = 4):
    return [{"window": _history(length).window(4), "memory": None}]


def _text(messages) -> str:
    return " ".join(item.get("text", "") for item in messages[1]["content"]
                    if item.get("type") == "text")


# -- prompts ---------------------------------------------------------------
def test_logit_prompt_drops_the_schema_and_keeps_frames():
    messages, images = build_actor_messages(_history().window(4), None,
                                            actor_mode="logit")
    assert messages[0]["content"] == render_system(ACTOR_SYSTEM_ACTION_ONLY)
    content = _text(messages)
    assert "output_schema" not in content
    assert "JSON" not in content
    assert "frame 3" in content
    assert len(images) == 4


def test_json_line_prompt_asks_for_one_line_and_no_extra_fields():
    messages, _ = build_actor_messages(_history().window(4), None,
                                       actor_mode="json_line")
    assert messages[0]["content"] == render_system(ACTOR_SYSTEM_ACTION_JSON)
    assert "single line" in messages[0]["content"]
    content = _text(messages)
    assert "output_schema" not in content
    assert "observation" not in content


def test_light_modes_reject_thinking_and_decomposed_prompts():
    window = _history().window(4)
    with pytest.raises(ValueError):
        build_actor_messages(window, None, thinking=True, actor_mode="logit")
    with pytest.raises(ValueError):
        build_actor_messages(window, None, decision_prompt="decomposed",
                             actor_mode="json_line")


def test_prompt_versions_are_distinct_per_mode():
    versions = {prompt_version_for("original", "json"),
                prompt_version_for("original", "json_line"),
                prompt_version_for("original", "logit")}
    assert len(versions) == 3


# -- single-line parsing ---------------------------------------------------
def test_single_line_json_parses_cleanly():
    _, action, name, problems, *_ = parse_actor_reply('{"action": "LEFT"}',
                                                      single_line=True)
    assert action == 0 and name == "LEFT" and problems == []


def test_multi_line_json_is_flagged_but_still_parsed():
    _, action, name, problems, *_ = parse_actor_reply('{\n  "action": "RIGHT"\n}',
                                                      single_line=True)
    assert action == 1
    assert any("single line" in problem for problem in problems)


def test_extra_fields_are_rejected_in_single_line_mode():
    _, action, name, problems, *_ = parse_actor_reply(
        '{"action": "FORWARD", "note": "because"}', single_line=True)
    assert action == 2
    assert any("unexpected fields" in problem for problem in problems)


# -- candidate resolution --------------------------------------------------
class _ToyTokenizer:
    """Mimics Qwen3.5: ' FORWARD' is one token, bare 'FORWARD' is two."""

    _SINGLE = {" LEFT": 11, " RIGHT": 12, " FORWARD": 13,
               "LEFT": 21699, "RIGHT": 11239}
    _DECODE = {11: " LEFT", 12: " RIGHT", 13: " FORWARD", 21699: "LEFT",
               11239: "RIGHT", 29889: "FOR", 27251: "WARD"}

    def __call__(self, text, add_special_tokens=False):
        for suffix, token_id in self._SINGLE.items():
            if text.endswith(suffix):
                return {"input_ids": [1, token_id]}
        if text.endswith("FORWARD"):
            return {"input_ids": [1, 29889, 27251]}
        return {"input_ids": [1]}

    def decode(self, ids):
        return self._DECODE[int(ids[0])]


def test_candidates_prefer_a_single_space_prefixed_token():
    resolved = resolve_action_candidates(_ToyTokenizer(), "P",
                                         actions=("LEFT", "RIGHT", "FORWARD"))
    assert resolved["LEFT"] == {"text": " LEFT", "token_id": 11}
    assert resolved["FORWARD"] == {"text": " FORWARD", "token_id": 13}


def test_candidates_must_be_single_tokens():
    with pytest.raises(ValueError):
        resolve_action_candidates(_ToyTokenizer(), "P", actions=("STOP",))


# -- agent: json_line ------------------------------------------------------
@dataclass
class _Reply:
    text: str
    prompt_tokens: int = 5
    output_tokens: int = 3
    seconds: float = 0.0


class _TextBackend:
    def __init__(self, replies):
        self.replies = list(replies)
        self.budgets = []

    def count_tokens(self, text):
        return max(1, len(text) // 4)

    def generate_batch(self, batch, max_new_tokens, enable_thinking=False):
        self.budgets.append(max_new_tokens)
        return [_Reply(self.replies.pop(0)) for _ in batch]


def test_json_line_agent_executes_the_parsed_action():
    backend = _TextBackend(['{"action": "RIGHT"}'])
    agent = NavAgent(backend, CFG, actor_mode="json_line")
    decision = agent.act_batch(_requests())[0]
    assert decision.action_name == "RIGHT" and not decision.invalid
    assert not decision.repaired


def test_json_line_agent_repairs_once_then_accepts():
    backend = _TextBackend(['{\n"action": "LEFT"\n}', '{"action": "FORWARD"}'])
    agent = NavAgent(backend, CFG, actor_mode="json_line")
    decision = agent.act_batch(_requests())[0]
    assert decision.action_name == "FORWARD" and decision.repaired


def test_json_line_truncation_falls_back_without_repair():
    backend = _TextBackend([])
    agent = NavAgent(backend, CFG, actor_mode="json_line")
    calls = {"n": 0}

    def generate(batch, max_new_tokens, enable_thinking=False):
        calls["n"] += 1
        return [_Reply('{\n"action": "LEFT"\n}', output_tokens=160)]

    backend.generate_batch = generate
    decision = agent.act_batch(_requests())[0]
    assert decision.fallback and decision.action_name == "FORWARD"
    assert calls["n"] == 1


# -- agent: logit ----------------------------------------------------------
class _ScoreBackend:
    def __init__(self, probs=None):
        self.probs = probs or {"LEFT": 0.2, "RIGHT": 0.6, "FORWARD": 0.2}
        self.batches = []
        self.generate_calls = 0

    def count_tokens(self, text):
        return 1

    def action_candidates(self, actions=("LEFT", "RIGHT", "FORWARD"),
                          prefill=ACTION_PREFILL):
        return {name: {"text": " " + name, "token_id": 10 + index}
                for index, name in enumerate(actions)}

    def score_batch(self, batch, candidates, prefill=ACTION_PREFILL):
        self.batches.append((batch, candidates, prefill))
        choice = max(self.probs, key=self.probs.get)
        return [ScoreResult(choice=choice, probs=dict(self.probs),
                            logprobs={name: math.log(p)
                                      for name, p in self.probs.items()},
                            prompt_tokens=42, output_tokens=1, seconds=0.5,
                            candidate_tokens={name: candidates[name]["token_id"]
                                              for name in candidates},
                            sampled_text=" " + choice) for _ in batch]

    def generate_batch(self, *args, **kwargs):
        self.generate_calls += 1
        raise AssertionError("logit mode must not generate free text")


def test_logit_agent_takes_the_argmax_and_records_probabilities():
    backend = _ScoreBackend()
    agent = NavAgent(backend, CFG, actor_mode="logit")
    decision = agent.act_batch(_requests())[0]
    assert decision.action_name == "RIGHT" and not decision.invalid
    assert decision.action_probs["RIGHT"] == pytest.approx(0.6)
    assert sum(decision.action_probs.values()) == pytest.approx(1.0)
    assert decision.candidate_tokens["FORWARD"] == 12
    assert backend.generate_calls == 0
    batch = backend.batches[0][0]
    content = _text(batch[0][0])
    assert "output_schema" not in content
    assert backend.batches[0][2] == ACTION_PREFILL


def test_logit_agent_requires_a_scoring_backend():
    class _NoScoring(_TextBackend):
        pass

    with pytest.raises(TypeError):
        NavAgent(_NoScoring([]), CFG, actor_mode="logit")


# -- vLLM scoring ----------------------------------------------------------
class _LP:
    def __init__(self, value):
        self.logprob = value


class _Completion:
    def __init__(self, logprobs):
        self.text = " RIGHT"
        self.token_ids = [12]
        self.logprobs = [logprobs]


class _Output:
    def __init__(self, logprobs):
        self.outputs = [_Completion(logprobs)]
        self.prompt_token_ids = list(range(9))


class _Engine:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def generate(self, requests, params, use_tqdm=False):
        self.calls.append((requests, params, use_tqdm))
        return self.outputs


class _Processor:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt,
                            enable_thinking):
        return "P"


def _frame_model():
    return SimpleNamespace(model_path="x", dtype="bfloat16")


@pytest.fixture
def fake_vllm(monkeypatch):
    module = SimpleNamespace(SamplingParams=lambda **kwargs: dict(kwargs))
    monkeypatch.setitem(sys.modules, "vllm", module)
    return module


def test_vllm_score_batch_restricts_sampling_and_normalises(fake_vllm):
    engine = _Engine([_Output({11: _LP(-1.9), 12: _LP(-0.2), 13: _LP(-1.4)})])
    backend = VLLMVLM(_frame_model(), processor=_Processor(), engine=engine)
    candidates = {"LEFT": {"token_id": 11}, "RIGHT": {"token_id": 12},
                  "FORWARD": {"token_id": 13}}
    results = backend.score_batch([([{"role": "user", "content": []}], [_frame(1)])],
                                  candidates)
    requests, params, _ = engine.calls[0]
    assert params["allowed_token_ids"] == [11, 12, 13]
    assert params["max_tokens"] == 1
    assert params["logprobs"] == VLLMVLM.SCORE_TOP_K_START
    assert params["temperature"] == 0.0
    assert requests[0]["prompt"] == "P" + ACTION_PREFILL
    result = results[0]
    assert result.choice == "RIGHT"
    assert sum(result.probs.values()) == pytest.approx(1.0)
    assert result.probs["RIGHT"] > result.probs["FORWARD"] > result.probs["LEFT"]


def test_vllm_score_batch_widens_logprobs_once_when_candidates_are_absent(fake_vllm):
    class _WideningEngine(_Engine):
        def generate(self, requests, params, use_tqdm=False):
            self.calls.append((requests, params, use_tqdm))
            if params["logprobs"] >= VLLMVLM.SCORE_TOP_K_MAX:
                entry = {11: _LP(-1.9), 12: _LP(-0.2), 13: _LP(-1.4)}
            else:
                entry = {11: _LP(-1.9), 12: _LP(-0.2)}
            return [_Output(dict(entry)) for _ in requests]

    engine = _WideningEngine([])
    backend = VLLMVLM(_frame_model(), processor=_Processor(), engine=engine)
    candidates = {"LEFT": {"token_id": 11}, "RIGHT": {"token_id": 12},
                  "FORWARD": {"token_id": 13}}
    batch = [([{"role": "user", "content": []}], [_frame(1)])]
    first = backend.score_batch(batch, candidates)
    assert backend._score_top_k == VLLMVLM.SCORE_TOP_K_MAX
    assert first[0].choice == "RIGHT"
    assert len(engine.calls) == 2
    assert engine.calls[1][1]["logprobs"] == VLLMVLM.SCORE_TOP_K_MAX
    backend.score_batch(batch, candidates)
    assert len(engine.calls) == 3
    assert engine.calls[2][1]["logprobs"] == VLLMVLM.SCORE_TOP_K_MAX


def test_vllm_score_batch_rejects_missing_candidate_logprobs(fake_vllm):
    engine = _Engine([_Output({11: _LP(-1.9), 12: _LP(-0.2)})])
    backend = VLLMVLM(_frame_model(), processor=_Processor(), engine=engine)
    candidates = {"LEFT": {"token_id": 11}, "RIGHT": {"token_id": 12},
                  "FORWARD": {"token_id": 13}}
    with pytest.raises(RuntimeError):
        backend.score_batch([([{"role": "user", "content": []}], [])], candidates)


# -- end-to-end dry run ----------------------------------------------------
class _FakeEnv:
    def __init__(self, cfg):
        self.geometry = MazeGeometry(cfg)
        self.count = 0
        self.pos = np.array([1.5, 0.0, 1.5])
        self.cell = (0, 0)

    def reset(self, *, seed=None, options=None):
        self.count = 0
        return _frame(0), self.info(False)

    def step(self, action):
        self.count += 1
        moved = 0.15 if action == 2 else 0.0
        if action == 2:
            self.pos[2] += moved
        return _frame(self.count % 255), 0.0, False, False, self.info(False, moved)

    def info(self, truncated, moved=0.0):
        return {"agent_xy": self.pos.copy(), "heading": 0.0, "cell": self.cell,
                "target_visible": False, "discovered": False, "success": False,
                "delta_area": 0.0, "reward_explore": 0.0, "reward_goal": 0.0,
                "coverage": 0.05, "start": (0, 0), "goal": (7, 7),
                "truncated": truncated}

    def close(self):
        pass


def _run(monkeypatch, tmp_path, **over):
    monkeypatch.setattr(env_module, "make_env", lambda cfg: _FakeEnv(cfg))
    base = dict(condition="action_logit", split="test", episodes=1, n_envs=1,
                max_steps=6, seed=0, target=runner.DEFAULT_TARGET,
                snapshot_bytes=12 * 1024, cue_chars=120, evidence_max=8,
                actor_max_new_tokens=64, summarizer_max_new_tokens=640,
                context_tokens=4096, save_frames=False, argv=[],
                decision_prompt="original", execution_state_enabled=False,
                thinking_enabled=False, thinking_max_new_tokens=1024,
                few_shot_enabled=False, actor_mode="auto", summary_k=0,
                max_images=8, max_num_seqs=0,
                out=str(tmp_path / "run"), run_name="run")
    base.update(over)
    args = SimpleNamespace(**base)
    cfg = load_config(None)
    return runner.run_condition(cfg, args, Path(args.out),
                                runner.ScriptedNavBackend(),
                                {"backend": "scripted"})


def test_dry_run_action_logit_records_probabilities(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, condition="action_logit")
    assert result["summary"]["mean_top_action_prob"] is not None
    steps = [json.loads(line) for line in
             (tmp_path / "run" / "steps.jsonl").read_text().splitlines()]
    assert steps and steps[0]["actor"]["action_probs"]
    assert steps[0]["actor"]["action_mode"] == "logit"
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    assert run["actor_mode"] == "logit"
    assert run["action_candidates"]["FORWARD"]["token_id"] == 9002


def test_dry_run_action_json_uses_single_line_replies(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, condition="action_json")
    assert result["summary"]["episodes"] == 1
    assert result["summary"]["invalid_actor_episodes"] == 0
    steps = [json.loads(line) for line in
             (tmp_path / "run" / "steps.jsonl").read_text().splitlines()]
    assert all("\n" not in step["actor"]["raw"].strip() for step in steps)
