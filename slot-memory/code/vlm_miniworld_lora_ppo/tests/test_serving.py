"""No-weight tests for the vLLM serving helpers (fake engine, no GPU)."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vlm_miniworld_lora_ppo.nav_prompts import ACTOR_JSON_PREFILL
from vlm_miniworld_lora_ppo.serving import (JsonLinePromptBuilder,
                                            VllmSummarySampler, split_history)


class _FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"
    padding_side = "right"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


class FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt,
                            enable_thinking=False):
        return " ".join(item.get("text", "") for item in messages[-1]["content"]
                        if isinstance(item, dict))

    def __call__(self, text=None, images=None, **kwargs):
        texts = text if isinstance(text, list) else [text]
        image_groups = images if isinstance(images, list) else [images]
        if images is not None and not isinstance(images[0], list):
            image_groups = [images]
        lengths = [len(value.split()) + sum(
            1 + image.width * image.height // 1024 for image in group)
            for value, group in zip(texts, image_groups)]
        if kwargs.get("padding") and len(set(lengths)) > 1:
            longest = max(lengths)
            ids = torch.zeros((len(lengths), longest), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, length in enumerate(lengths):
                ids[row, -length:] = 1
                mask[row, -length:] = 1
            return {"input_ids": ids, "attention_mask": mask}
        return {"input_ids": torch.tensor([[1] * length for length in lengths]),
                "attention_mask": torch.tensor([[1] * length for length in lengths])}


class _Item:
    def __init__(self, logprob):
        self.logprob = logprob


class _Completion:
    def __init__(self, token_ids, logprobs, text=""):
        self.token_ids = list(token_ids)
        self.logprobs = logprobs
        self.text = text
        self.finish_reason = "stop"


class _Output:
    def __init__(self, completions, prompt_token_ids):
        self.outputs = completions
        self.prompt_token_ids = list(prompt_token_ids)


class _FakeEngine:
    def __init__(self, rows):
        self.rows = list(rows)
        self.requests = []
        self.params = []

    def generate(self, requests, params, use_tqdm=False):
        self.requests.extend(requests)
        self.params.append(params)
        return [self.rows.pop(0) for _ in requests]


def _candidates():
    return {"LEFT": {"token_id": 11}, "RIGHT": {"token_id": 12},
            "FORWARD": {"token_id": 13}}


def test_split_history_accepts_four_and_five_tuples():
    frames = [np.zeros((2, 2, 3), np.uint8)]
    assert split_history((frames, [], [])) == (frames, [], [], None, 0)
    assert split_history((frames, ["LEFT"], [{"result": "turned"}], "s", 3)) == (
        frames, ["LEFT"], [{"result": "turned"}], "s", 3)


def test_actor_template_appends_the_json_prefix_and_encodes_window():
    builder = JsonLinePromptBuilder(FakeProcessor())
    history = ([np.zeros((8, 8, 3), np.uint8) for _ in range(4)],
               ["LEFT", "RIGHT", "FORWARD"], [{"result": "turned", "degrees": 15}] * 3,
               "goal: find red", 7)
    text = builder.template(history)
    assert text.endswith(ACTOR_JSON_PREFILL)
    assert "memory = \"goal: find red\"" in text
    assert "frame 7" in text and "frame 10" in text
    assert builder.template(history, with_prefill=False) == text[: -len(ACTOR_JSON_PREFILL)]


def test_lengths_use_processor_visual_expansion_not_text_only_estimate():
    builder = JsonLinePromptBuilder(FakeProcessor())
    small = ([np.zeros((64, 64, 3), np.uint8)], [], [], None, 0)
    large = ([np.zeros((128, 128, 3), np.uint8)], [], [], None, 0)
    assert builder.template(small) == builder.template(large)
    lengths = builder.lengths([small, large])
    assert lengths[0][1] < lengths[1][1]
    assert builder.pack([small], torch.device("cpu"), torch.float32)["input_ids"].shape[1] == lengths[0][1]
    assert builder.pack([large], torch.device("cpu"), torch.float32)["input_ids"].shape[1] == lengths[1][1]


def test_decide_renormalises_top_k_logprobs_over_the_legal_actions(monkeypatch):
    from vlm_miniworld_lora_ppo import serving
    engine = _FakeEngine([_Output([_Completion([12], [{11: _Item(-1.0), 12: _Item(-2.0),
                                                        13: _Item(-3.0)}])], [5, 6, 7])])
    monkeypatch.setitem(sys.modules, "vllm",
                        SimpleNamespace(SamplingParams=lambda **kw: kw))
    builder = JsonLinePromptBuilder(FakeProcessor())
    sampler = serving.VllmActorSampler("/nonexistent", builder, engine=engine)
    history = ([np.zeros((8, 8, 3), np.uint8)], [], [], None, 0)
    result = sampler.decide([history], _candidates(), temperature=1.0)[0]
    probs = np.array(result["probs"])
    expected = np.exp([-1.0, -2.0, -3.0])
    expected /= expected.sum()
    assert np.allclose(probs, expected)
    assert result["action"] == 1
    assert result["prompt_tokens"] == 3
    params = engine.params[0]
    assert params["allowed_token_ids"] == [11, 12, 13] and params["max_tokens"] == 1
    assert engine.requests[0]["prompt"].endswith(ACTOR_JSON_PREFILL)
    assert len(engine.requests[0]["multi_modal_data"]["image"]) == 1


def test_decide_rejects_a_sampled_token_outside_the_legal_set(monkeypatch):
    from vlm_miniworld_lora_ppo import serving
    engine = _FakeEngine([_Output([_Completion([99], [{11: _Item(-1.0), 12: _Item(-2.0),
                                                         13: _Item(-3.0)}])], [5])])
    monkeypatch.setitem(sys.modules, "vllm",
                        SimpleNamespace(SamplingParams=lambda **kw: kw))
    sampler = serving.VllmActorSampler("/nonexistent",
                                       JsonLinePromptBuilder(FakeProcessor()),
                                       engine=engine)
    with pytest.raises(RuntimeError, match="one legal action token"):
        sampler.decide([([np.zeros((8, 8, 3), np.uint8)], [], [], None, 0)],
                       _candidates(), temperature=1.0)


def test_decide_requests_low_rank_actions_in_one_call(monkeypatch):
    from vlm_miniworld_lora_ppo import serving
    monkeypatch.setitem(sys.modules, "vllm",
                        SimpleNamespace(SamplingParams=lambda **kw: kw))
    history = ([np.zeros((8, 8, 3), np.uint8)], [], [], None, 0)
    output = _Output([_Completion([12], [{11: _Item(-900.0), 12: _Item(-0.5),
                                        13: _Item(-1.5)}])], [6])
    engine = _FakeEngine([output])
    sampler = serving.VllmActorSampler("/nonexistent",
                                       JsonLinePromptBuilder(FakeProcessor()),
                                       engine=engine)
    result = sampler.decide([history], _candidates(), temperature=1.0)[0]
    assert len(engine.params) == len(engine.requests) == 1
    assert engine.params[0]["logprob_token_ids"] == [11, 12, 13]
    assert engine.params[0]["logprobs"] == 3
    assert result["logprobs"][0] < -800 and np.isfinite(result["logprobs"]).all()
    assert sum(result["probs"]) == pytest.approx(1.0)


def test_missing_explicit_token_scores_fail_without_a_second_request(monkeypatch):
    from vlm_miniworld_lora_ppo import serving
    monkeypatch.setitem(sys.modules, "vllm",
                        SimpleNamespace(SamplingParams=lambda **kw: kw))
    output = _Output([_Completion([12], [{12: _Item(-0.5), 13: _Item(-1.5)}])], [6])
    engine = _FakeEngine([output])
    sampler = serving.VllmActorSampler("/nonexistent",
                                       JsonLinePromptBuilder(FakeProcessor()), engine=engine)
    with pytest.raises(RuntimeError, match="logprob_token_ids"):
        sampler.decide([([np.zeros((8, 8, 3), np.uint8)], [], [], None, 0)],
                       _candidates(), temperature=1.0)
    assert len(engine.params) == 1


def test_summary_sampler_renders_frames_and_returns_stripped_text(monkeypatch):
    from vlm_miniworld_lora_ppo import serving
    engine = _FakeEngine([_Output([_Completion([], [], text="  goal: a; map: b  ")], [1])])
    monkeypatch.setitem(sys.modules, "vllm",
                        SimpleNamespace(SamplingParams=lambda **kw: kw))
    sampler = VllmSummarySampler("/nonexistent", FakeProcessor(), engine=engine)
    messages = [{"role": "system", "content": "s"},
                {"role": "user", "content": [{"type": "text", "text": "task"},
                                             {"type": "image"}]}]
    frames = [np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)]
    assert sampler.generate([(messages, frames)]) == ["goal: a; map: b"]
    assert len(engine.requests[0]["multi_modal_data"]["image"]) == 2
    assert engine.params[0]["temperature"] == 0.0


def test_writer_pending_reload_allows_validation_but_not_rollout(monkeypatch):
    from vlm_miniworld_lora_ppo import serving
    output = _Output([_Completion([7], [{7: _Item(-0.1)}], text="goal: a")], [3])
    monkeypatch.setitem(sys.modules, "vllm",
                        SimpleNamespace(SamplingParams=lambda **kw: kw))
    sampler = serving.TrainableVllmSummarySampler(
        "/nonexistent", FakeProcessor(), engine=_FakeEngine([output, output]))
    sampler.pending_policy_version = 1
    request = ([{"role": "user", "content": [{"type": "text", "text": "task"}]}], [])
    with pytest.raises(RuntimeError, match="not committed for rollout"):
        sampler.generate_scored([request], temperature=0.0)
    assert sampler.generate_scored([request], temperature=0.0,
                                   validation_request=True)[0]["token_ids"] == [7]
    with pytest.raises(RuntimeError, match="not committed for rollout"):
        sampler.generate_scored([request], temperature=0.0)
    sampler.commit_reload(1)
    assert sampler.generate_scored([request], temperature=0.0)[0]["token_ids"] == [7]


def test_writer_validation_cannot_bypass_a_rejected_reload(monkeypatch):
    from vlm_miniworld_lora_ppo import serving
    sampler = serving.TrainableVllmSummarySampler(
        "/nonexistent", FakeProcessor(), engine=_FakeEngine([]))
    sampler.pending_policy_version = 1
    sampler.reject_reload("parity failed")
    with pytest.raises(RuntimeError, match="not committed for rollout"):
        sampler.generate_scored([([], [])], temperature=0.0, validation_request=True)
    with pytest.raises(RuntimeError, match="cannot commit"):
        sampler.commit_reload(1)
    assert sampler.policy_version == 0


class _ReloadEngine:
    """A resident actor engine whose reload surface records the call order."""

    def __init__(self, idle=True, reset=True, prefix_caching=False):
        self.calls = []
        self.idle = idle
        self.runner = SimpleNamespace(
            model=None, reload_weights=lambda **kw: self.calls.append(("runner", kw)))
        self.encoder_cache = SimpleNamespace(
            cache_size=16384, num_free_slots=16320, cached={},
            reset=lambda: self.calls.append(("encoder_cache_reset",)))
        core = SimpleNamespace(scheduler=SimpleNamespace(
            encoder_cache_manager=self.encoder_cache))
        self.llm_engine = SimpleNamespace(
            model_executor=SimpleNamespace(driver_worker=SimpleNamespace(
                worker=SimpleNamespace(model_runner=self.runner))),
            engine_core=SimpleNamespace(engine_core=core),
            has_unfinished_requests=lambda: not self.idle,
            vllm_config=SimpleNamespace(cache_config=SimpleNamespace(
                enable_prefix_caching=prefix_caching)))
        if reset:
            self.reset_prefix_cache = self._reset

    def _reset(self):
        self.calls.append(("reset_prefix_cache",))
        return True

    def collective_rpc(self, method, kwargs=None):
        self.calls.append((method, kwargs))
        return [{"method": method}]


def _actor(engine, **kwargs):
    from vlm_miniworld_lora_ppo import serving
    return serving.VllmActorSampler("/nonexistent",
                                    JsonLinePromptBuilder(FakeProcessor()),
                                    engine=engine, **kwargs)


def test_actor_engine_defaults_to_prefix_caching_off(monkeypatch):
    from vlm_miniworld_lora_ppo import serving
    recorded = {}
    monkeypatch.setattr(serving, "build_vllm_engine",
                        lambda path, **kw: recorded.update(kw) or object())
    sampler = serving.VllmActorSampler("/nonexistent",
                                       JsonLinePromptBuilder(FakeProcessor()))
    assert recorded["enable_prefix_caching"] is False
    assert sampler.policy_version == 0 and sampler.reloads == []


def test_reload_swaps_weights_in_place_inside_one_resident_engine():
    engine = _ReloadEngine()
    sampler = _actor(engine)
    record = sampler.reload("/tmp/v00001", 1)
    assert sampler.llm is engine and record["engine_unchanged"] is True
    assert sampler.policy_version == 0 and sampler.pending_policy_version == 1
    sampler.commit_reload(1)
    assert sampler.policy_version == 1 and sampler.pending_policy_version is None
    assert sampler.model_dir == "/tmp/v00001"
    assert [call[0] for call in engine.calls] == [
        "reset_prefix_cache", "reload_weights", "reset_prefix_cache",
        "encoder_cache_reset"]
    assert engine.calls[1][1] == {"weights_path": "/tmp/v00001",
                                  "is_checkpoint_format": True}
    assert record["encoder_cache"]["method"] == "reset"
    assert len(sampler.reloads) == 1 and sampler.reloads[0]["policy_version"] == 1


def test_reload_refuses_a_busy_engine_before_touching_any_weight():
    engine = _ReloadEngine(idle=False)
    sampler = _actor(engine)
    with pytest.raises(RuntimeError, match="unfinished requests"):
        sampler.reload("/tmp/v00001", 1)
    assert engine.calls == [] and sampler.reloads == [] and sampler.policy_version == 0


def test_reload_refuses_an_engine_that_was_replaced_outside_it():
    sampler = _actor(_ReloadEngine())
    sampler.llm = _ReloadEngine()
    with pytest.raises(RuntimeError, match="engine object changed"):
        sampler.reload("/tmp/v00001", 1)


def test_reload_after_close_fails_instead_of_rebuilding_an_engine():
    sampler = _actor(_ReloadEngine())
    sampler.close()
    with pytest.raises(RuntimeError, match="resident engine"):
        sampler.reload("/tmp/v00001", 1)


def test_reload_requires_a_cache_reset_when_prefix_caching_is_not_confirmed_off():
    engine = _ReloadEngine(reset=False, prefix_caching=True)
    sampler = _actor(engine)
    with pytest.raises(RuntimeError, match="refusing to reload weights"):
        sampler.reload("/tmp/v00001", 1)
    assert sampler.policy_version == 0


def test_fingerprint_reports_the_deployed_reload_surface():
    engine = _ReloadEngine()
    sampler = _actor(engine)
    info = sampler.fingerprint()
    assert info["enable_prefix_caching"] is False
    assert info["has_collective_rpc"] is True
    assert info["reload_support"]["usable"] is True
    assert info["engine_identity"] == sampler.engine_identity == id(engine)
    sampler.require_reload_support()


def test_require_reload_support_rejects_a_build_without_the_entry_point():
    bare = _actor(SimpleNamespace(llm_engine=SimpleNamespace()))
    with pytest.raises(RuntimeError, match="cannot hot-swap weights"):
        bare.require_reload_support()



def test_identical_histories_receive_independent_reproducible_seeds(monkeypatch):
    from vlm_miniworld_lora_ppo import serving
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: kw))
    output = _Output([_Completion([12], [{11: _Item(-1), 12: _Item(-2), 13: _Item(-3)}])], [6])
    engine = _FakeEngine([output, output])
    sampler = serving.VllmActorSampler("/nonexistent", JsonLinePromptBuilder(FakeProcessor()), engine=engine)
    history = ([np.zeros((8,8,3),np.uint8)], [], [], None, 0)
    sampler.decide([history,history], _candidates(), temperature=1., seed=17)
    params = engine.params[0]
    assert [p["seed"] for p in params] == [17, 17+104729]
    assert all(p["logprob_token_ids"] == [11,12,13] for p in params)
