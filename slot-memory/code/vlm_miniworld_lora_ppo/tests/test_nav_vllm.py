"""Model-free tests for the vLLM navigation backend."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from vlm_miniworld_lora_ppo.vlm_backend import (VLLMVLM, build_vllm_request,
                                                release_vllm_engine,
                                                vllm_results)


class _FakeProcessor:
    def __init__(self):
        self.thinking = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt,
                            enable_thinking):
        assert tokenize is False and add_generation_prompt is True
        self.thinking.append(enable_thinking)
        return "<rendered>" + str(len(messages))


class _FakeCompletion:
    def __init__(self, text, token_ids):
        self.text = text
        self.token_ids = token_ids


class _FakeOutput:
    def __init__(self, text, prompt_tokens, output_tokens):
        self.outputs = [_FakeCompletion(text, list(range(output_tokens)))]
        self.prompt_token_ids = list(range(prompt_tokens))


class _FakeEngine:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def generate(self, requests, params, use_tqdm=False):
        self.calls.append((requests, params, use_tqdm))
        return self.outputs


@pytest.fixture
def fake_vllm(monkeypatch):
    module = SimpleNamespace(SamplingParams=lambda **kwargs: dict(kwargs))
    monkeypatch.setitem(sys.modules, "vllm", module)
    return module


def _frame(value: int = 0) -> np.ndarray:
    return np.full((8, 8, 3), value, np.uint8)


def test_build_request_keeps_frames_as_a_list():
    request = build_vllm_request(lambda m: "P", [{"role": "user", "content": []}],
                                 [_frame(1), _frame(2)], max_images=8)
    assert request["prompt"] == "P"
    images = request["multi_modal_data"]["image"]
    assert isinstance(images, list) and len(images) == 2
    assert images[0].size == (8, 8)


def test_build_request_without_images_has_no_mm_data():
    request = build_vllm_request(lambda m: "P", [], [], max_images=8)
    assert request == {"prompt": "P"}


def test_build_request_rejects_too_many_images():
    with pytest.raises(ValueError):
        build_vllm_request(lambda m: "P", [], [_frame()] * 9, max_images=8)


def test_vllm_results_accounting():
    outputs = [_FakeOutput(" LEFT\n", 12, 3), _FakeOutput(" RIGHT", 10, 0)]
    results = vllm_results(outputs, elapsed=2.0, batch_size=2)
    assert [r.text for r in results] == ["LEFT", "RIGHT"]
    assert [r.prompt_tokens for r in results] == [12, 10]
    assert [r.output_tokens for r in results] == [3, 0]
    assert [r.seconds for r in results] == [1.0, 1.0]


def test_generate_batch_uses_greedy_params_and_request_order(fake_vllm):
    engine = _FakeEngine([_FakeOutput("A", 11, 2), _FakeOutput("B", 7, 1)])
    backend = VLLMVLM(SimpleNamespace(model_path="x", dtype="bfloat16"), max_images=4,
                      processor=_FakeProcessor(), engine=engine)
    batch = [([{"role": "user", "content": []}], [_frame(1)]),
             ([{"role": "user", "content": []}], [_frame(2), _frame(3)])]
    results = backend.generate_batch(batch, max_new_tokens=160)
    assert [r.text for r in results] == ["A", "B"]
    assert [r.prompt_tokens for r in results] == [11, 7]
    requests, params, use_tqdm = engine.calls[0]
    assert use_tqdm is False
    assert params == {"temperature": 0.0, "max_tokens": 160,
                      "skip_special_tokens": True}
    assert [len(r["multi_modal_data"]["image"]) for r in requests] == [1, 2]


def test_thinking_keeps_special_tokens_in_the_sampler(fake_vllm):
    engine = _FakeEngine([_FakeOutput("A", 5, 1)])
    backend = VLLMVLM(SimpleNamespace(model_path="x", dtype="bfloat16"),
                      processor=_FakeProcessor(), engine=engine)
    backend.generate_batch([([{"role": "user", "content": []}], [_frame(1)])],
                           max_new_tokens=64, enable_thinking=True)
    _, params, _ = engine.calls[0]
    assert params["skip_special_tokens"] is False


def test_generate_batch_empty_and_mismatched(fake_vllm):
    backend = VLLMVLM(SimpleNamespace(model_path="x", dtype="bfloat16"),
                      processor=_FakeProcessor(), engine=_FakeEngine([]))
    assert backend.generate_batch([], max_new_tokens=8) == []
    with pytest.raises(RuntimeError):
        backend.generate_batch([([], [_frame()])], max_new_tokens=8)


def test_enable_thinking_reaches_the_chat_template(fake_vllm):
    processor = _FakeProcessor()
    engine = _FakeEngine([_FakeOutput("A", 5, 1)])
    backend = VLLMVLM(SimpleNamespace(model_path="x", dtype="bfloat16"),
                      processor=processor, engine=engine)
    backend.generate_batch([([{"role": "user", "content": []}], [_frame(1)])],
                           max_new_tokens=64, enable_thinking=True)
    assert processor.thinking == [True]

    class _NoThinking(_FakeProcessor):
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return "<rendered>"

    backend = VLLMVLM(SimpleNamespace(model_path="x", dtype="bfloat16"),
                      processor=_NoThinking(), engine=_FakeEngine([]))
    with pytest.raises(ValueError):
        backend.render([], enable_thinking=True)


def test_release_engine_never_touches_process_global_compiled_caches(monkeypatch):
    """A per-update cleanup here also invalidated the other, still-serving engine."""
    import torch

    from vlm_miniworld_lora_ppo.vlm_backend import release_vllm_engine

    calls = []
    monkeypatch.setattr(torch._dynamo, "reset", lambda: calls.append("dynamo"))
    engine = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=SimpleNamespace(
        shutdown=lambda: calls.append("shutdown"))))
    release_vllm_engine(engine)
    release_vllm_engine(None)
    assert calls == []


def test_actor_engine_disables_prefix_caching_and_the_writer_keeps_the_default(monkeypatch):
    from vlm_miniworld_lora_ppo.vlm_backend import build_vllm_engine

    recorded = {}

    class _LLM:
        def __init__(self, **kwargs):
            recorded.clear()
            recorded.update(kwargs)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=_LLM))
    build_vllm_engine("model", enable_prefix_caching=False)
    assert recorded["enable_prefix_caching"] is False
    build_vllm_engine("model")
    assert "enable_prefix_caching" not in recorded


def test_engine_hosts_its_own_store_under_torchrun(monkeypatch):
    """torchrun's agent-store flag turned vLLM's rendezvous into a 600 s client wait."""
    from vlm_miniworld_lora_ppo.vlm_backend import build_vllm_engine

    seen = {}

    class _LLM:
        def __init__(self, **kwargs):
            seen["during"] = os.environ.get("TORCHELASTIC_USE_AGENT_STORE")

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=_LLM))
    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "1")
    build_vllm_engine("model")
    assert seen["during"] is None
    assert os.environ["TORCHELASTIC_USE_AGENT_STORE"] == "1"

    class _Boom:
        def __init__(self, **kwargs):
            raise RuntimeError("engine init failed")

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=_Boom))
    with pytest.raises(RuntimeError):
        build_vllm_engine("model")
    assert os.environ["TORCHELASTIC_USE_AGENT_STORE"] == "1"


def _runner_engine(reload=True, rpc=True, idle=True, reset=True):
    runner = SimpleNamespace(model=None)
    if reload:
        runner.reload_weights = lambda **kwargs: None
    executor = SimpleNamespace(driver_worker=SimpleNamespace(worker=SimpleNamespace(
        model_runner=runner)))
    holder = SimpleNamespace(model_executor=executor,
                             has_unfinished_requests=lambda: not idle)
    engine = SimpleNamespace(llm_engine=holder)
    if rpc:
        engine.collective_rpc = lambda method, kwargs=None: (method, kwargs)
    if reset:
        engine.reset_prefix_cache = lambda: True
    return engine


def test_require_reload_support_accepts_the_official_entry_point_only():
    from vlm_miniworld_lora_ppo.vlm_backend import (reload_weights_support,
                                                    require_reload_support)

    assert require_reload_support(_runner_engine())["usable"] is True
    assert reload_weights_support(_runner_engine(reload=False))["usable"] is False
    assert reload_weights_support(_runner_engine(rpc=False))["usable"] is False
    for engine in (_runner_engine(reload=False), _runner_engine(rpc=False)):
        with pytest.raises(RuntimeError, match="cannot hot-swap weights"):
            require_reload_support(engine)


def test_reload_passes_the_documented_checkpoint_arguments():
    from vlm_miniworld_lora_ppo.vlm_backend import reload_engine_weights

    assert reload_engine_weights(_runner_engine(), "/tmp/v00001") == (
        "reload_weights", {"weights_path": "/tmp/v00001", "is_checkpoint_format": True})
    with pytest.raises(RuntimeError, match="no collective_rpc"):
        reload_engine_weights(_runner_engine(rpc=False), "/tmp/v00001")


def test_prefix_cache_reset_is_mandatory_unless_caching_is_confirmed_off():
    from vlm_miniworld_lora_ppo.vlm_backend import reset_engine_prefix_cache

    assert reset_engine_prefix_cache(_runner_engine())["method"] == "reset_prefix_cache"
    skipped = reset_engine_prefix_cache(_runner_engine(reset=False),
                                       prefix_caching_disabled=True)
    assert skipped["method"] is None and "disabled" in skipped["skipped"]
    with pytest.raises(RuntimeError, match="refusing to reload weights"):
        reset_engine_prefix_cache(_runner_engine(reset=False))


def test_idle_probe_blocks_a_reload_that_would_span_a_decode():
    from vlm_miniworld_lora_ppo.vlm_backend import engine_is_idle

    assert engine_is_idle(_runner_engine()) == {"checked": "has_unfinished_requests",
                                                "idle": True}
    assert engine_is_idle(_runner_engine(idle=False))["idle"] is False
    assert engine_is_idle(SimpleNamespace(llm_engine=SimpleNamespace()))["idle"] is True


def test_served_param_digest_hashes_storage_addresses():
    import torch

    from vlm_miniworld_lora_ppo.vlm_backend import served_param_digest

    assert served_param_digest(SimpleNamespace(model=None)) is None
    param = torch.nn.Parameter(torch.zeros(2))
    runner = SimpleNamespace(model=torch.nn.Module())
    runner.model.register_parameter("w", param)
    first = served_param_digest(runner)
    assert first["params"] == 1
    with torch.no_grad():
        param.mul_(1.0)
    assert served_param_digest(runner)["ptr_sha256"] == first["ptr_sha256"]



_HASH_A = "0e70d291bbc25c1b92158c3af62f4a413ccf962a6a1fd20a765a3b1ded79cc61"
_HASH_B = "065c743364504c1e9f2b7d8a3c5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f70"


def _encoder_engine(manager):
    """The in-process chain: LLM -> LLMEngine -> InprocClient -> EngineCore."""
    core = SimpleNamespace(scheduler=SimpleNamespace(encoder_cache_manager=manager))
    holder = SimpleNamespace(engine_core=SimpleNamespace(engine_core=core))
    return SimpleNamespace(llm_engine=holder)


def _cache_manager(**extra):
    manager = SimpleNamespace(cache_size=16384, num_free_slots=16384 - 128,
                              cached={_HASH_A: 64, _HASH_B: 64},
                              freeable={_HASH_A}, req_to_encoder_input_ids={})
    for name, value in extra.items():
        setattr(manager, name, value)
    return manager


def test_encoder_cache_index_is_reachable_through_the_inprocess_core():
    from vlm_miniworld_lora_ppo.vlm_backend import resolve_encoder_cache_manager

    manager = _cache_manager()
    assert resolve_encoder_cache_manager(_encoder_engine(manager)) is manager
    assert resolve_encoder_cache_manager(_runner_engine()) is None


def test_encoder_cache_reset_clears_hashes_and_restores_the_free_budget():
    from vlm_miniworld_lora_ppo.vlm_backend import reset_engine_encoder_cache

    manager = _cache_manager()
    record = reset_engine_encoder_cache(_encoder_engine(manager))
    assert record["method"] == "clear_hash_keyed"
    assert sorted(record["cleared"]) == ["cached", "freeable"]
    assert record["before"]["hash_keyed_entries"] == {"cached": 2, "freeable": 1}
    assert record["after"]["hash_keyed_entries"] == {}
    assert record["freed_tokens"] == 128
    assert manager.cached == {} and manager.freeable == set()
    assert manager.num_free_slots == manager.cache_size == 16384


def test_encoder_cache_reset_credits_free_slots_without_the_upstream_names():
    from vlm_miniworld_lora_ppo.vlm_backend import reset_engine_encoder_cache

    manager = SimpleNamespace(budget_tokens=16384, free_slots=16256,
                              cached={_HASH_A: 64, _HASH_B: 64})
    record = reset_engine_encoder_cache(_encoder_engine(manager))
    assert record["freed_tokens"] == 128
    assert manager.cached == {} and manager.free_slots == 16384


def test_encoder_cache_reset_prefers_an_explicit_reset_method():
    from vlm_miniworld_lora_ppo.vlm_backend import reset_engine_encoder_cache

    calls = []
    manager = _cache_manager(reset=lambda: calls.append("reset"))
    record = reset_engine_encoder_cache(_encoder_engine(manager))
    assert record["method"] == "reset" and calls == ["reset"]


def test_encoder_cache_reset_reports_an_unreachable_index_without_raising():
    from vlm_miniworld_lora_ppo.vlm_backend import reset_engine_encoder_cache

    record = reset_engine_encoder_cache(_runner_engine())
    assert record["manager"] is None and "not reachable" in record["skipped"]


def test_encoder_cache_reset_leaves_non_hash_state_alone():
    from vlm_miniworld_lora_ppo.vlm_backend import reset_engine_encoder_cache

    manager = _cache_manager(req_to_encoder_input_ids={"5-80ba5ad4": [_HASH_A]},
                             unrelated={"config": 1})
    reset_engine_encoder_cache(_encoder_engine(manager))
    assert manager.req_to_encoder_input_ids == {"5-80ba5ad4": [_HASH_A]}
    assert manager.unrelated == {"config": 1}
