"""Fixed-format summary memory: parsing, prompt and end-to-end injection."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vlm_miniworld_lora_ppo.env as env_module
import vlm_miniworld_lora_ppo.run_nav_baseline as runner
from vlm_miniworld_lora_ppo.config import load_config
from vlm_miniworld_lora_ppo.nav_prompts import (SUMMARY_SYSTEM,
                                               build_summary_messages)
from vlm_miniworld_lora_ppo.nav_summary import (SummaryConfig, SummaryError,
                                               SummaryStore, canonical_summary)
from .test_nav_baseline import FakeEnv, SpyBackend, _args, _frame, _run

CFG = SummaryConfig()


def test_canonical_summary_fixes_order_and_caps():
    raw = ("goal: reach the red cube\n"
           "tried: forward then left, blocked\n"
           "map: " + "wide corridor " * 40 + "\n"
           "next: turn right")
    text = canonical_summary(raw, SummaryConfig(max_chars=200, section_chars=60))
    assert text.startswith("goal: reach the red cube; map: ")
    assert "; tried: forward then left, blocked; next: turn right" in text
    assert len(text) <= 200
    assert text.count("map: ") == 1


def test_missing_sections_are_carried_from_previous():
    previous = "goal: find red cube; map: two rooms; tried: none; next: east"
    text = canonical_summary("next: west", CFG, previous=previous)
    assert "goal: find red cube" in text
    assert "map: two rooms" in text
    assert "tried: none" in text
    assert "next: west" in text


def test_unlabelled_reply_is_rejected():
    with pytest.raises(SummaryError):
        canonical_summary("I think the agent should go left.", CFG)


def test_store_apply_increments_version_only_on_change():
    store = SummaryStore(CFG)
    first, changed = store.apply("goal: g; map: m; tried: t; next: n")
    assert changed and store.version == 1
    again, changed = store.apply(first)
    assert not changed and store.version == 1


def test_summary_prompt_carries_previous_text_and_frames():
    history_frames = [SimpleNamespace(index=4, image=_frame(1)),
                      SimpleNamespace(index=5, image=_frame(2))]
    messages, images = build_summary_messages(
        "goal: g; map: m; tried: t; next: n", history_frames, ["FORWARD"],
        4, 5, CFG, semantics="LEFT and RIGHT each turn 45 degrees.")
    assert messages[0]["content"].startswith("You maintain the fixed-format memory")
    assert "{section_chars}" not in messages[0]["content"]
    assert str(CFG.section_chars) in messages[0]["content"]
    texts = [item["text"] for item in messages[1]["content"] if item["type"] == "text"]
    joined = " ".join(texts)
    assert "previous_summary:\ngoal: g; map: m; tried: t; next: n" in joined
    assert "turn 45 degrees" in joined
    assert "executed_action=FORWARD" in joined
    assert len(images) == 2


def test_json_summary_injects_the_summary_into_later_actor_prompts(monkeypatch,
                                                                  tmp_path):
    spy = SpyBackend()
    result = _run(monkeypatch, tmp_path, spy, condition="json_summary",
                  max_steps=12)
    assert result["summary"]["snapshot_calls_per_episode"] >= 1
    summary_lines = [json.loads(line) for line in
                     (Path(result["output"]) / "summaries.jsonl")
                     .read_text().splitlines()]
    assert summary_lines and summary_lines[0]["summary"].startswith("goal: ")
    assert summary_lines[0]["summary_chars"] <= 600
    steps = [json.loads(line) for line in
             (Path(result["output"]) / "steps.jsonl").read_text().splitlines()]
    assert steps[0]["memory_version"] == 0
    assert steps[-1]["memory_version"] >= 1
    assert steps[-1]["summary_sha1"]

    actor_systems = [entry["content"][0]["text"] for entry in spy.seen
                     if str(entry["system"]).startswith("You are navigating")]
    assert any("memory = null" in text for text in actor_systems)
    written = [text for text in actor_systems if "memory = \"goal: " in text]
    assert written, actor_systems[:3]
    memory_dir = Path(result["output"]) / "memory"
    assert list(memory_dir.glob("episode-000-v*.json"))


def test_memory_rewrites_use_the_dedicated_summary_backend(monkeypatch, tmp_path):
    monkeypatch.setattr(env_module, "make_env", lambda cfg: FakeEnv(cfg))
    args = _args(tmp_path, condition="json_summary", max_steps=12)
    cfg = load_config(None)
    actor = SpyBackend()
    summarizer = SpyBackend()
    result = runner.run_condition(
        cfg, args, Path(args.out), actor, {"backend": "scripted"},
        summary_backend=summarizer,
        summary_model_info={"backend": "vllm", "model": "stub-summarizer"})
    assert result["summary"]["snapshot_calls_per_episode"] >= 1
    marker = "You maintain the fixed-format memory"
    assert not any(str(entry["system"]).startswith(marker) for entry in actor.seen)
    assert any(str(entry["system"]).startswith(marker) for entry in summarizer.seen)
    assert any(str(entry["system"]).startswith("You are navigating")
               for entry in actor.seen)
    assert not any(str(entry["system"]).startswith("You are navigating")
                   for entry in summarizer.seen)
    run_json = json.loads((Path(result["output"]) / "run.json").read_text())
    assert run_json["summarizer_model"] == {"backend": "vllm",
                                            "model": "stub-summarizer"}


def test_rejected_summaries_keep_the_old_memory(monkeypatch, tmp_path):
    class GarbageBackend(SpyBackend):
        def generate_batch(self, batch, max_new_tokens, enable_thinking=False):
            out = []
            for messages, images in batch:
                self.seen.append({"system": messages[0]["content"],
                                  "content": messages[1]["content"],
                                  "images": []})
                if str(messages[0]["content"]).startswith(
                        "You maintain the fixed-format memory"):
                    out.append(SimpleNamespace(text="no sections here",
                                               prompt_tokens=3,
                                               output_tokens=3, seconds=0.0))
                else:
                    out.extend(super().generate_batch([(messages, images)],
                                                      max_new_tokens,
                                                      enable_thinking))
            return out

    result = _run(monkeypatch, tmp_path, GarbageBackend(),
                  condition="json_summary", max_steps=12)
    assert result["summary"]["skip_rate"] == 1.0
    steps = [json.loads(line) for line in
             (Path(result["output"]) / "steps.jsonl").read_text().splitlines()]
    assert all(step["memory_version"] == 0 for step in steps)
    summary_lines = [json.loads(line) for line in
                     (Path(result["output"]) / "summaries.jsonl")
                     .read_text().splitlines()]
    assert summary_lines and summary_lines[0]["ok"] is False
    assert summary_lines[0]["retried"] is True