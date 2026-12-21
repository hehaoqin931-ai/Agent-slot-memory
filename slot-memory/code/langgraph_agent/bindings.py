"""Reuse existing prompt builders verbatim; only adapt image transport format."""
from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
from pathlib import Path

from .config import RuntimeConfig


def strict_object(text):
    text = text.strip()
    match = re.fullmatch(r'```(?:json)?\s*\n([\s\S]*?)\n```', text)
    if match:
        text = match.group(1).strip()

    def no_duplicates(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key {key}")
            out[key] = value
        return out

    obj = json.loads(text, object_pairs_hook=no_duplicates)
    if not isinstance(obj, dict):
        raise ValueError("final answer must be one complete JSON object")
    return obj


class ActionWordError(ValueError):
    kind = 'action_word'


class PromptBinding:
    def __init__(self, kind: str, cfg: RuntimeConfig):
        self.task_text_protocol = kind in {'memory_decision', 'alfworld'}
        self.mini = kind in {"miniworld", "fake_miniworld", "minigrid", "fake_minigrid"}
        self.minigrid = kind in {"minigrid", "fake_minigrid"}
        self.cfg = cfg
        if cfg.text_agent_path:
            path = Path(cfg.text_agent_path).resolve()
            sys.path.insert(0, str(path))
            import text_agent
            source = Path(text_agent.__file__).resolve()
            if not source.is_relative_to(path):
                raise RuntimeError(
                    f"text_agent was already imported from {source}; set text_agent_path "
                    f"before the first import (or run in a fresh process)"
                )
        if kind == "crafter":
            from crafter_agent.src.vlm import prompts
        elif self.task_text_protocol:
            prompts = sys.modules[__name__]
        elif self.mini:
            from vlm_miniworld_lora_ppo import nav_prompts as prompts
        else:
            from text_agent.agent import prompts
        self.prompts = prompts
        self.source_path = inspect.getfile(prompts)
        self.source_sha256 = hashlib.sha256(Path(self.source_path).read_bytes()).hexdigest()

    def logit_state(self):
        """Prefill text and the three single-token action ids the actor may emit."""
        if not hasattr(self, '_logit_state'):
            from vlm_miniworld_lora_ppo.nav_prompts import ACTOR_JSON_PREFILL, ACTION_WORDS
            prefill = self.cfg.action_prefill or ACTOR_JSON_PREFILL
            ids = [int(x) for x in self.cfg.action_token_ids] if self.cfg.action_token_ids else None
            if ids is None:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(self.cfg.action_tokenizer_path)
                base = tok(prefill, add_special_tokens=False)['input_ids']
                ids = []
                for word in ACTION_WORDS:
                    for variant in (f' {word}', word):
                        enc = tok(prefill + variant, add_special_tokens=False)['input_ids']
                        if len(enc) == len(base) + 1 and tok.decode([enc[-1]]).strip().upper() == word:
                            ids.append(int(enc[-1]))
                            break
                    else:
                        raise RuntimeError(f'action {word!r} is not one token after the prefill')
            self._logit_state = {'prefill': prefill, 'ids': ids, 'words': list(ACTION_WORDS)}
        return self._logit_state

    def actor_options(self):
        """Constrained single-token sampling with logprobs for the logit mode."""
        from dataclasses import replace
        if not (self.mini and self.cfg.action_mode == 'logit'):
            return self.cfg.actor
        state = self.logit_state()
        extra = {**self.cfg.actor.extra_body,
                 'allowed_token_ids': list(state['ids']),
                 'logprobs': True,
                 # v0.24's HTTP chat schema does not forward logprob_token_ids.
                 # Exact PPO scores use PPORolloutGraph + the native sampler.
                 'top_logprobs': 64,
                 'continue_final_message': True,
                 'add_generation_prompt': False}
        return replace(self.cfg.actor, max_tokens=1, thinking=False, extra_body=extra)

    def has_candidate_scores(self, generation):
        if not (self.mini and self.cfg.action_mode == 'logit'):
            return False
        logprobs = generation.get('logprobs') or {}
        if not isinstance(logprobs, dict):
            return False
        content = logprobs.get('content') or []
        if len(content) != 1:
            return False
        scores = {item.get('token', '').strip().upper(): item.get('logprob')
                  for item in content[0].get('top_logprobs', [])}
        import math
        return all(isinstance(scores.get(word), (int, float)) and math.isfinite(scores[word])
                   for word in self.logit_state()['words'])

    def _frames(self, archive, start, end):
        from vlm_miniworld_lora_ppo.nav_history import Frame
        frames, paths = [], []
        entries = archive.prompt_frames(start, end)
        for index, (array, sha1) in zip(range(start, end + 1), entries):
            path = archive.read_observation(index)['public']['frame_path']
            frames.append(Frame(index, array, sha1))
            paths.append(path)
        return frames, paths

    def _mini_semantics(self, state):
        if self.minigrid:
            return ("LEFT and RIGHT each turn 90 degrees in place. FORWARD advances one grid tile "
                    "when the tile ahead is open. It stays in place when blocked. Reach the green goal tile.")
        env_cfg = (state.get('spec') or {}).get('options', {}).get('env_config', {})
        if env_cfg.get('action_mode') != 'junction':
            return None
        from vlm_miniworld_lora_ppo.nav_prompts import action_semantics
        return action_semantics(float(env_cfg.get('turn_step_deg', 45.0)),
                                float(env_cfg.get('forward_step', 1.0)), 'junction',
                                room_step=bool(env_cfg.get('room_step', False)))

    def actor(self, archive, state, repair=None):
        step = state['step']
        snapshot = (state['memory_snapshot'] if self.cfg.memory_enabled and
                    self.cfg.memory_representation == 'structured' else None)
        if self.task_text_protocol:
            history = []
            for i in range(max(0, step - self.cfg.window + 1), step):
                text = archive.read_observation(i)['public']['text']
                action = archive.read_transition(i)['action']
                history.append(f'Observation {i}: {text}\nExecuted: {action}')
            public = state['observation']
            content = '\n'.join([state['task_text'], *history, f'Current observation: {public["text"]}'])
            if self.cfg.action_mode == 'admissible_exact' and public.get('admissible'):
                content += '\nAvailable commands:\n' + '\n'.join(public['admissible'])
            if repair:
                content += '\nThe previous reply was invalid. Return exactly one JSON action.'
            messages = [{'role': 'system', 'content': 'Complete the given task using observed evidence. '
                         'Return exactly one JSON object with a string field named "action".'},
                        {'role': 'user', 'content': content}]
            return messages, messages
        if self.mini:
            semantics = self._mini_semantics(state)
            from vlm_miniworld_lora_ppo.nav_history import Window
            start = max(0, step - self.cfg.window + 1)
            frames, paths = self._frames(archive, start, step)
            traces = [archive.read_transition(i) for i in range(start, step)]
            window = Window(start, tuple(frames), tuple(t['action'] for t in traces),
                tuple(archive.read_observation(i + 1)['public'].get('feedback') for i in range(start, step)))
            repair_text = repair.get('text') if isinstance(repair, dict) else repair
            task = state['task_text']
            if state.get('observation', {}).get('navigation_phase') == 'return':
                task += ' The demonstration is complete. Navigate back to its starting location.'
            def encode(messages):
                image_paths = paths
                if self.cfg.memory_representation == 'egocentric_map':
                    from .egocentric_summary import attach_map
                    obs = archive.read_observation(step)['public']
                    meta = obs['summary_map']
                    if meta['through_step'] != step:
                        raise ValueError('map summary is stale for the current frame')
                    messages, image_paths = attach_map(
                        messages, paths, meta, obs['summary_map_path'])
                return archive.encode_images(messages, image_paths)
            if self.cfg.action_mode == 'logit':
                if repair is not None:
                    raise RuntimeError('logit action selection has no repair path')
                messages, _ = self.prompts.build_actor_messages(
                    window, snapshot, task, decision_prompt=self.cfg.decision_prompt,
                    thinking=False, actor_mode='logit', semantics=semantics)
                messages = messages + [{'role': 'assistant', 'content': self.logit_state()['prefill']}]
                return encode(messages)
            messages, _ = self.prompts.build_actor_messages(window, snapshot,
                task, repair=repair_text, decision_prompt=self.cfg.decision_prompt,
                thinking=self.cfg.actor.thinking, semantics=semantics,
                actor_mode=self.cfg.actor_mode)
            return encode(messages)
        from text_agent.contracts import Transition
        from text_agent.agent.render import render_recent
        start = max(0, step - self.cfg.window)
        history = [Transition(i + 1, t['action'], t['after']['text'])
                   for i in range(start, step) for t in [archive.read_transition(i)]]
        # Same empty-window text and scene as text_agent.agent.runner. v1 keeps the
# historical call shape so an older bundled text_agent still works.
        if self.cfg.prompt_version == 'v2':
            recent = render_recent(history, state['observation']['text'], self.cfg.window,
                                   empty_text="(no commands executed yet; the scene above "
                                              "is the current observation)")
        else:
            recent = render_recent(history, state['observation']['text'], self.cfg.window)
        admissible = state['observation'].get('admissible')
        commands = admissible if self.cfg.action_mode == 'admissible_exact' else None
        if self.cfg.action_mode == 'admissible_exact' and not commands:
            raise ValueError("admissible_exact requires a nonempty current command list")
        if self.cfg.prompt_version == 'v1':
            builder = (self.prompts.build_recovery_messages if repair is not None
                       else self.prompts.build_actor_messages)
            messages = builder(state['task_text'], recent, snapshot, commands)
            return messages, messages
        scene = archive.read_observation(0)['public']['text']
        if self.cfg.prompt_version == 'v3':
            builder = (self.prompts.build_recovery_messages if repair is not None
                       else self.prompts.build_actor_messages)
            if repair is not None:
                messages = builder(
                    state['task_text'], recent, snapshot, commands,
                    prompt_version='v3', scene=scene,
                    previous_text=repair.get('text', ''),
                    error_kind=repair.get('error', ''),
                )
            else:
                messages = builder(state['task_text'], recent, snapshot, commands,
                                   prompt_version='v3', scene=scene)
            return messages, messages
        menu = self._menu(admissible, state['task_text'], recent, scene)
        if repair is not None:
            messages = self.prompts.build_recovery_messages(
                state['task_text'], recent, snapshot, commands,
                prompt_version='v2', scene=scene,
                previous_text=repair.get('text', ''), error_kind=repair.get('error', ''),
                menu=menu,
            )
        else:
            messages = self.prompts.build_actor_messages(
                state['task_text'], recent, snapshot, commands,
                prompt_version='v2', scene=scene, menu=menu,
            )
        return messages, messages

    def _menu(self, admissible, task_text, recent, scene):
        if self.cfg.action_mode != 'admissible_menu':
            return None
        from text_agent.agent import menu as menu_mod
        focus = "\n".join([task_text, recent])
        selection = menu_mod.select(admissible, "\n".join([focus, scene]), focus)
        return menu_mod.render_selected(selection)

    def validate_action(self, final, state):
        if self.task_text_protocol:
            obj = strict_object(final)
            action = obj.get('action')
            if set(obj) != {'action'} or not isinstance(action, str) or not action.strip():
                raise ValueError('expected one nonempty action string')
            action = action.strip()
            if self.cfg.action_mode == 'admissible_exact' and action not in (state['observation'].get('admissible') or []):
                raise ValueError('action is outside the current command set')
            return action, {'action': action}
        if self.mini:
            if self.cfg.action_mode == 'logit':
                words = self.logit_state()['words']
                text = final.strip()
                word = next((w for w in words if text in {w, f' {w}'}), None)
                if word is None:
                    raise ActionWordError(f'constrained action slot returned {final!r}')
                return word, {'action': word, 'raw': final}
            if self.cfg.actor_mode == 'json_line':
                from vlm_miniworld_lora_ppo.nav_agent import parse_actor_reply
                payload, _, name, problems, *_ = parse_actor_reply(final, single_line=True)
                if payload is None or name is None or problems:
                    raise ValueError('; '.join(problems) or 'action missing')
                return name, payload
            obj = strict_object(final)
            import jsonschema
            schema = self.prompts.actor_output_schema(False, self.cfg.decision_prompt == 'decomposed', False)
            jsonschema.validate(obj, schema)
            return obj['action'], obj
        from text_agent.agent.parsing import parse_action
        commands = state['observation'].get('admissible') if self.cfg.action_mode == 'admissible_exact' else None
        # Parse the raw final text, not a re-serialized object, so v2 guards and
        # recovery error kinds match text_agent.agent.runner exactly.
        options = ({'strip_fence': True, 'reject_placeholder': True, 'normalize_admissible': True}
                   if self.cfg.prompt_version in {'v2', 'v3'} else {})
        action = parse_action(final, commands, **options)
        return action, {'action': action}

    def eligible_end(self, step):
        return max(0, step - self.cfg.window + (1 if self.mini else 0))

    def _nav_store(self, state):
        from vlm_miniworld_lora_ppo.nav_memory import MemoryStore, NavMemoryConfig
        cfg = NavMemoryConfig(window_frames=self.cfg.window, snapshot_bytes=self.cfg.memory_bytes,
            actor_max_new_tokens=self.cfg.actor.max_tokens,
            summarizer_max_new_tokens=self.cfg.summarizer.max_tokens)
        store = MemoryStore(cfg)
        if state['memory_snapshot'] is not None:
            store.snapshot = state['memory_snapshot']
        store.version = state['memory_version']
        store.used_ids = set(state['memory_used_ids'])
        return store

    def summary(self, archive, state, repair=None):
        start, end = state['memory_batch_range']
        if self.mini:
            store = self._nav_store(state)
            frames, paths = self._frames(archive, start, end)
            messages, _ = self.prompts.build_summarizer_messages(store.snapshot, store.allocation_hint(),
                frames, [archive.read_transition(i)['action'] for i in range(start, end)],
                start, end, store.cfg, state['task_text'], state['spec']['max_steps'],
                feedbacks=[archive.read_observation(i + 1)['public'].get('feedback') for i in range(start, end)],
                repair=repair, semantics=self._mini_semantics(state))
            return archive.encode_images(messages, paths)
        from text_agent.agent.memory import SNAPSHOT_SCHEMA
        traces = [{'step': i + 1, 'command': t['action'], 'observation': t['after']['text']}
                  for i in range(start, end) for t in [archive.read_transition(i)]]
        messages = self.prompts.build_memory_messages(state['task_text'], state['memory_snapshot'],
                                                      traces, SNAPSHOT_SCHEMA, self.cfg.memory_tokens)
        if repair is not None:
            messages += [{'role': 'user', 'content': 'Return only the corrected JSON object; no prose.'}]
        return messages, messages

    def accept_memory(self, final, state, patch=None):
        obj = strict_object(final) if patch is None else patch
        start, end = state['memory_batch_range']
        if self.mini:
            from vlm_miniworld_lora_ppo.nav_memory import Batch
            store = self._nav_store(state)
            candidate, _ = store.apply(obj, Batch(start, end))
            snapshot = store.commit(candidate)
            return snapshot, store.version, sorted(store.used_ids)
        from text_agent.agent.memory import validate_snapshot, snapshot_evidence_steps
        if obj.get('through_step') != end:
            raise ValueError("memory through_step must equal the requested batch end")
        allowed = set(range(start + 1, end + 1)) | snapshot_evidence_steps(state['memory_snapshot'])
        snapshot = validate_snapshot(obj, allowed, self.cfg.memory_tokens)
        return snapshot, state['memory_version'] + 1, []

    def sanitize_memory(self, final, state):
        from .memory_sanitize import sanitize_patch
        obj = strict_object(final)
        return sanitize_patch(obj, state['memory_snapshot'],
                              state['memory_batch_range'], state['memory_used_ids'])
