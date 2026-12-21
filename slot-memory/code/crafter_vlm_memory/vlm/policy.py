"""Multimodal decision policy with JSON validation, retries and noop fallback."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..core.schemas import (
    CRAFTER_ACTIONS,
    ActionDecision,
    RecallResult,
    StepObservation,
)
from .client import extract_json_object
from .prompts import build_decision_messages

REQUIRED_KEYS = (
    'memory_check', 'precondition_check', 'current_subgoal', 'reasoning', 'action_name',
)


class VLMPolicy:
    def __init__(self, client: Any, config: Optional[Dict[str, Any]] = None):
        config = config or {}
        self.client = client
        self.temperature = float(config.get('temperature', 0.2))
        self.max_tokens = int(config.get('max_tokens', 400))
        self.max_retries = int(config.get('max_retries', 2))

    def decide(
        self,
        obs: StepObservation,
        recall_result: RecallResult,
        prev_subgoal: str,
    ) -> ActionDecision:
        messages = build_decision_messages(obs, recall_result, prev_subgoal)
        attempts = self.max_retries + 1
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_latency_ms = 0.0
        last_error = ''
        last_raw = ''
        response: Dict[str, Any] = {}
        for attempt in range(attempts):
            try:
                response = self.client.chat(
                    messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            except Exception as exc:
                last_error = f'client error: {exc}'
                if attempt < attempts - 1:
                    continue
                break
            total_prompt_tokens += int(response.get('prompt_tokens', 0) or 0)
            total_completion_tokens += int(response.get('completion_tokens', 0) or 0)
            total_latency_ms += float(response.get('latency_ms', 0.0) or 0.0)
            raw = str(response.get('content', '') or '')
            last_raw = raw
            payload = extract_json_object(raw)
            if payload is None:
                last_error = 'reply is not a valid JSON object'
            else:
                missing = [key for key in REQUIRED_KEYS if key not in payload]
                action = payload.get('action_name')
                if missing:
                    last_error = f'missing keys: {missing}'
                elif not isinstance(action, str) or action.strip().lower() not in CRAFTER_ACTIONS:
                    last_error = f'invalid action_name: {action!r}'
                else:
                    action_name = action.strip().lower()
                    return ActionDecision(
                        action_name=action_name,
                        action_id=CRAFTER_ACTIONS.index(action_name),
                        current_subgoal=str(payload.get('current_subgoal', '') or ''),
                        memory_check=str(payload.get('memory_check', '') or ''),
                        precondition_check=str(payload.get('precondition_check', '') or ''),
                        reasoning=str(payload.get('reasoning', '') or ''),
                        raw_response=raw,
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        latency_ms=total_latency_ms,
                        parse_error=False,
                    )
            if attempt < attempts - 1:
                messages = list(messages) + [
                    {'role': 'assistant', 'content': raw},
                    {'role': 'user', 'content': (
                        f'Your previous reply was invalid: {last_error}. '
                        'Reply with ONLY a valid JSON object with exactly the keys '
                        f'{list(REQUIRED_KEYS)} and action_name from {CRAFTER_ACTIONS}.'
                    )},
                ]
        return ActionDecision(
            action_name='noop',
            action_id=CRAFTER_ACTIONS.index('noop'),
            current_subgoal=prev_subgoal or '',
            memory_check='',
            precondition_check='',
            reasoning=f'Fallback to noop after {attempts} invalid replies: {last_error}',
            raw_response=last_raw,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            latency_ms=total_latency_ms,
            parse_error=True,
        )
