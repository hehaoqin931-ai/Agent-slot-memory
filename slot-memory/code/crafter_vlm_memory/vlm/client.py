"""OpenAI-compatible chat client plus a deterministic Mock client for CI."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

TEXT_MARKERS = {
    'mem0_extract': '## PROMPT_KIND: mem0_extract',
    'mem0_crud': '## PROMPT_KIND: mem0_crud',
    'memorybank_summary': '## PROMPT_KIND: memorybank_summary',
    'hipporag_triples': '## PROMPT_KIND: hipporag_triples',
    'reflexion': '## PROMPT_KIND: reflexion',
}


class OpenAICompatibleClient:
    """Minimal stdlib HTTP client for /v1/chat/completions endpoints."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = 'EMPTY',
        timeout_s: float = 120.0,
        default_temperature: float = 0.2,
        default_max_tokens: int = 400,
        max_transport_attempts: int = 3,
        enable_thinking: Optional[bool] = None,
    ):
        if not base_url:
            raise ValueError('vlm.base_url is required for the real client')
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key or 'EMPTY'
        self.timeout_s = float(timeout_s)
        self.default_temperature = float(default_temperature)
        self.default_max_tokens = int(default_max_tokens)
        self.max_transport_attempts = max(1, int(max_transport_attempts))
        self.enable_thinking = enable_thinking

    def chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            'model': self.model,
            'messages': messages,
            'max_tokens': int(max_tokens if max_tokens is not None else self.default_max_tokens),
            'temperature': float(self.default_temperature if temperature is None else temperature),
        }
        if json_mode:
            payload['response_format'] = {'type': 'json_object'}
        if self.enable_thinking is not None:
            payload['chat_template_kwargs'] = {
                'enable_thinking': bool(self.enable_thinking),
            }
        url = f'{self.base_url}/chat/completions'
        body = json.dumps(payload).encode('utf-8')
        start = time.perf_counter()
        last_error: Optional[Exception] = None
        data = None
        for attempt in range(self.max_transport_attempts):
            request = urllib.request.Request(
                url, data=body, method='POST',
                headers={
                    'Content-Type': 'application/json',
                    'Authorization': f'Bearer {self.api_key}',
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    data = json.loads(response.read().decode('utf-8'))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode('utf-8', errors='replace')[:800]
                last_error = RuntimeError(f'VLM HTTP {exc.code}: {detail}')
                retryable = exc.code in (408, 409, 429, 500, 502, 503, 504)
                if not retryable or attempt >= self.max_transport_attempts - 1:
                    raise last_error from exc
            except Exception as exc:  # URLError, timeout, connection reset, invalid JSON
                last_error = exc
                if attempt >= self.max_transport_attempts - 1:
                    raise RuntimeError(f'VLM request failed: {exc}') from exc
            time.sleep(min(2.0 * (attempt + 1), 10.0))
        if data is None:
            raise RuntimeError(f'VLM request failed: {last_error}')
        latency_ms = (time.perf_counter() - start) * 1000.0
        choices = data.get('choices') or []
        content = ''
        if choices:
            message = choices[0].get('message') or {}
            content = message.get('content') or ''
            if isinstance(content, list):
                content = ''.join(
                    part.get('text', '') for part in content if isinstance(part, dict)
                )
        usage = data.get('usage') or {}
        return {
            'content': str(content),
            'prompt_tokens': int(usage.get('prompt_tokens') or 0),
            'completion_tokens': int(usage.get('completion_tokens') or 0),
            'latency_ms': float(latency_ms),
        }

    def chat_text(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        messages = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': prompt})
        return self.chat(messages, max_tokens=max_tokens, temperature=temperature)['content']


def _flatten_messages(messages: List[Dict[str, Any]]) -> str:
    chunks = []
    for message in messages or []:
        content = message.get('content')
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get('type') == 'text':
                    chunks.append(str(item.get('text', '')))
                elif isinstance(item, str):
                    chunks.append(item)
    return '\n'.join(chunks)


def _mock_decision(text: str) -> str:
    match = re.search(r'Step:\s*(\d+)', text)
    step = int(match.group(1)) if match else 0
    cycle = ('move_right', 'move_down', 'move_left', 'move_up', 'do', 'noop')
    action = cycle[step % len(cycle)]
    payload = {
        'memory_check': 'None applicable' if '<RETRIEVED_MEMORY>' not in text else 'Checked retrieved memory.',
        'precondition_check': f'Action {action} is available.',
        'current_subgoal': 'Collect wood and survive.',
        'reasoning': 'Deterministic mock policy choice.',
        'action_name': action,
    }
    return json.dumps(payload, ensure_ascii=False)


def _mock_mem0_extract(text: str) -> str:
    event_match = re.search(r'Verified event:\s*(.+)', text)
    event = event_match.group(1).strip() if event_match else 'observed event'
    lowered = event.lower()
    if 'damage' in lowered or 'blocked' in lowered or 'failed' in lowered or 'no effect' in lowered:
        category, scope = 'failure_lesson', 'semantic'
    elif 'crafted' in lowered or 'placed' in lowered:
        category, scope = 'crafting_rule', 'semantic'
    elif 'collected' in lowered or 'moved' in lowered:
        category, scope = 'spatial_resource', 'episodic'
    else:
        category, scope = 'goal_state', 'episodic'
    facts = [{'text': f'Event: {event}', 'category': category, 'scope': scope}]
    return json.dumps({'facts': facts}, ensure_ascii=False)


def _mock_mem0_crud(text: str) -> str:
    cand_match = re.search(r'CANDIDATE:\s*(.+)', text)
    candidate = cand_match.group(1).strip() if cand_match else ''
    cat_match = re.search(r'CATEGORY:\s*(\S+)', text)
    scope_match = re.search(r'SCOPE:\s*(\S+)', text)
    category = cat_match.group(1) if cat_match else 'goal_state'
    scope = scope_match.group(1) if scope_match else 'episodic'
    existing = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('- ') and ' | ' in line:
            mem_id, content = line[2:].split(' | ', 1)
            existing.append((mem_id.strip(), content.strip()))
    for mem_id, content in existing:
        if content == candidate:
            return json.dumps({'operations': [{'op': 'NOOP', 'target_id': mem_id}]})
    return json.dumps({'operations': [{
        'op': 'ADD', 'text': candidate, 'category': category, 'scope': scope,
    }]}, ensure_ascii=False)


def _mock_memorybank_summary(text: str) -> str:
    lines = [line.strip('- ').strip() for line in text.splitlines()
             if line.strip().startswith('- ')]
    tail = '; '.join(lines[-3:]) if lines else 'no recent events'
    return f'Stage summary of recent events: {tail}'


def _mock_reflexion(text: str) -> str:
    mode_match = re.search(r'MODE:\s*(\w+)', text)
    mode = mode_match.group(1) if mode_match else 'episode'
    if mode == 'merge':
        rules = [
            {'type': 'Avoid', 'text': 'Avoid repeating ineffective or blocked actions.'},
            {'type': 'Strategy', 'text': 'Gather wood first, then craft a table and pickaxe.'},
            {'type': 'Strategy', 'text': 'Eat and drink before vitals reach zero.'},
        ]
    elif mode == 'online':
        rules = [
            {'type': 'Avoid', 'text': 'Avoid repeating the same ineffective action sequence.'},
        ]
    else:
        rules = [
            {'type': 'Avoid', 'text': 'Avoid repeating blocked moves or failed crafts without resources.'},
            {'type': 'Avoid', 'text': 'Avoid dying with zero food, drink or energy.'},
            {'type': 'Strategy', 'text': 'Collect wood and stone early to build a table and pickaxe.'},
            {'type': 'Strategy', 'text': 'Keep health, food, drink and energy above zero before exploring.'},
            {'type': 'Strategy', 'text': 'Use do on adjacent resources and craft tools only with materials.'},
        ]
    return json.dumps({'rules': rules}, ensure_ascii=False)


class MockVLMClient:
    """Deterministic offline client for zero-cost CI and acceptance smoke tests."""

    def __init__(self, model: str = 'mock-vlm'):
        self.model = model
        self.calls: List[Dict[str, Any]] = []

    def chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> Dict[str, Any]:
        text = _flatten_messages(messages)
        start = time.perf_counter()
        if TEXT_MARKERS['mem0_extract'] in text:
            content = _mock_mem0_extract(text)
        elif TEXT_MARKERS['mem0_crud'] in text:
            content = _mock_mem0_crud(text)
        elif TEXT_MARKERS['memorybank_summary'] in text:
            content = _mock_memorybank_summary(text)
        elif TEXT_MARKERS['hipporag_triples'] in text:
            content = json.dumps({'triples': []})
        elif TEXT_MARKERS['reflexion'] in text:
            content = _mock_reflexion(text)
        else:
            content = _mock_decision(text)
        latency_ms = (time.perf_counter() - start) * 1000.0
        prompt_tokens = max(1, len(text) // 4)
        completion_tokens = max(1, len(content) // 4)
        self.calls.append({'messages': messages, 'content': content,
                           'prompt_tokens': prompt_tokens,
                           'completion_tokens': completion_tokens})
        return {
            'content': content,
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
            'latency_ms': latency_ms,
        }

    def chat_text(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        messages = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': prompt})
        return self.chat(messages, max_tokens=max_tokens, temperature=temperature)['content']


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort extraction of a JSON object from a model reply."""
    if not text:
        return None
    raw = text.strip()
    if raw.startswith('```'):
        raw = re.sub(r'^```[a-zA-Z]*\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw).strip()
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    start = raw.find('{')
    end = raw.rfind('}')
    if start != -1 and end > start:
        try:
            value = json.loads(raw[start:end + 1])
            return value if isinstance(value, dict) else None
        except Exception:
            return None
    return None
