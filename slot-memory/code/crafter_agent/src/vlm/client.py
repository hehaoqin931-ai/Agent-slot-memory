"""OpenAI-compatible text, image, and native tool requests."""
import asyncio
from dataclasses import dataclass
from time import perf_counter
import os

import httpx


RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}


@dataclass
class Reply:
    final_text: str = ""
    finish_reason: str = "stop"
    reasoning_text: str = ""
    tool_calls: list | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    reasoning_tokens: int | None = None


def split_reasoning(text, reasoning=""):
    text = text.strip()
    if "</think>" in text:
        hidden, text = text.rsplit("</think>", 1)
        reasoning = reasoning or hidden.removeprefix("<think>").strip()
    elif text.startswith("<think>"):
        reasoning = reasoning or text.removeprefix("<think>").strip()
        text = ""
    return text.strip(), reasoning


class VLMClient:
    def __init__(self, model, base_url, api_key=None, *, backend="openai", timeout=120,
                 transport=None, reply_observer=None, max_attempts=1, retry_backoff_s=2.0):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = api_key if api_key is not None else os.getenv("VLM_API_KEY", os.getenv("OPENAI_API_KEY", "EMPTY"))
        self.backend = backend
        self.thinking_param_supported = None
        self.reply_observer = reply_observer
        self.http = httpx.AsyncClient(timeout=timeout, transport=transport)
        self.max_attempts = max(1, int(max_attempts))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))

    @staticmethod
    def _retryable(error):
        if isinstance(error, httpx.HTTPStatusError):
            return error.response.status_code in RETRYABLE_STATUS_CODES
        if isinstance(error, httpx.TransportError):
            return True
        return isinstance(error, ValueError)

    async def _generate_once(self, body, headers, *, thinking, max_tokens, started):
        response = await self.http.post(self.url, json=body, headers=headers)
        if (response.status_code in {400, 422} and "chat_template_kwargs" in response.text
                and "chat_template_kwargs" in body):
            self.thinking_param_supported = False
            del body["chat_template_kwargs"]
            response = await self.http.post(self.url, json=body, headers=headers)
        response.raise_for_status()
        if "chat_template_kwargs" in body:
            self.thinking_param_supported = True
        data = response.json()
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("Chat response is missing its first completion")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("Chat completion is missing its message")
        final, reasoning = split_reasoning(message.get("content") or "",
            message.get("reasoning_content") or message.get("reasoning") or "")
        usage = data.get("usage") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        reply = Reply(final, choice.get("finish_reason", ""), reasoning, message.get("tool_calls"),
                      usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                      (perf_counter() - started) * 1000, completion_details.get("reasoning_tokens"))
        if self.reply_observer is not None:
            self.reply_observer({
                "thinking": thinking, "max_tokens": max_tokens,
                "thinking_token_budget": body.get("thinking_token_budget"),
                "finish_reason": reply.finish_reason, "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens, "reasoning_tokens": reply.reasoning_tokens,
                "has_reasoning": bool(reply.reasoning_text), "has_final_answer": bool(reply.final_text),
            })
        return reply

    async def _generate_with_retry(self, body, headers, *, thinking, max_tokens, started):
        for attempt in range(self.max_attempts):
            try:
                return await self._generate_once(
                    body, headers, thinking=thinking, max_tokens=max_tokens, started=started)
            except (httpx.HTTPStatusError, httpx.TransportError, ValueError) as error:
                if not self._retryable(error) or attempt + 1 >= self.max_attempts:
                    raise
                delay = min(self.retry_backoff_s * (2 ** attempt), 30.0)
                status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                print(f"VLM_TRANSPORT_RETRY attempt={attempt + 1}/{self.max_attempts} "
                      f"error={type(error).__name__} status={status} delay={delay:.1f}s",
                      flush=True)
                if delay:
                    await asyncio.sleep(delay)

    async def generate(self, messages, *, thinking, temperature, max_tokens, schema=None,
                       tools=None, tool_choice=None, thinking_token_budget=None):
        started = perf_counter()
        body = dict(model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if self.thinking_param_supported is not False:
            body["chat_template_kwargs"] = {"enable_thinking": thinking}
        if thinking and thinking_token_budget is not None and self.backend == "vllm":
            body["thinking_token_budget"] = thinking_token_budget
        if tools:
            body.update(tools=tools, tool_choice=tool_choice or "required")
        elif schema:
            if self.backend == "vllm":
                body["structured_outputs"] = {"json": schema}
            else:
                body["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "agent_decision", "schema": schema, "strict": self.backend == "openai" and "decision_type" not in schema.get("properties", {}),
                }}
        headers = {"Authorization": f"Bearer {self.key}"}
        return await self._generate_with_retry(
            body, headers, thinking=thinking, max_tokens=max_tokens, started=started)

    async def close(self):
        await self.http.aclose()


class MockTransport:
    """Deterministic in-process actor for local simulation and acceptance tests."""
    thinking_param_supported = True

    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    async def generate(self, messages, **options):
        request = {**options, "messages": messages}
        self.calls.append(request)
        result = self.respond(request)
        return result if isinstance(result, Reply) else Reply(final_text=result)

    async def close(self):
        pass
