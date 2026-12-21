"""OpenAI-compatible chat client with thread-local sessions.

Network retries happen at the request level only. The caller must never re-run an
environment step because of a transport error.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import requests

from ..contracts import GenerationResult


class InferenceError(RuntimeError):
    pass


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout_s: float = 600.0,
        retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.retries = retries
        self._local = threading.local()

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update({"Content-Type": "application/json"})
            self._local.session = session
        return session

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def models(self) -> list[str]:
        response = self._session().get(
            f"{self.base_url}/models", headers=self._headers(), timeout=30
        )
        response.raise_for_status()
        payload = response.json()
        return [item.get("id", "") for item in payload.get("data", [])]

    def wait_until_ready(self, timeout_s: float = 900.0, interval_s: float = 5.0) -> list[str]:
        deadline = time.monotonic() + timeout_s
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                return self.models()
            except Exception as exc:  # noqa: BLE001 - readiness probe
                last_error = exc
                time.sleep(interval_s)
        raise InferenceError(f"server not ready after {timeout_s}s: {last_error}")

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None = None,
        chat_template_kwargs: dict | None = None,
        extra_body: dict | None = None,
        reasoning_split: str = "none",
        reasoning_field: str = "reasoning_content",
    ) -> GenerationResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = seed
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
        for key, value in (extra_body or {}).items():
            payload.setdefault(key, value)

        last_error: Exception | None = None
        started = time.monotonic()
        for attempt in range(self.retries + 1):
            try:
                response = self._session().post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                    timeout=self.timeout_s,
                )
                if response.status_code >= 500:
                    raise InferenceError(f"HTTP {response.status_code}: {response.text[:400]}")
                if response.status_code >= 400:
                    raise InferenceError(
                        f"HTTP {response.status_code} (non-retryable): {response.text[:800]}"
                    )
                data = response.json()
                latency_ms = (time.monotonic() - started) * 1000.0
                return self._parse_response(data, latency_ms, reasoning_split, reasoning_field)
            except InferenceError as exc:
                message = str(exc)
                if "non-retryable" in message:
                    raise
                last_error = exc
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
            if attempt < self.retries:
                time.sleep(2.0 * (attempt + 1))
        raise InferenceError(f"chat request failed after retries: {last_error}")

    @staticmethod
    def _parse_response(
        data: dict,
        latency_ms: float,
        reasoning_split: str,
        reasoning_field: str,
    ) -> GenerationResult:
        choices = data.get("choices") or []
        if not choices:
            raise InferenceError(f"response has no choices: {str(data)[:400]}")
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = ""
        if reasoning_split == "field":
            reasoning = message.get(reasoning_field) or ""
        elif reasoning_split == "think_tag":
            # Prefer the server-side split; fall back to splitting the raw tags
            # when no reasoning parser is configured on the served backend.
            reasoning = message.get(reasoning_field) or ""
            if not reasoning:
                import re

                matches = list(re.finditer(r"</think(?:ing)?>|<｜end▁of▁thinking｜>", content))
                if matches:
                    last = matches[-1]
                    reasoning = content[: last.start()].replace(" thinking", "", 1).strip()
                    content = content[last.end() :].strip()
        usage = data.get("usage") or {}
        return GenerationResult(
            final_text=content,
            reasoning_text=reasoning,
            finish_reason=str(choice.get("finish_reason") or ""),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=latency_ms,
            raw={
                "model": data.get("model"),
                "usage": usage,
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens"
                ),
            },
        )
