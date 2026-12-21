from __future__ import annotations

import asyncio
import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from .config import Endpoint, GenerationOptions, RuntimeConfig


@dataclass(frozen=True)
class Lease:
    episode_id: str
    endpoint_name: str
    policy_version: str


class ReplicaRegistry:
    def __init__(self, endpoints: list[Endpoint]):
        self.endpoints = {e.name: e for e in endpoints}
        self.leases: dict[str, Lease] = {}

    def acquire(self, episode_id: str) -> Lease:
        if episode_id in self.leases:
            raise ValueError(f"episode already leased: {episode_id}")
        counts = Counter(x.endpoint_name for x in self.leases.values())
        name = min(self.endpoints, key=lambda n: counts[n] / self.endpoints[n].max_concurrency)
        lease = Lease(episode_id, name, self.endpoints[name].policy_version)
        self.leases[episode_id] = lease
        return lease

    def release(self, episode_id: str):
        self.leases.pop(episode_id, None)

    async def publish(self, name: str, version: str,
                      loader: Callable[[Endpoint, str], Awaitable[None]]):
        if any(x.endpoint_name == name for x in self.leases.values()):
            raise RuntimeError("cannot replace weights while episodes use this replica")
        endpoint = self.endpoints[name]
        await loader(endpoint, version)  # caller validates backend reload/cache invalidation
        endpoint.policy_version = version


@dataclass
class Request:
    messages: list[dict]
    audit_messages: list[dict]
    lease: Lease
    purpose: str
    options: GenerationOptions
    metadata: dict = field(default_factory=dict)


@dataclass
class Generation:
    final_text: str
    reasoning_text: str = ""
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    token_ids: Any = None
    logprobs: Any = None
    tool_calls: list | None = None


class HTTPTransport:
    """OpenAI-compatible vLLM/SGLang requests; retries never touch env.step."""

    def __init__(self, cfg: RuntimeConfig):
        self.retries = cfg.transport_retries
        self.unsupported_thinking = set()
        total = sum(e.max_concurrency for e in cfg.endpoints)
        self.client = httpx.AsyncClient(timeout=cfg.request_timeout_s,
            limits=httpx.Limits(max_connections=total, max_keepalive_connections=total))

    async def ready(self, endpoint):
        response = await self.client.get(endpoint.base_url.rstrip('/') + '/models',
            headers={"Authorization": "Bearer " + os.environ.get('OPENAI_API_KEY', 'EMPTY')})
        response.raise_for_status()
        models = [m['id'] for m in response.json().get('data', [])]
        if endpoint.model not in models:
            raise RuntimeError(f'{endpoint.name}: model {endpoint.model!r} not in served models {models}')
        return {'endpoint': endpoint.name, 'models': models}

    async def generate(self, endpoint: Endpoint, req: Request) -> Generation:
        body = dict(req.options.extra_body)
        body.update(model=endpoint.model, messages=req.messages,
                    max_tokens=req.options.max_tokens, temperature=req.options.temperature,
                    top_p=req.options.top_p, stream=False)
        body["chat_template_kwargs"] = {**body.get("chat_template_kwargs", {}),
                                       "enable_thinking": req.options.thinking}
        if endpoint.name in self.unsupported_thinking:
            body.pop("chat_template_kwargs", None)
        if req.options.seed is not None:
            body["seed"] = req.options.seed
        started = time.monotonic()
        for attempt in range(self.retries + 1):
            try:
                response = await self.client.post(endpoint.base_url.rstrip('/') + '/chat/completions',
                    json=body, headers={"Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "EMPTY")})
                if (response.status_code in {400, 422} and "chat_template_kwargs" in response.text
                        and "chat_template_kwargs" in body):
                    self.unsupported_thinking.add(endpoint.name)
                    body.pop("chat_template_kwargs")
                    response = await self.client.post(endpoint.base_url.rstrip('/') + '/chat/completions',
                        json=body, headers={"Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "EMPTY")})
                if response.status_code >= 500:
                    raise httpx.HTTPStatusError("server failure", request=response.request, response=response)
                response.raise_for_status()
                data = response.json()
                choice = data["choices"][0]
                message = choice["message"]
                final = message.get("content") or ""
                reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
                if not reasoning and '</think>' in final:
                    reasoning, final = final.rsplit('</think>', 1)
                    reasoning = reasoning.removeprefix('<think>').strip()
                    final = final.strip()
                usage = data.get("usage", {})
                return Generation(final, reasoning, choice.get("finish_reason", ""),
                    usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                    (time.monotonic() - started) * 1000,
                    choice.get("token_ids"), choice.get("logprobs"), message.get("tool_calls"))
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                    raise
                if attempt == self.retries:
                    raise
                await asyncio.sleep(min(2.0, 0.2 * (2 ** attempt)))
        raise AssertionError("unreachable")

    async def close(self):
        await self.client.aclose()


class AsyncBatcher:
    """Client microbatches concurrent HTTP calls; server does continuous GPU batching."""

    def __init__(self, cfg: RuntimeConfig, registry: ReplicaRegistry, transport):
        self.cfg, self.registry, self.transport = cfg, registry, transport
        self.queue = asyncio.Queue(maxsize=cfg.max_pending_requests)
        self.semaphores = {e.name: asyncio.Semaphore(e.max_concurrency) for e in cfg.endpoints}
        self.request_gate = asyncio.Semaphore(cfg.max_batch_size * cfg.max_inflight_batches)
        self.pump = None
        self.groups: set[asyncio.Task] = set()
        self.closed = False
        self.metrics = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                        "peak_inflight": 0, "requests_by_endpoint": {},
                        "microbatch_sizes": [], "queue_wait_ms": [], "purposes": {}, "errors": 0}
        self.inflight = 0

    async def submit(self, req: Request) -> Generation:
        if self.closed:
            raise RuntimeError("batcher is closed")
        if self.registry.leases.get(req.lease.episode_id) != req.lease:
            raise RuntimeError("request has no active matching policy lease")
        if self.pump is None:
            self.pump = asyncio.create_task(self._pump())
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((req, future, time.monotonic()))
        return await future

    async def _pump(self):
        while True:
            first = await self.queue.get()
            batch = [first]
            deadline = time.monotonic() + self.cfg.max_batch_wait_ms / 1000
            while len(batch) < self.cfg.max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), remaining))
                except asyncio.TimeoutError:
                    break
            self.metrics['microbatch_sizes'].append(len(batch))
            for item in batch:
                await self.request_gate.acquire()
                task = asyncio.create_task(self._guarded_one(item))
                self.groups.add(task)
                task.add_done_callback(self.groups.discard)

    async def _guarded_one(self, item):
        try:
            await self._one(item)
        finally:
            self.request_gate.release()

    async def _one(self, item):
        req, future, queued = item
        try:
            async with self.semaphores[req.lease.endpoint_name]:
                if future.cancelled():
                    return
                endpoint = self.registry.endpoints[req.lease.endpoint_name]
                if endpoint.policy_version != req.lease.policy_version:
                    raise RuntimeError("policy changed during rollout")
                self.metrics["queue_wait_ms"].append((time.monotonic() - queued) * 1000)
                self.inflight += 1
                self.metrics['peak_inflight'] = max(self.metrics['peak_inflight'], self.inflight)
                try:
                    result = await self.transport.generate(endpoint, req)
                finally:
                    self.inflight -= 1
                endpoints = self.metrics['requests_by_endpoint']
                endpoints[endpoint.name] = endpoints.get(endpoint.name, 0) + 1
                self.metrics["requests"] += 1
                self.metrics["prompt_tokens"] += result.prompt_tokens
                self.metrics["completion_tokens"] += result.completion_tokens
                purposes = self.metrics["purposes"]
                purposes[req.purpose] = purposes.get(req.purpose, 0) + 1
                if not future.done():
                    future.set_result(result)
        except Exception as exc:
            self.metrics["errors"] += 1
            if not future.done():
                future.set_exception(exc)
        finally:
            self.queue.task_done()

    async def drain(self):
        await self.queue.join()
        if self.groups:
            await asyncio.gather(*list(self.groups))

    async def close(self):
        await self.drain()
        self.closed = True
        if self.pump:
            self.pump.cancel()
            await asyncio.gather(self.pump, return_exceptions=True)
        await self.transport.close()


class ScriptedTransport:
    """Deterministic transport for local graph and server-free integration checks."""

    def __init__(self, response: Callable[[Request], str], delay_s: float = 0.0):
        self.response, self.delay_s = response, delay_s
        self.active = self.peak_active = 0

    async def generate(self, endpoint, req):
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        try:
            await asyncio.sleep(self.delay_s)
            value = self.response(req)
            return value if isinstance(value, Generation) else Generation(value, prompt_tokens=10, completion_tokens=5)
        finally:
            self.active -= 1

    async def close(self):
        pass
