import argparse
import asyncio
from dataclasses import replace
from pathlib import Path

import httpx

from ..artifacts import write_json
from ..config import Endpoint, GenerationOptions, RuntimeConfig
from ..inference import AsyncBatcher, HTTPTransport, ReplicaRegistry, Request
from .adapters import minigrid, scienceworld
from .prompts import PROMPT_VARIANTS
from .writer import Settings, SummaryWriter


class GatewayGenerator:
    """Structured-output request sender with a prompt-only fallback.

    ``auto`` starts with constrained JSON decoding and downgrades once if the
    served backend rejects the structured-output field, so one unsupported model
    does not fail the whole scale run. Every write keeps the schema in the system
    prompt regardless, and the writer still validates and repairs the reply.
    """

    def __init__(self, batcher, lease, backend, max_tokens, structured="auto"):
        if backend not in {"vllm", "sglang"}:
            raise ValueError("structured generation is configured for vllm and sglang")
        if structured not in {"auto", "on", "off"}:
            raise ValueError("structured must be auto, on or off")
        self.batcher, self.lease = batcher, lease
        self.backend, self.max_tokens = backend, max_tokens
        self.requested = structured
        self.mode = "prompt_only" if structured == "off" else "structured"
        self.fallbacks = 0
        self.options = GenerationOptions(max_tokens=max_tokens)

    def _body(self, schema):
        if self.mode == "prompt_only":
            return {}
        if self.backend == "sglang":
            return {"response_format": {"type": "json_schema",
                    "json_schema": {"name": "observation_patch", "schema": schema, "strict": True}}}
        return {"structured_outputs": {"json": schema}}

    async def __call__(self, messages, schema):
        # Store text-only audit messages to avoid duplicating image blobs.
        audit = [
            {**message, "content": [item for item in message["content"] if item["type"] != "image_url"]}
            if isinstance(message["content"], list) else message for message in messages
        ]
        while True:
            body = self._body(schema)
            request = Request(messages, audit, self.lease, "episodic_summary",
                              replace(self.options, extra_body=body))
            try:
                return await self.batcher.submit(request)
            except httpx.HTTPStatusError as exc:
                retryable = (self.requested == "auto" and body
                             and exc.response.status_code in {400, 404, 422})
                if not retryable:
                    raise
                self.mode = "prompt_only"
                self.fallbacks += 1


async def summarize(trace, *, endpoint, model, revision, backend="vllm",
                    settings=None, max_tokens=1536, event=(), focus="",
                    evidence=(), structured="auto"):
    settings = settings or Settings()
    endpoint = Endpoint("writer", endpoint, model, backend=backend,
                        policy_version=revision)
    config = RuntimeConfig([endpoint])
    registry = ReplicaRegistry(config.endpoints)
    lease = registry.acquire(trace.episode_id)
    batcher = AsyncBatcher(config, registry, HTTPTransport(config))
    try:
        model_generate = GatewayGenerator(batcher, lease, backend, max_tokens, structured)
        result = await SummaryWriter(model_generate, settings).run(
            trace, event_steps=event, focus=focus, extra_evidence=evidence)
        result["inference_metrics"] = batcher.metrics
        result["structured_output"] = {"requested": model_generate.requested,
                                       "used": model_generate.mode,
                                       "fallbacks": model_generate.fallbacks}
    finally:
        await batcher.close()
        registry.release(trace.episode_id)
    return result


async def _run(args):
    if args.domain == "scienceworld":
        trace = scienceworld(args.source, with_commands=args.with_commands)
    else:
        trace = minigrid(args.source, args.episode, goal=args.goal, view=args.view)
    settings = Settings(args.interval, args.max_frames, slot_facts=args.slot_facts,
                        unknown_reserve=args.unknown_reserve, prompt_version=args.prompt_version)
    result = await summarize(
        trace, endpoint=args.endpoint, model=args.model, revision=args.revision,
        backend=args.backend, settings=settings, max_tokens=args.max_tokens,
        event=args.event, focus=args.focus, evidence=args.evidence,
        structured=args.structured)
    result["writer"] = {"model": args.model, "revision": args.revision,
                        "prompt_version": settings.prompt_version,
                        "schema_version": 1, "interval": args.interval,
                        "max_frames": args.max_frames, "view": args.view if args.domain == "minigrid" else "text",
                        "with_commands": args.with_commands if args.domain == "scienceworld" else False,
                        "slot_facts": args.slot_facts, "unknown_reserve": args.unknown_reserve,
                        "max_tokens": args.max_tokens, "event_steps": args.event,
                        "reinspection_question": args.focus, "extra_evidence": args.evidence,
                        "structured_output": result["structured_output"]}
    write_json(args.output, result)
    return 1 if not all(write["committed"] for write in result["writes"]) else 0


def main():
    parser = argparse.ArgumentParser(description="Write structured memory from one existing public trace.")
    parser.add_argument("domain", choices=("scienceworld", "minigrid"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--backend", choices=("vllm", "sglang"), default="vllm")
    parser.add_argument("--episode", type=int, help="Episode index in a MiniGrid env_*.jsonl")
    parser.add_argument("--goal", default="Reach the goal tile.")
    parser.add_argument("--view", choices=("rgb", "assisted"), default="rgb")
    parser.add_argument("--with-commands", action="store_true")
    parser.add_argument("--interval", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=4)
    parser.add_argument("--slot-facts", type=int, default=32)
    parser.add_argument("--unknown-reserve", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--structured", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--prompt-version", choices=PROMPT_VARIANTS, default="state_v1")
    parser.add_argument("--event", type=int, action="append", default=[])
    parser.add_argument("--focus", default="")
    parser.add_argument("--evidence", type=int, action="append", default=[])
    args = parser.parse_args()
    if args.domain == "minigrid" and args.episode is None:
        parser.error("MiniGrid requires --episode")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.output.exists():
        parser.error("--output already exists; choose a fresh path")
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
