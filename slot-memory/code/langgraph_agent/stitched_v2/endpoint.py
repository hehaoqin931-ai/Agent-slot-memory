"""Opt-in vLLM/SGLang adapter. Simulator and label files never enter requests."""
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import tempfile

from PIL import Image

from ..config import Endpoint, GenerationOptions, RuntimeConfig
from ..episodic_summary.contracts import Observation, Receipt, Trace
from ..episodic_summary.writer import Settings, SummaryWriter, empty_memory
from ..inference import HTTPTransport, Lease, Request
from .evidence import commit_schemas, window_key
from .public import TASK, digest
from .report import atomic


class EndpointSession:
    def __init__(self, args, protocol):
        self.loop = asyncio.new_event_loop()
        self.replica = Endpoint("replica-0", os.environ[args.endpoint_env], args.endpoint_model,
                                backend=args.backend, policy_version=protocol["model"]["checkpoint"])
        self.transport = HTTPTransport(RuntimeConfig(endpoints=[self.replica]))
        self.lease = Lease("stitched-v2", self.replica.name, self.replica.policy_version)
        self.seed = protocol["model"]["inference_seed"]
        self.identity = writer_identity(args, protocol)
        try:
            self.loop.run_until_complete(self.transport.ready(self.replica))
        except BaseException:
            self.close()
            raise

    def generate(self, messages, purpose, options):
        return self.transport.generate(self.replica, Request(messages, [], self.lease, purpose, options))

    def actor(self, request):
        images = iter(request["frames"])
        messages = []
        for message in request["messages"]:
            content = message["content"]
            if isinstance(content, list):
                entries = []
                for item in content:
                    if item["type"] == "image":
                        stream = io.BytesIO()
                        Image.fromarray(next(images)).save(stream, format="PNG")
                        url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
                        item = {"type": "image_url", "image_url": {"url": url}}
                    entries.append(item)
                content = entries
            messages.append(dict(message, content=content))
        if next(images, None) is not None:
            raise ValueError("Actor prompt left frames unused")
        options = GenerationOptions(max_tokens=request.get("max_tokens", 64), temperature=0,
                                    seed=self.seed, extra_body=request.get("extra_body", {}))
        result = self.loop.run_until_complete(self.generate(messages, "actor", options))
        return dict(text=result.final_text if result.finish_reason == "stop" else "",
                    **({"raw_text": result.final_text, "logprobs": result.logprobs}
                       if request.get("diagnostics") else {}),
                    finish_reason=result.finish_reason, prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens, latency_ms=result.latency_ms,
                    replica=self.replica.name)

    def writer(self, scope, demo, frames, start, end):
        with tempfile.TemporaryDirectory(prefix="stitched-writer-") as temp:
            observations = []
            for i, obs in enumerate(demo[:end+1]):
                path = Path(temp) / f"{obs.rgb}.png"
                if start <= i <= end and not path.exists():
                    Image.fromarray(frames[obs.rgb]).save(path)
                observations.append(Observation(index=i, image=path))
            terminal = end == len(demo)-1
            receipts = [Receipt(action=o.action, feedback=json.dumps(
                dict(result=o.feedback, **({"landmark": "target_beacon"} if o.beacon else {}))),
                done=terminal and i==end, terminated=terminal and i==end)
                        for i,o in enumerate(demo[1:end+1], 1)]
            trace = Trace(episode_id=digest(scope), domain="minigrid", goal=TASK,
                          observations=observations, actions=receipts, complete=terminal)
            generations = []

            async def generate(messages, schema):
                body = ({"response_format": {"type": "json_schema", "json_schema": {
                    "name": "observation_patch", "schema": schema, "strict": True}}}
                    if self.replica.backend == "sglang" else {"structured_outputs": {"json": schema}})
                options = GenerationOptions(max_tokens=1536, temperature=0, seed=self.seed, extra_body=body)
                result = await self.generate(messages, "slot_writer", options)
                generations.append(result)
                return result

            writer = SummaryWriter(generate, Settings(prompt_version="landmark_schema_v3",
                                   max_frames=end-start+1))
            result = self.loop.run_until_complete(writer.write_window(trace, start, end, empty_memory()))
            if not generations:
                # The Writer isolates transport failures and returns a rejected patch.
                # A failed network request is recoverable and must not poison the cache.
                raise RuntimeError(f"Writer transport did not produce a response: {result.get('error')}")
            return dict(start=start, end=end, written_at=end, accepted=result["committed"],
                        reason=result["error"] or None, patch=result["patch"] if result["committed"] else None,
                        raw=[g.final_text for g in generations], evidence_ids=sorted(result["allowed"]),
                        tokens=sum(g.prompt_tokens+g.completion_tokens for g in generations),
                        latency_ms=sum(g.latency_ms for g in generations), replica=self.replica.name)

    def close(self):
        self.loop.run_until_complete(self.transport.close())
        self.loop.close()


def writer_identity(args, protocol):
    from ..episodic_summary import writer, prompts, landmark_prompt
    return dict(model=args.endpoint_model or args.writer_model, revision=protocol["model"]["checkpoint"],
                seed=protocol["model"]["inference_seed"], backend=args.backend,
                template="landmark_schema_v3", max_tokens=1536, temperature=0, batch=4,
                source_digest=digest([Path(m.__file__).read_text() for m in (writer, prompts, landmark_prompt)]))


def get_writes(args, key, demos, frames, endpoint, *, role="demo"):
    result = []
    identity = args.writer_identity
    for d, demo in enumerate(demos):
        windows = []
        for start in range(0, len(demo), 4):
            end = min(start+3, len(demo)-1)
            scope = (*key, f"{role}{d+1}")
            checksum = window_key(scope, demo, start, end, identity)
            path = args.writer_cache / f"{checksum}.json"
            hit = path.exists()
            if hit:
                record = json.loads(path.read_text())
                if record["digest"] != checksum or record["writer"] != identity:
                    raise ValueError("Writer cache identity mismatch")
                entry = record["entry"]
                if record["content_digest"] != digest(entry):
                    raise ValueError("Writer cache contents changed")
            elif endpoint is None:
                raise FileNotFoundError(f"Writer cache missing for {scope} {start}:{end}")
            else:
                entry = endpoint.writer(scope, demo, frames, start, end)
                schemas = commit_schemas(demo, [entry])
                entry.update(window_digest=checksum, writer_digest=digest(identity),
                             valid_field_mask=[sorted(k for k,v in (s or {}).items() if v)
                                               for s in schemas[start:end+1]])
                atomic(path, json.dumps(dict(digest=checksum, writer=identity,
                                             content_digest=digest(entry), entry=entry)))
            windows.append(dict(entry, hit=hit))
        result.append(windows)
    return result
