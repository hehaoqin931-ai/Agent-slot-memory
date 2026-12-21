"""Exact TP=1 LoRA-target verification against the exported serving checkpoint.

Distribution deltas across two BF16 backends are not a weight-loading test:
changes in their numerical gap can dominate a small optimizer update. Compare
actual logical weights instead, including vLLM's packed projection matrices.
Unknown layouts fail closed; this verifier does not claim kernel equivalence.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re

import torch
from safetensors import safe_open

from .vlm_backend import resolve_model_runner


def _logical_name(name: str) -> str:
    match = re.search(r"(?:^|\.)(layers\.\d+\..+)$", name)
    if match is None:
        raise ValueError(f"unsupported LoRA target name: {name}")
    return match.group(1)


def _digest_tensor(digest, name, tensor):
    tensor = tensor.detach().cpu().contiguous()
    digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
    digest.update(tensor.view(torch.uint8).numpy().tobytes())


def _served_view(logical, expected_shape, params, checkpoint_shapes):
    """Map a checkpoint projection to its TP=1 served storage slice."""
    if logical in params:
        actual = params[logical]
        if tuple(actual.shape) != tuple(expected_shape):
            raise ValueError(f"served shape differs for {logical}: {tuple(actual.shape)} "
                             f"vs {expected_shape}")
        return actual, logical
    groups = (("q_proj", "k_proj", "v_proj", "qkv_proj"),
              ("gate_proj", "up_proj", "gate_up_proj"))
    for *parts, packed in groups:
        projection = logical.rsplit(".", 2)[-2]
        if projection not in parts:
            continue
        prefix = logical.rsplit(".", 2)[0]
        packed_name = f"{prefix}.{packed}.weight"
        if packed_name not in params:
            continue
        names = [f"{prefix}.{part}.weight" for part in parts]
        if any(name not in checkpoint_shapes for name in names):
            raise ValueError(f"missing checkpoint companion for {packed_name}")
        shapes = [checkpoint_shapes[name] for name in names]
        if any(len(shape) != 2 or shape[1] != expected_shape[1] for shape in shapes):
            raise ValueError(f"unsupported packed input dimensions for {packed_name}")
        packed_tensor = params[packed_name]
        shape = (sum(s[0] for s in shapes), expected_shape[1])
        if tuple(packed_tensor.shape) != shape:
            raise ValueError(f"unsupported packed shape for {packed_name}: "
                             f"{tuple(packed_tensor.shape)} vs {shape}")
        index = parts.index(projection)
        offset = sum(s[0] for s in shapes[:index])
        return packed_tensor[offset:offset + expected_shape[0]], packed_name
    raise ValueError(f"no served parameter for {logical}")


def verify_served_lora_weights(engine, weights_dir, targets) -> dict:
    """Stream all targets; exact dtype/value equality, content digests, no fallback.

    The before-reload call may report mismatches (the old version is expected).
    The after-reload call must report ``pass`` before the pending version commits.
    Only TP=1 unquantized direct or standard row-packed weights are supported.
    """
    targets = sorted(targets)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("exact weight verification needs unique nonempty LoRA targets")
    runner = resolve_model_runner(engine)
    model = getattr(runner, "model", None)
    if model is None or not hasattr(model, "named_parameters"):
        raise RuntimeError("served model parameters unavailable; refusing unverified reload")
    params = {}
    for name, parameter in model.named_parameters():
        if re.search(r"(?:^|\.)layers\.\d+\.", name):
            logical = _logical_name(name)
            if logical in params:
                raise ValueError(f"ambiguous served logical parameter: {logical}")
            params[logical] = parameter
    root = Path(weights_dir).resolve()
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        shards = sorted(root.glob("*.safetensors"))
        if len(shards) != 1:
            raise ValueError("checkpoint needs an index or exactly one safetensors shard")
        with safe_open(str(shards[0]), framework="pt", device="cpu") as shard:
            weight_map = {name: shards[0].name for name in shard.keys()}
    logical_keys = {}
    for name in weight_map:
        if re.search(r"(?:^|\.)layers\.\d+\.", name):
            logical = _logical_name(name)
            if logical in logical_keys:
                raise ValueError(f"ambiguous checkpoint logical parameter: {logical}")
            logical_keys[logical] = name
    expected_digest = hashlib.sha256()
    served_digest = hashlib.sha256()
    rows = []
    with ExitStack() as stack:
        readers = {}
        for filename in set(weight_map.values()):
            path = (root / filename).resolve()
            if not path.is_relative_to(root):
                raise ValueError("checkpoint shard escapes export directory")
            readers[filename] = stack.enter_context(
                safe_open(str(path), framework="pt", device="cpu"))
        shapes = {logical: tuple(readers[weight_map[key]].get_slice(key).get_shape())
                  for logical, key in logical_keys.items()}
        for target in targets:
            logical = _logical_name(target + ".weight")
            if logical not in logical_keys:
                raise ValueError(f"export missing LoRA target: {logical}")
            key = logical_keys[logical]
            expected = readers[weight_map[key]].get_tensor(key)
            actual, storage_name = _served_view(logical, expected.shape, params, shapes)
            actual = actual.detach().cpu().contiguous()
            equal = actual.dtype == expected.dtype and torch.equal(actual, expected)
            rows.append({"target": target, "served_storage": storage_name,
                         "shape": list(expected.shape), "equal": bool(equal)})
            _digest_tensor(expected_digest, logical, expected)
            _digest_tensor(served_digest, logical, actual)
    return {"pass": all(row["equal"] for row in rows), "targets": len(rows),
            "matched": sum(row["equal"] for row in rows), "tensor_parallel_size": 1,
            "expected_sha256": expected_digest.hexdigest(),
            "served_sha256": served_digest.hexdigest(), "rows": rows}
