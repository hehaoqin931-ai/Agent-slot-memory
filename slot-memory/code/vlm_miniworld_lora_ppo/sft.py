"""Action-token supervised fine-tuning on top of the Qwen3.5 LoRA actor."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import SftConfig
from .data import FRAME_KEY, FrameStore, split_of
from .policy import forward_grouped


@dataclass
class SftSample:
    refs: list
    actions: list[int]
    label: int
    episode: int
    step: int


def make_samples(records: list[dict], k: int, splits: dict | None = None,
                 split: str | None = "train") -> list[SftSample]:
    samples: list[SftSample] = []
    for record in records:
        if splits is not None and split is not None:
            pair = (tuple(record["start"]), tuple(record["goal"]))
            if split_of(pair, splits) != split:
                continue
        refs = record[FRAME_KEY]
        actions = record["actions"]
        for t, label in enumerate(actions):
            lo = max(0, t - k + 1)
            samples.append(SftSample(refs[lo:t + 1], actions[lo:t], int(label),
                                     int(record.get("episode", -1)), t))
    return samples


def _histories(samples: list[SftSample], store: FrameStore):
    return [([store.get(ref) for ref in sample.refs], sample.actions) for sample in samples]


def _batches(samples: list[SftSample], microbatch: int) -> list[list[SftSample]]:
    """Bucket by history length so no sample needs fake duplicate frames."""
    if microbatch <= 1:
        return [[sample] for sample in samples]
    buckets: dict[int, list[SftSample]] = {}
    for sample in samples:
        buckets.setdefault(len(sample.refs), []).append(sample)
    batches = []
    for length in sorted(buckets):
        group = buckets[length]
        for start in range(0, len(group), microbatch):
            batches.append(group[start:start + microbatch])
    return batches


def evaluate_samples(policy, samples: list[SftSample], store: FrameStore,
                     device: str, limit: int | None = None) -> dict:
    policy.model.eval()
    chosen = samples[:limit] if limit else samples
    correct = 0
    losses, entropies = [], []
    with torch.no_grad():
        for start in range(0, len(chosen), 8):
            batch = chosen[start:start + 8]
            out = forward_grouped(policy, _histories(batch, store))
            labels = torch.tensor([s.label for s in batch], dtype=torch.long, device=out.logits.device)
            losses.append(F.cross_entropy(out.logits, labels, reduction="none").cpu())
            entropies.append(out.entropy().cpu())
            correct += int((out.logits.argmax(-1) == labels).sum())
    if not chosen:
        return {"n": 0}
    loss = torch.cat(losses)
    return {
        "n": len(chosen),
        "ce": float(loss.mean()),
        "accuracy": correct / len(chosen),
        "entropy": float(torch.cat(entropies).mean()),
        "label_counts": np.bincount([s.label for s in chosen], minlength=3).tolist(),
    }


def train_sft(policy, train_samples: list[SftSample], cfg: SftConfig, store: FrameStore,
              val_samples: list[SftSample] | None = None, max_updates: int = 0,
              logger=print) -> dict:
    device = str(policy.device)
    params = policy.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    base_batches = _batches(train_samples, cfg.microbatch)
    budget = max_updates or 0
    history = []
    updates = 0
    started = time.time()
    for epoch in range(cfg.epochs):
        order = rng.permutation(len(base_batches))
        accum = 0
        group_loss, group_count, group_correct = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        policy.model.train()
        for batch_index in order:
            batch = base_batches[int(batch_index)]
            out = policy.forward_histories(_histories(batch, store))
            labels = torch.tensor([s.label for s in batch], dtype=torch.long, device=out.logits.device)
            loss_sum = F.cross_entropy(out.logits, labels, reduction="sum")
            group_loss += float(loss_sum.detach())
            group_count += len(batch)
            group_correct += int((out.logits.argmax(-1) == labels).sum())
            (loss_sum / max(1, len(batch)) / cfg.grad_accum).backward()
            accum += 1
            if accum < cfg.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            updates += 1
            record = {"epoch": epoch, "update": updates,
                      "loss": group_loss / max(1, group_count),
                      "accuracy": group_correct / max(1, group_count),
                      "samples": group_count, "seconds": round(time.time() - started, 1)}
            group_loss, group_count, group_correct = 0.0, 0, 0
            history.append(record)
            if updates % 10 == 0 or updates <= 3:
                logger(f"[sft] {record}")
            if val_samples and cfg.val_every and updates % cfg.val_every == 0:
                metrics = evaluate_samples(policy, val_samples, store, device, limit=200)
                logger(f"[sft-val] update={updates} {metrics}")
                policy.model.train()
            if budget and updates >= budget:
                return {"updates": updates, "history": history, "stopped": "max_updates"}
        if accum > 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            history.append({"epoch": epoch, "update": updates,
                            "loss": group_loss / max(1, group_count),
                            "accuracy": group_correct / max(1, group_count),
                            "samples": group_count,
                            "seconds": round(time.time() - started, 1)})
            accum = 0
    return {"updates": updates, "history": history}


def save_adapter(policy, path: str | Path, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lora = {name: param.detach().cpu() for name, param in policy.model.named_parameters()
            if param.requires_grad and ("lora_A" in name or "lora_B" in name)}
    torch.save({"lora": lora, "value_head": policy.value_head.state_dict(), "meta": meta}, path)


def load_adapter(policy, path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    named = dict(policy.model.named_parameters())
    missing = [name for name in payload["lora"] if name not in named]
    if missing:
        raise KeyError(f"adapter has {len(missing)} unknown LoRA tensors, e.g. {missing[:3]}")
    with torch.no_grad():
        for name, tensor in payload["lora"].items():
            named[name].copy_(tensor.to(named[name].dtype))
    policy.value_head.load_state_dict(payload["value_head"])
    return payload.get("meta", {})
