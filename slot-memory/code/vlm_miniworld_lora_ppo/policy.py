"""Qwen3.5 multimodal actor: language-side LoRA, three-action logits, value head.

Only standard full-attention ``q/k/v/o_proj`` and every decoder ``mlp.{gate,up,down}_proj``
receive LoRA. Gated-delta-net blocks (``linear_attn.*``), the vision tower and
merger, text embeddings and the LM head stay frozen. Freezing never implies
``no_grad``: gradients must flow through the frozen blocks into earlier LoRA.
"""
from __future__ import annotations

import collections
import math
import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LoraConfig, ModelConfig

SYSTEM_PROMPT = (
    "You are a robot navigating a fixed maze of square rooms in first person. "
    "Each observation is the camera image. Actions: 0 = turn left 15 degrees, "
    "1 = turn right 15 degrees, 2 = move forward 0.15 metres. A red box is "
    "hidden somewhere in the maze; explore until you see it, then walk to it. "
    "Reply with exactly one action code: 0, 1 or 2."
)

ATTN_TARGET = re.compile(r"(^|\.)self_attn\.(q|k|v|o)_proj$")
MLP_TARGET = re.compile(r"(^|\.)mlp\.(gate|up|down)_proj$")
FROZEN_MARKERS = (
    "visual", "vision", "merger", "multi_modal_projector", "patch_embed",
    "linear_attn", "embed_tokens", "lm_head", "time_embed", "pos_embed",
)


class LoRALinear(nn.Module):
    """Frozen base projection plus a rank-r update kept in float32."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRA target must be nn.Linear, got {type(base).__name__}")
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.lora_enabled = True
        self.forward_mode = "additive"
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        for param in self.base.parameters():
            param.requires_grad_(False)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.lora_enabled and self.forward_mode == "merged":
            # Train the same BF16 effective weight that vLLM receives. Casting
            # stays in autograd; only the base parameter remains frozen.
            weight = (self.base.weight.float() + self.scale *
                      (self.lora_B @ self.lora_A)).to(self.base.weight.dtype)
            return F.linear(x, weight, self.base.bias)
        out = self.base(x)
        if not self.lora_enabled:
            return out
        delta = x.float() @ self.lora_A.t() @ self.lora_B.t()
        return out + (delta * self.scale).to(out.dtype)


def _hidden_size(model: nn.Module) -> int:
    for holder in (model.config, getattr(model.config, "text_config", None)):
        if holder is None:
            continue
        size = getattr(holder, "hidden_size", None)
        if size:
            return int(size)
    raise ValueError("cannot find hidden_size in model config")


def _set_submodule(model: nn.Module, name: str, module: nn.Module) -> None:
    if hasattr(model, "set_submodule"):
        model.set_submodule(name, module)
        return
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, module)


def is_lora_target(name: str) -> bool:
    if any(marker in name for marker in FROZEN_MARKERS):
        return False
    return bool(ATTN_TARGET.search(name) or MLP_TARGET.search(name))


def inject_lora(model: nn.Module, cfg: LoraConfig) -> dict:
    """Replace whitelisted ``nn.Linear`` modules in place; return an audit record."""
    targets = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and is_lora_target(name):
            targets[name] = module
    if not targets:
        raise RuntimeError("no LoRA whitelist targets matched; refusing to train")
    for name, module in targets.items():
        _set_submodule(model, name, LoRALinear(module, cfg.rank, cfg.alpha, cfg.dropout))
    attn = sum(1 for n in targets if ATTN_TARGET.search(n))
    mlp = sum(1 for n in targets if MLP_TARGET.search(n))
    layers = collections.Counter()
    skipped_layers = collections.Counter()
    for name, module in model.named_modules():
        if re.search(r"(^|\.)layers\.\d+$", name):
            layers[type(module).__name__] += 1
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        for layer in model.model.layers:
            has_attn = any(isinstance(m, LoRALinear) and ".self_attn." in n
                           for n, m in layer.named_modules())
            if not has_attn:
                skipped_layers[type(layer).__name__] += 1
    return {
        "targets": sorted(targets),
        "attn_targets": attn,
        "mlp_targets": mlp,
        "rank": cfg.rank,
        "alpha": cfg.alpha,
        "decoder_layer_types": dict(layers),
        "layers_without_attention_lora": dict(skipped_layers),
    }


def freeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad_(False)


def action_token_ids(tokenizer, codes=("0", "1", "2")) -> list[int]:
    ids = []
    for code in codes:
        enc = tokenizer.encode(code, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"action code {code!r} is {len(enc)} tokens, need exactly 1")
        ids.append(int(enc[0]))
    if len(set(ids)) != len(ids):
        raise ValueError(f"action codes are not distinct tokens: {ids}")
    return ids


def check_action_boundary(tokenizer, prompt: str, ids: list[int]) -> dict:
    """``prompt`` must be the exact chat-template prefix ending before the code."""
    report = {"ok": True, "extra": []}
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    for code, token_id in zip("012", ids):
        full = tokenizer.encode(prompt + code, add_special_tokens=False)
        single = len(full) == len(prompt_ids) + 1 and full[-1] == token_id
        if not single:
            report["ok"] = False
            report["extra"].append({"code": code, "prompt_len": len(prompt_ids),
                                    "full_len": len(full), "last": full[-1], "expected": token_id})
    return report


@dataclass
class PolicyOutput:
    logits: torch.Tensor  # (B, 3) float32
    value: torch.Tensor   # (B,) float32
    hidden: torch.Tensor  # (B, H) float32

    def log_probs(self) -> torch.Tensor:
        return torch.log_softmax(self.logits, dim=-1)

    def probs(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=-1)

    def entropy(self) -> torch.Tensor:
        p = self.probs()
        return -(p * torch.log(p.clamp_min(1e-12))).sum(-1)


def _to_device(batch: dict, device, dtype) -> dict:
    out = {}
    for key, value in batch.items():
        if not torch.is_tensor(value):
            out[key] = value
        elif value.is_floating_point():
            out[key] = value.to(device=device, dtype=dtype)
        else:
            out[key] = value.to(device=device)
    return out


def equal_length_groups(lengths, chunk: int = 8):
    """Group indices of equal prompt length; batches never pad or share a pad run.

    Qwen3.5 mixes GDN (recurrent) blocks with full attention. Padded rows shift
    their position ids and recurrent state, so the same history scored in
    different batch company drifts by a large fraction of a nat. Grouping by
    exact token length keeps every forward pad-free and batch-invariant.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    start = 0
    while start < len(order):
        stop = start
        while (stop < len(order) and lengths[order[stop]] == lengths[order[start]]
               and stop - start < chunk):
            stop += 1
        yield order[start:stop]
        start = stop


def grouped_forward(policy, histories, output_hidden: bool = True,
                    chunk: int = 8) -> PolicyOutput:
    """Score histories in equal-length, padding-free groups, then restore order."""
    total = len(histories)
    if total == 0:
        raise ValueError("empty batch")
    lengths = policy.builder.lengths(histories)
    logits, values, hidden = [None] * total, [None] * total, [None] * total
    for index in equal_length_groups(lengths, chunk=chunk):
        inputs = policy.builder.pack([histories[k] for k in index],
                                     policy.device, policy.dtype)
        out = policy.forward_inputs(inputs, output_hidden=output_hidden)
        for row, key in enumerate(index):
            logits[key] = out.logits[row]
            values[key] = out.value[row]
            hidden[key] = out.hidden[row]
    return PolicyOutput(logits=torch.stack(logits), value=torch.stack(values),
                        hidden=torch.stack(hidden))


class PromptBuilder:
    """Interleaves RGB observations with executed action codes in one user turn."""

    def __init__(self, processor, system_prompt: str = SYSTEM_PROMPT):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.system_prompt = system_prompt
        if getattr(self.tokenizer, "pad_token", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self._len_cache: dict = {}

    def messages(self, frames, actions) -> list[dict]:
        content = []
        for index, _frame in enumerate(frames):
            content.append({"type": "image"})
            if index < len(actions):
                content.append({"type": "text", "text": f"action {int(actions[index])}"})
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ]

    def template(self, frames, actions) -> str:
        return self.processor.apply_chat_template(
            self.messages(frames, actions), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)

    def lengths(self, histories) -> list[tuple]:
        """Sort key per history: frame count plus rendered-text token count.

        Equal keys are the only safe batch mates: no padding is emitted, so
        every row keeps the position ids and recurrent chunk boundaries it would
        have alone.
        """
        out = []
        for frames, actions in histories:
            key = (len(frames), tuple(int(a) for a in actions))
            if key not in self._len_cache:
                text = self.template(frames, actions)
                try:
                    tokens = len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
                except (TypeError, KeyError, AttributeError):
                    tokens = len(text)
                self._len_cache[key] = (len(frames), tokens)
            out.append(self._len_cache[key])
        return out

    def pack(self, histories, device, dtype) -> dict:
        from PIL import Image

        texts, images = [], []
        for frames, actions in histories:
            texts.append(self.template(frames, actions))
            images.append([Image.fromarray(np.ascontiguousarray(f, np.uint8)) for f in frames])
        batch = self.processor(text=texts, images=images, return_tensors="pt",
                               padding=False)
        return _to_device(batch, device, dtype)

    __call__ = pack


class ActionPolicy(nn.Module):
    def __init__(self, model: nn.Module, processor, ids: list[int],
                 lora: LoraConfig, dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.model = model
        self.processor = processor
        self.dtype = dtype
        self.device = device
        self.builder = PromptBuilder(processor)
        self.register_buffer("action_ids", torch.tensor(ids, dtype=torch.long), persistent=False)
        freeze_all(model)
        self.lora_audit = inject_lora(model, lora)
        hidden = _hidden_size(model)
        self.value_head = nn.Linear(hidden, 1, dtype=torch.float32)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)
        self.value_head.to(device)
        for param in self.value_head.parameters():
            param.requires_grad_(True)

    # -- parameters -----------------------------------------------------
    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for name, p in self.model.named_parameters()
                if p.requires_grad and (".lora_A" in name or ".lora_B" in name)]

    def value_parameters(self) -> list[nn.Parameter]:
        return list(self.value_head.parameters())

    def trainable_parameters(self) -> list[nn.Parameter]:
        return self.lora_parameters() + self.value_parameters()

    def set_device(self, device: torch.device) -> None:
        """Move model and value head; the builder reads ``self.device`` per call."""
        device = torch.device(device)
        if device == self.device:
            return
        self.model.to(device)
        self.value_head.to(device)
        self.device = device

    def audit(self) -> dict:
        named = dict(self.model.named_parameters())
        lora = [n for n, p in named.items() if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
        frozen_with_grad = [n for n, p in named.items() if p.requires_grad and n not in set(lora)]
        return {
            **self.lora_audit,
            "lora_tensors": len(lora),
            "lora_params": int(sum(named[n].numel() for n in lora)),
            "value_params": int(sum(p.numel() for p in self.value_head.parameters())),
            "hidden_size": self.value_head.in_features,
            "unexpected_trainable": frozen_with_grad,
        }

    # -- forward --------------------------------------------------------
    def forward_histories(self, histories, output_hidden: bool = True,
                          group_chunk: int = 8) -> PolicyOutput:
        return grouped_forward(self, histories, output_hidden=output_hidden,
                               chunk=group_chunk)

    def forward_inputs(self, inputs, output_hidden: bool = True) -> PolicyOutput:
        """Score the last token of an already-batched processor call."""
        out = self.model(**inputs, use_cache=False, output_hidden_states=True)
        mask = inputs.get("attention_mask")
        if mask is None:
            index = torch.full((out.logits.shape[0],), out.logits.shape[1] - 1,
                               dtype=torch.long, device=out.logits.device)
        else:
            index = mask.sum(-1).to(torch.long) - 1
        rows = torch.arange(out.logits.shape[0], device=out.logits.device)
        logits = out.logits[rows, index][:, self.action_ids].float()
        hidden = out.hidden_states[-1][rows, index].float()
        value = self.value_head(hidden).squeeze(-1)
        return PolicyOutput(logits=logits, value=value, hidden=hidden if output_hidden else hidden.new_empty(0))


def _load_auto(path: str, cls_name: str, dtype: torch.dtype):
    import transformers

    cls = getattr(transformers, cls_name, None)
    if cls is None:
        raise AttributeError(cls_name)
    base = {"local_files_only": True, "trust_remote_code": False}
    for kwargs in ({"dtype": dtype}, {"torch_dtype": dtype}):
        try:
            return cls.from_pretrained(path, **base, **kwargs)
        except TypeError:
            continue
    return cls.from_pretrained(path, **base)


def load_model_and_processor(cfg: ModelConfig):
    import transformers

    if not cfg.model_path:
        raise ValueError("model.model_path is empty; point it at the actor checkpoint")
    load = {"local_files_only": True, "trust_remote_code": False}
    processor = transformers.AutoProcessor.from_pretrained(cfg.model_path, **load)
    dtype = getattr(torch, cfg.dtype)
    config = transformers.AutoConfig.from_pretrained(cfg.model_path, **load)
    candidates = []
    for name in getattr(config, "architectures", None) or []:
        candidates.append(name)
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModelForCausalLM"):
        if name not in candidates:
            candidates.append(name)
    errors = {}
    for name in candidates:
        try:
            model = _load_auto(cfg.model_path, name, dtype)
            model.eval()
            return model, processor, name
        except Exception as exc:  # noqa: BLE001 - report every probe and keep trying
            errors[name] = f"{type(exc).__name__}: {exc}"
    raise RuntimeError("could not load model with any class: " + repr(errors))


def build_policy(cfg: ModelConfig, device: str | None = None) -> tuple[ActionPolicy, dict]:
    device = torch.device(device or cfg.device)
    model, processor, used = load_model_and_processor(cfg)
    tokenizer = getattr(processor, "tokenizer", processor)
    ids = action_token_ids(tokenizer)
    policy = ActionPolicy(model, processor, ids, cfg.lora, getattr(torch, cfg.dtype), device)
    policy.to(device)
    policy.model.eval()
    return policy, {"model_class": used, "action_token_ids": ids,
                    "tokenizer_class": type(tokenizer).__name__}


def forward_grouped(policy: "ActionPolicy", histories, chunk: int = 8) -> PolicyOutput:
    """Forward histories bucketed by frame count (never pads fake history)."""
    total = len(histories)
    if total == 0:
        raise ValueError("empty batch")
    order = sorted(range(total), key=lambda i: len(histories[i][0]))
    logits, values, hidden = [None] * total, [None] * total, [None] * total
    start = 0
    while start < total:
        length = len(histories[order[start]][0])
        stop = start
        while (stop < total and len(histories[order[stop]][0]) == length
               and stop - start < chunk):
            stop += 1
        index = order[start:stop]
        out = policy.forward_histories([histories[k] for k in index])
        for row, key in enumerate(index):
            logits[key] = out.logits[row]
            values[key] = out.value[row]
            hidden[key] = out.hidden[row]
        start = stop
    return PolicyOutput(logits=torch.stack(logits), value=torch.stack(values),
                        hidden=torch.stack(hidden))
