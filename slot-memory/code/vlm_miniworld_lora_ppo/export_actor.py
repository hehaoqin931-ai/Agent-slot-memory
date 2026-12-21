"""Materialise a PPO LoRA adapter as a plain HF checkpoint directory.

The nav baseline hands frozen checkpoints straight to vLLM, so a PPO-trained
adapter has to be merged into the base weights first; the result is byte-for-byte
the same merge the trainer feeds its own sampler (``export_merged_weights``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import LoraConfig, ModelConfig
from .ppo_vllm import build_ppo_policy, export_merged_weights
from .sft import load_adapter


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="base checkpoint dir")
    parser.add_argument("--adapter", required=True, help="ppo_vllm.pt from training")
    parser.add_argument("--out", required=True, help="merged HF checkpoint dir")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    args = parser.parse_args(argv)

    cfg = ModelConfig(model_path=args.model, dtype=args.dtype, device=args.device,
                      lora=LoraConfig(rank=args.lora_rank, alpha=args.lora_alpha))
    policy, info = build_ppo_policy(cfg)
    meta = load_adapter(policy, args.adapter)
    export = export_merged_weights(policy, args.model, Path(args.out))
    report = {"base": args.model, "adapter": args.adapter, "export": export,
              "model_class": info["model_class"], "adapter_meta": meta,
              "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha}}
    Path(args.out, "export.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ("base", "adapter", "export", "model_class")}))
    return report


if __name__ == "__main__":
    main()
