from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from chained_transformer.checkpoint import ChainedQwen3ForCausalLM, load_checkpoint
from chained_transformer.model import load_base
from chained_transformer.modes import MODE_NAMES, Mode
from chained_transformer.surgery import LoRALinear, LoRAModeMLP

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def lora_delta(lin: LoRALinear, weights: Sequence[float]) -> torch.Tensor:
    delta = torch.zeros_like(lin.base.weight, dtype=torch.float32)
    for w, a, b in zip(weights, lin.lora_a, lin.lora_b, strict=True):
        if w:
            delta += w * lin.scale * (b.float() @ a.float())
    return delta


def merge(
    chained: ChainedQwen3ForCausalLM, base: Qwen3ForCausalLM, weights: Sequence[float]
) -> None:
    layers = chained.model.layers
    if len(layers) != len(base.model.layers):
        raise ValueError("the base model and the LoRA checkpoint have different depths")
    with torch.no_grad():
        for src, dst in zip(layers, base.model.layers, strict=True):
            mlp = src.mlp
            if not isinstance(mlp, LoRAModeMLP):
                raise TypeError(f"expected LoRA mode MLPs, found {type(mlp).__name__}")
            for name in PROJECTIONS:
                lin: LoRALinear = getattr(mlp, name)
                target = getattr(dst.mlp, name).weight
                if not torch.equal(target.to(lin.base.weight.dtype), lin.base.weight):
                    raise ValueError(f"{name} base weights differ from the base model's")
                merged = target.float() + lora_delta(lin, weights).to(target.device)
                target.copy_(merged.to(target.dtype))


def trunk_matches(chained: ChainedQwen3ForCausalLM, base: Qwen3ForCausalLM) -> bool:
    ours = {k: v for k, v in chained.state_dict().items() if ".mlp." not in k}
    theirs = base.state_dict()
    return all(torch.equal(v, theirs[k].to(v.dtype)) for k, v in ours.items() if k in theirs)


def parse_weights(items: Sequence[str]) -> list[float]:
    weights = [0.0] * len(MODE_NAMES)
    for item in items:
        name, _, value = item.partition("=")
        weights[int(Mode[name.upper()])] = float(value or 1.0)
    return weights


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fold per-mode LoRAs into one plain Qwen3 checkpoint, applied to every token"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=["code=1"], help="MODE=WEIGHT pairs")
    parser.add_argument("--base", help="base model; defaults to the checkpoint's base_model")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = parser.parse_args(argv)
    dtype = getattr(torch, args.dtype)
    built = load_checkpoint(args.checkpoint, dtype=dtype, device="cpu")
    chained = built.model
    if not isinstance(chained, ChainedQwen3ForCausalLM):
        raise TypeError(f"{args.checkpoint} is not a mode checkpoint")
    base_name = args.base or chained.config.base_model
    base = load_base(base_name, dtype=dtype, device="cpu")
    if not trunk_matches(chained, base):
        raise ValueError(
            "the checkpoint's trunk differs from the base model; merging would drop it"
        )
    weights = parse_weights(args.modes)
    merge(chained, base, weights)
    base.save_pretrained(str(args.out))
    AutoTokenizer.from_pretrained(str(args.checkpoint)).save_pretrained(str(args.out))
    info = {
        "merged_from": str(args.checkpoint),
        "base_model": base_name,
        "mode_weights": dict(zip(MODE_NAMES, weights, strict=True)),
    }
    (args.out / "merge.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
