from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM

from chained_transformer.checkpoint import ChainedQwen3ForCausalLM, load_checkpoint
from chained_transformer.model import load_base
from chained_transformer.modes import MODE_NAMES, Mode
from chained_transformer.surgery import LoRALinear, LoRAModeMLP

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
PROBES = 8
FOLD_TOLERANCE = 1e-3


def lora_delta(lin: LoRALinear, weights: Sequence[float]) -> torch.Tensor:
    delta = torch.zeros_like(lin.base.weight, dtype=torch.float32)
    for w, a, b in zip(weights, lin.lora_a, lin.lora_b, strict=True):
        if w:
            delta += w * lin.scale * (b.float() @ a.float())
    return delta


def fold_errors(
    lin: LoRALinear, merged: torch.Tensor, saved: torch.Tensor, weights: Sequence[float]
) -> tuple[float, float]:
    ref = copy.deepcopy(lin).float()
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(PROBES, lin.base.in_features, generator=gen).to(merged.device)
    base_out = ref.base(x)
    want = base_out + sum(
        (w * (ref(m, x) - base_out) for m, w in enumerate(weights) if w),
        torch.zeros_like(base_out),
    )
    size = max(float((want - base_out).abs().max()), 1e-6 * float(base_out.abs().max()))
    fold = float((F.linear(x, merged) - want).abs().max()) / size
    rounding = float((F.linear(x, saved.float()) - want).abs().max()) / size
    return fold, rounding


def merge(
    chained: ChainedQwen3ForCausalLM, base: Qwen3ForCausalLM, weights: Sequence[float]
) -> dict[str, float]:
    worst = {"fold": 0.0, "rounding": 0.0}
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
                fold, rounding = fold_errors(lin, merged, target, weights)
                worst["fold"] = max(worst["fold"], fold)
                worst["rounding"] = max(worst["rounding"], rounding)
    return worst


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
    errors = merge(chained, base, weights)
    if errors["fold"] > FOLD_TOLERANCE:
        raise ValueError(
            f"merged weights differ from the weighted sum of the mode LoRAs by "
            f"{errors['fold']:.2e} of the change"
        )
    base.save_pretrained(str(args.out))
    AutoTokenizer.from_pretrained(str(args.checkpoint)).save_pretrained(str(args.out))
    info = {
        "merged_from": str(args.checkpoint),
        "base_model": base_name,
        "mode_weights": dict(zip(MODE_NAMES, weights, strict=True)),
        "weighted_sum_check": {
            "probes": PROBES,
            "max_fold_error": errors["fold"],
            "max_saved_dtype_error": errors["rounding"],
            "relative_to": "largest output change the LoRAs make on the probes",
        },
    }
    (args.out / "merge.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
