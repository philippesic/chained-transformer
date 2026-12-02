from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from torch import nn
from transformers import AutoTokenizer, Qwen3ForCausalLM

from chained_transformer import train
from chained_transformer.checkpoint import save_trained
from chained_transformer.model import BASE_MODEL, Arm, surgery_for_arm
from chained_transformer.surgery import SurgeryConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run chained_transformer.train and save the trained checkpoint"
    )
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--moe-top-k", type=int, default=2)
    args, rest = parser.parse_known_args(argv)
    passed = [
        "--arm",
        args.arm,
        "--base",
        args.base,
        "--lora-rank",
        str(args.lora_rank),
        "--moe-top-k",
        str(args.moe_top_k),
        *rest,
    ]
    captured: list[nn.Module] = []
    train.main(passed, on_model=captured.append)
    model = captured[0]
    model.eval()
    surgery = surgery_for_arm(
        cast("Arm", args.arm),
        SurgeryConfig(
            lora_rank=args.lora_rank, lora_alpha=2.0 * args.lora_rank, moe_top_k=args.moe_top_k
        ),
    )
    save_trained(
        cast("Qwen3ForCausalLM", model),
        surgery,
        args.save,
        args.base,
        AutoTokenizer.from_pretrained(args.base),
        {"arm": args.arm, "train_argv": passed},
    )


if __name__ == "__main__":
    main()
