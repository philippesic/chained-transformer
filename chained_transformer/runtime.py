from __future__ import annotations

from pathlib import Path
from typing import cast

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from chained_transformer.data import Tokenizer
from chained_transformer.model import Writer


class Bytes:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return list(text.encode())

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode(errors="replace")


def load(base: str, rank: int, targets: str, seed: int, device: str) -> tuple[Writer, Tokenizer]:
    torch.manual_seed(seed)
    tokenizer: Tokenizer
    if base == "tiny":
        tokenizer = Bytes()
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                tie_word_embeddings=False,
            )
        )
    else:
        tokenizer = cast(Tokenizer, AutoTokenizer.from_pretrained(base, local_files_only=True))
        model = Qwen3ForCausalLM.from_pretrained(
            base, local_files_only=True, dtype=torch.bfloat16 if device == "cuda" else torch.float32
        )
    torch.manual_seed(seed)
    torch.nn.Module.to(model, torch.device(device))
    return Writer(model, rank, targets).eval(), tokenizer


def save(model: Writer, path: Path) -> None:
    save_file({k: p.detach() for k, p in model.weights().items()}, str(path))


@torch.no_grad()
def restore(model: Writer, path: Path) -> None:
    state = load_file(str(path))
    weights = model.weights()
    if state.keys() != weights.keys() or any(state[k].shape != p.shape for k, p in weights.items()):
        raise ValueError(f"{path}: incompatible adapter names or shapes")
    for name, p in weights.items():
        p.copy_(state[name])
