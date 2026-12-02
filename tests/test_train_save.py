from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import Qwen3ForCausalLM

from chained_transformer.checkpoint import load_checkpoint
from chained_transformer.model import build
from tools import train_save


def test_saves_the_trained_mode_model_and_passes_training_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_model: Qwen3ForCausalLM
) -> None:
    from chained_transformer import train

    seen: dict[str, Any] = {}

    def fake_main(argv: list[str], on_model: Any = None, on_phase: Any = None) -> None:
        seen["argv"] = argv
        build(tiny_model, "full")
        on_model(tiny_model)

    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda name: None)
    out = tmp_path / "ckpt"
    train_save.main(["--save", str(out), "--arm", "full", "--only-mode", "code", "--steps", "3"])
    argv = seen["argv"]
    assert argv[argv.index("--arm") + 1] == "full"
    assert argv[argv.index("--only-mode") + 1] == "code" and "--save" not in argv
    assert load_checkpoint(out, torch.float32).routing is not None
