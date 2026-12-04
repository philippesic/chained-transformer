from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from chained_transformer.checkpoint import convert, load_checkpoint, save_checkpoint
from chained_transformer.modes import Mode
from chained_transformer.surgery import SurgeryConfig
from tools.merge_lora import main
from tools.tiny_checkpoint import tiny_base, toy_tokenizer


def _lora_checkpoint(tmp_path: Path) -> tuple[Path, Path]:
    tok = toy_tokenizer()
    base = tiny_base(len(tok))
    base_dir = tmp_path / "base"
    base.save_pretrained(str(base_dir))
    tok.save_pretrained(str(base_dir))
    chained = convert(
        tiny_base(len(tok)), SurgeryConfig(variant="lora", lora_rank=4), str(base_dir)
    )
    with torch.no_grad():
        for name, p in chained.named_parameters():
            if "lora_b" in name:
                p.normal_(0, 0.1)
    out = tmp_path / "lora"
    save_checkpoint(chained, out, tok)
    return base_dir, out


def test_merged_model_matches_the_lora_model_routed_to_that_mode(tmp_path: Path) -> None:
    _, ckpt = _lora_checkpoint(tmp_path)
    main(
        [
            "--checkpoint",
            str(ckpt),
            "--out",
            str(tmp_path / "merged"),
            "--modes",
            "code=1",
            "--dtype",
            "float32",
        ]
    )
    merged = AutoModelForCausalLM.from_pretrained(str(tmp_path / "merged"), dtype=torch.float32)
    lora = load_checkpoint(ckpt, dtype=torch.float32)
    ids = torch.tensor([[3, 9, 27, 81, 5, 7]])
    assert lora.routing is not None
    lora.routing.set_uniform(int(Mode.CODE), tuple(ids.shape), ids.device)  # type: ignore[arg-type]
    with torch.no_grad():
        want = lora.model(input_ids=ids).logits
        got = merged(input_ids=ids).logits
        lora.routing.set_uniform(int(Mode.THINK), tuple(ids.shape), ids.device)  # type: ignore[arg-type]
        other = lora.model(input_ids=ids).logits
    assert (got - want).abs().max() < 1e-4
    assert (other - want).abs().max() > 10 * (got - want).abs().max()
    info = json.loads((tmp_path / "merged" / "merge.json").read_text())
    assert info["mode_weights"] == {"think": 0.0, "code": 1.0, "answer": 0.0}


def test_merge_refuses_a_checkpoint_whose_trunk_was_trained(tmp_path: Path) -> None:
    _, ckpt = _lora_checkpoint(tmp_path)
    built = load_checkpoint(ckpt, dtype=torch.float32)
    with torch.no_grad():
        built.model.model.norm.weight.add_(1.0)
    save_checkpoint(built.model, ckpt)
    with pytest.raises(ValueError, match="trunk"):
        main(["--checkpoint", str(ckpt), "--out", str(tmp_path / "merged")])


def test_two_mode_merge_matches_the_weighted_sum_of_both_loras(tmp_path: Path) -> None:
    _, ckpt = _lora_checkpoint(tmp_path)
    out = tmp_path / "merged"
    main(["--checkpoint", str(ckpt), "--out", str(out), "--modes", "code=1", "answer=0.5"])
    info = json.loads((out / "merge.json").read_text())
    assert info["mode_weights"] == {"think": 0.0, "code": 1.0, "answer": 0.5}
    check = info["weighted_sum_check"]
    assert check["max_fold_error"] < 1e-5 and check["max_saved_dtype_error"] < 0.1
    merged = AutoModelForCausalLM.from_pretrained(str(out), dtype=torch.float32)
    lora = load_checkpoint(ckpt, dtype=torch.float32)
    layer = lora.model.model.layers[0].mlp.up_proj
    base_w = layer.base.weight
    want = base_w + layer.scale * (
        layer.lora_b[1] @ layer.lora_a[1] + 0.5 * layer.lora_b[2] @ layer.lora_a[2]
    )
    got = merged.model.layers[0].mlp.up_proj.weight
    assert (got - want).abs().max() < 1e-2 * (want - base_w).abs().max()


def test_merge_refuses_a_fold_that_drops_a_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tools.merge_lora as merge_lora

    _, ckpt = _lora_checkpoint(tmp_path)
    real = merge_lora.lora_delta
    monkeypatch.setattr(merge_lora, "lora_delta", lambda lin, w: real(lin, [w[0], w[1], 0.0]))
    with pytest.raises(ValueError, match="weighted sum"):
        main(
            [
                "--checkpoint",
                str(ckpt),
                "--out",
                str(tmp_path / "merged"),
                "--modes",
                "code=1",
                "answer=1",
                "--dtype",
                "float32",
            ]
        )
