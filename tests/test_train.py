from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from transformers import Qwen3ForCausalLM

from chained_transformer.model import ARMS
from chained_transformer.train import IGNORE, LossScale, main, make_batch, token_losses

ROW = {
    "input_ids": [5, 6, 7, 8, 9, 10, 11],
    "mode_ids": [0, 0, 1, 1, 2, 2, 2],
    "loss_mask": [0, 0, 1, 1, 1, 1, 1],
}


def test_make_batch_masks_prompt_and_shifts_labels() -> None:
    batch = make_batch(ROW, 6, torch.device("cpu"), None)
    assert batch.input_ids.tolist() == [[5, 6, 7, 8, 9, 10]]
    assert batch.targets.tolist() == [[IGNORE, 7, 8, 9, 10, 11]]
    assert batch.target_labels.tolist() == [[0, 0, 1, 1, 2, 2]]


def test_make_batch_keeps_one_label_for_separate_models() -> None:
    batch = make_batch(ROW, 6, torch.device("cpu"), 1)
    assert batch.targets.tolist() == [[IGNORE, IGNORE, 8, 9, IGNORE, IGNORE]]


def test_make_batch_cuts_long_rows_to_seq_len() -> None:
    batch = make_batch(ROW, 3, torch.device("cpu"), None)
    assert batch.input_ids.tolist() == [[5, 6, 7]]
    assert batch.targets.tolist() == [[IGNORE, 7, 8]]
    assert batch.mode_ids.tolist() == batch.target_labels.tolist() == [[0, 0, 1]]


@pytest.mark.parametrize("chunk", [1, 4, 5, 64])
def test_token_losses_do_not_depend_on_the_loss_chunk(
    tiny_model: Qwen3ForCausalLM, chunk: int
) -> None:
    row = {k: v * 3 for k, v in ROW.items()}
    batch = make_batch(row, 16, torch.device("cpu"), None)
    whole = token_losses(tiny_model, batch, 10_000)
    assert whole.shape == (16,)
    assert torch.allclose(token_losses(tiny_model, batch, chunk), whole, atol=1e-6)


@pytest.mark.parametrize("arm", ["sft", "moe"])
def test_only_mode_is_refused_for_arms_without_mode_weights(tmp_path: Path, arm: str) -> None:
    argv = ["--arm", arm, "--data", str(tmp_path), "--out", str(tmp_path / "run")]
    with pytest.raises(SystemExit):
        main([*argv, "--only-mode", "code", "--device", "cpu"])
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("compute", ["bfloat16", "float16"])
@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_trains_on_cpu(
    tiny_model: Qwen3ForCausalLM, tmp_path: Path, arm: str, compute: str
) -> None:
    base = tmp_path / "base"
    tiny_model.save_pretrained(base)
    rows = [
        {**{k: v * 3 for k, v in ROW.items()}, "complete": True},
        {**{k: v * 3 for k, v in ROW.items()}, "complete": False},
    ]
    Dataset.from_list(rows).save_to_disk(str(tmp_path / "data"))
    out = tmp_path / "run"
    argv = [
        "--arm",
        arm,
        "--data",
        str(tmp_path / "data"),
        "--out",
        str(out),
        "--steps",
        "4",
        "--seq-len",
        "16",
        "--loss-chunk",
        "5",
        "--device",
        "cpu",
        "--base",
        str(base),
        "--lora-rank",
        "4",
        "--warmup",
        "1",
        "--compute-dtype",
        compute,
    ]
    if arm == "separate":
        argv += ["--mode", "code"]
    main(argv)
    records = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    assert len(records) == 4
    assert all(math.isfinite(r["loss"]) for r in records)
    if arm == "separate":
        assert set(records[0]["loss_by_label"]) == {"code"}
    assert json.loads((out / "summary.json").read_text())["arm"] == arm


def test_complete_only_keeps_complete_rows(tiny_model: Qwen3ForCausalLM, tmp_path: Path) -> None:
    base = tmp_path / "base"
    tiny_model.save_pretrained(base)
    rows = [{**ROW, "complete": complete} for complete in (True, False, False)]
    Dataset.from_list(rows).save_to_disk(str(tmp_path / "data"))
    out = tmp_path / "run"
    argv = ["--arm", "sft", "--data", str(tmp_path / "data"), "--out", str(out), "--steps", "1"]
    argv += ["--seq-len", "8", "--device", "cpu", "--base", str(base)]
    for extra, kept in (([], 3), (["--complete-only"], 1)):
        main([*argv, *extra])
        assert json.loads((out / "config.json").read_text())["rows"] == kept


def test_complete_only_drops_rows_whose_final_code_the_cut_would_lose(
    tiny_model: Qwen3ForCausalLM, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    tiny_model.save_pretrained(base)
    rows = [{**ROW, "complete": True, "final_code_end": end} for end in (6, 8, 9)]
    Dataset.from_list(rows).save_to_disk(str(tmp_path / "data"))
    out = tmp_path / "run"
    argv = ["--arm", "sft", "--data", str(tmp_path / "data"), "--out", str(out), "--steps", "1"]
    main([*argv, "--seq-len", "8", "--device", "cpu", "--base", str(base), "--complete-only"])
    assert json.loads((out / "config.json").read_text())["rows"] == 2


def test_loss_scale_halves_on_overflow_and_grows_after_good_steps() -> None:
    scale = LossScale(value=1024.0, growth_interval=2)
    scale.update(finite=False)
    assert (scale.value, scale.skipped) == (512.0, 1)
    scale.update(finite=True)
    assert scale.value == 512.0
    scale.update(finite=True)
    assert scale.value == 1024.0


class Stop(Exception):
    pass


def _resume_argv(base: Path, data: Path, out: Path) -> list[str]:
    return [
        "--arm",
        "lora",
        "--only-mode",
        "code",
        "--data",
        str(data),
        "--out",
        str(out),
        "--steps",
        "4",
        "--seq-len",
        "16",
        "--device",
        "cpu",
        "--base",
        str(base),
        "--lora-rank",
        "4",
        "--warmup",
        "1",
        "--lr",
        "1e-2",
        "--save-every",
        "2",
    ]


def test_resumed_run_continues_exactly_where_it_stopped(
    tiny_model: Qwen3ForCausalLM, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    tiny_model.save_pretrained(base)
    rows = [
        {k: [x + i for x in v] if k == "input_ids" else v for k, v in ROW.items()} for i in range(5)
    ]
    Dataset.from_list(
        [{**{k: v * 3 for k, v in r.items()}, "complete": True} for r in rows]
    ).save_to_disk(str(tmp_path / "data"))
    straight = tmp_path / "straight"
    main(_resume_argv(base, tmp_path / "data", straight))
    cut = tmp_path / "cut"
    forwards = []

    def stop_in_third_step(phase: str) -> None:
        if phase == "forward":
            forwards.append(phase)
            if len(forwards) == 3:
                raise Stop

    with pytest.raises(Stop):
        main(_resume_argv(base, tmp_path / "data", cut), on_phase=stop_in_third_step)
    assert (cut / "resume.pt").exists()
    main([*_resume_argv(base, tmp_path / "data", cut), "--resume"])
    assert not (cut / "resume.pt").exists()

    def losses(out: Path) -> list[tuple[int, float, float]]:
        records = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
        return [(r["step"], r["loss"], r["grad_norm"]) for r in records]

    assert losses(cut) == losses(straight)
    assert [s for s, _, _ in losses(cut)] == [0, 1, 2, 3]


def test_route_all_needs_the_same_only_mode(tmp_path: Path) -> None:
    argv = ["--arm", "lora", "--data", str(tmp_path), "--out", str(tmp_path / "run")]
    with pytest.raises(SystemExit):
        main([*argv, "--route-all", "code", "--device", "cpu"])
    with pytest.raises(SystemExit):
        main([*argv, "--route-all", "code", "--only-mode", "answer", "--device", "cpu"])


def test_token_budget_micro_batches_give_the_same_step_as_one_row_at_a_time(
    tiny_model: Qwen3ForCausalLM, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    tiny_model.save_pretrained(base)
    rows = []
    for i in range(8):
        n = 5 + 3 * i
        rows.append(
            {
                "input_ids": [(7 * j + i) % 60 + 2 for j in range(n)],
                "mode_ids": [0] * (n // 2) + [2] * (n - n // 2),
                "loss_mask": [0] * 2 + [1] * (n - 2),
                "complete": True,
            }
        )
    Dataset.from_list(rows).save_to_disk(str(tmp_path / "data"))

    def run(out: str, extra: list[str]) -> list[dict[str, float]]:
        argv = ["--arm", "full", "--data", str(tmp_path / "data"), "--out", str(tmp_path / out)]
        argv += ["--steps", "2", "--seq-len", "32", "--device", "cpu", "--base", str(base)]
        argv += ["--warmup", "1", "--lr", "1e-2", "--compute-dtype", "bfloat16", *extra]
        main(argv)
        lines = (tmp_path / out / "train.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    single = run("single", ["--grad-accum", "4"])
    packed = run("packed", ["--grad-accum", "4", "--micro-tokens", "64"])
    for a, b in zip(single, packed, strict=True):
        assert a["tokens"] == b["tokens"]
        assert math.isclose(a["loss"], b["loss"], rel_tol=2e-2)
        assert math.isclose(a["grad_norm"], b["grad_norm"], rel_tol=5e-2)


def test_stacked_batches_pad_on_the_right_and_ignore_the_padding() -> None:
    from chained_transformer.train import row_mean_loss_sum, stack_batches

    short = make_batch(ROW, 3, torch.device("cpu"), None)
    long = make_batch(ROW, 6, torch.device("cpu"), None)
    both = stack_batches([long, short])
    assert both.input_ids.shape == (2, 6)
    assert both.targets[1].tolist() == [IGNORE, 7, 8, IGNORE, IGNORE, IGNORE]
    losses = torch.arange(12, dtype=torch.float32)
    assert float(row_mean_loss_sum(losses, both.targets)) == 3.0 + 7.5


def test_micro_groups_fill_the_token_budget_from_the_longest_row() -> None:
    from chained_transformer.train import micro_groups

    assert micro_groups([10, 40, 20, 30], 0) == [[1], [3], [2], [0]]
    assert micro_groups([10, 40, 20, 30], 80) == [[1, 3], [2, 0]]
    assert micro_groups([10, 40, 20, 30], 160) == [[1, 3, 2, 0]]
    assert micro_groups([100], 50) == [[0]]


def _mode_of(name: str, variant: str) -> int | None:
    parts = name.split(".")
    if variant == "full" and "modes" in parts:
        return int(parts[parts.index("modes") + 1])
    if variant == "lora" and parts[-2] in ("lora_a", "lora_b"):
        return int(parts[-1])
    return None


@pytest.mark.parametrize("variant", ["full", "lora"])
def test_code_and_answer_train_together_with_trunk_and_think_bit_identical(
    tiny_model: Qwen3ForCausalLM, tmp_path: Path, variant: str
) -> None:
    base = tmp_path / "base"
    tiny_model.save_pretrained(base)
    rows = [
        {k: [x + i for x in v] if k == "input_ids" else v for k, v in ROW.items()} for i in range(4)
    ]
    Dataset.from_list(
        [{**{k: v * 3 for k, v in r.items()}, "complete": True} for r in rows]
    ).save_to_disk(str(tmp_path / "data"))
    snapshot: dict[str, torch.Tensor] = {}
    built: list[torch.nn.Module] = []

    def keep(model: torch.nn.Module) -> None:
        built.append(model)
        snapshot.update({n: p.detach().clone() for n, p in model.named_parameters()})

    argv = _resume_argv(base, tmp_path / "data", tmp_path / "run")
    argv[argv.index("--arm") + 1] = variant
    at = argv.index("--only-mode")
    argv[at : at + 2] = ["--only-mode", "code", "answer"]
    main(argv, on_model=keep)
    changed = {
        n for n, p in built[0].named_parameters() if not torch.equal(p.detach(), snapshot[n])
    }
    moved = {_mode_of(n, variant) for n in changed}
    assert moved == {1, 2}
    frozen = [n for n in snapshot if _mode_of(n, variant) not in (1, 2)]
    assert frozen and not changed.intersection(frozen)
