from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from torch import nn
from torch.optim import Optimizer
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from chained_transformer import devcheck
from chained_transformer.attention import (
    ATTENTION_CHOICES,
    FALLBACKS,
    attention_backend,
    use_attention,
)
from chained_transformer.model import (
    ARMS,
    BASE_MODEL,
    Arm,
    build,
    load_base,
    load_tokenizer,
    param_counts,
)
from chained_transformer.modes import MODE_NAMES, Mode
from chained_transformer.optim import DEFAULT_CHUNK, ChunkedAdamW8bit
from chained_transformer.surgery import (
    LoRALinear,
    SurgeryConfig,
    freeze_all_but_modes,
    moe_aux_loss,
)

IGNORE = -100
OPTIMIZERS = ("chunked", "torchao")
ALLOC_CONF = "expandable_segments:True"
RESUME_FILE = "resume.pt"
PhaseHook = Callable[[str], None]


@dataclass
class Batch:
    input_ids: torch.Tensor
    mode_ids: torch.Tensor
    targets: torch.Tensor
    target_labels: torch.Tensor


def make_batch(
    row: dict[str, Any], seq_len: int, device: torch.device, only_label: int | None
) -> Batch:
    ids = torch.tensor(row["input_ids"][: seq_len + 1], dtype=torch.long)
    modes = torch.tensor(row["mode_ids"][: seq_len + 1], dtype=torch.long)
    mask = torch.tensor(row["loss_mask"][: seq_len + 1], dtype=torch.bool)
    targets = ids[1:].clone()
    labels = modes[:-1]
    keep = mask[1:]
    if only_label is not None:
        keep &= labels == only_label
    targets[~keep] = IGNORE
    return Batch(
        ids[:-1].unsqueeze(0).to(device),
        modes[:-1].unsqueeze(0).to(device),
        targets.unsqueeze(0).to(device),
        labels.unsqueeze(0).to(device),
    )


def stack_batches(batches: list[Batch], pad: int = 0) -> Batch:
    if len(batches) == 1:
        return batches[0]
    width = max(b.input_ids.shape[1] for b in batches)

    def padded(name: str, fill: int) -> torch.Tensor:
        parts = []
        for b in batches:
            t = getattr(b, name)
            extra = width - t.shape[1]
            parts.append(F.pad(t, (0, extra), value=fill) if extra else t)
        return torch.cat(parts)

    return Batch(
        padded("input_ids", pad),
        padded("mode_ids", 0),
        padded("targets", IGNORE),
        padded("target_labels", 0),
    )


def row_mean_loss_sum(losses: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    per_token = losses.reshape(targets.shape)
    valid = targets != IGNORE
    sums = (per_token * valid).sum(dim=1)
    return (sums / valid.sum(dim=1).clamp(min=1)).sum()


def micro_groups(lengths: list[int], token_budget: int) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    groups: list[list[int]] = []
    for i in order:
        if groups and (len(groups[-1]) + 1) * lengths[groups[-1][0]] <= token_budget:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _chunk_loss(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = F.linear(hidden, weight).float()
    return F.cross_entropy(logits, targets, ignore_index=IGNORE, reduction="none")


def token_losses(model: Qwen3ForCausalLM, batch: Batch, chunk: int) -> torch.Tensor:
    hidden = model.model(input_ids=batch.input_ids, use_cache=False).last_hidden_state
    hidden = hidden.reshape(-1, hidden.shape[-1])
    targets = batch.targets.reshape(-1)
    weight = model.lm_head.weight
    parts = []
    for start in range(0, hidden.shape[0], chunk):
        h = hidden[start : start + chunk]
        t = targets[start : start + chunk]
        parts.append(checkpoint(_chunk_loss, h, weight, t, use_reentrant=False))
    return torch.cat(parts)


def configure_trainable(
    model: nn.Module, arm: Arm, only_modes: list[int] | None, freeze_embeddings: bool = False
) -> None:
    if only_modes:
        freeze_all_but_modes(model, only_modes)
        return
    for p in model.parameters():
        p.requires_grad_(True)
    if arm == "lora":
        for module in model.modules():
            if isinstance(module, LoRALinear):
                module.base.weight.requires_grad_(False)
    if freeze_embeddings:
        hf = cast(PreTrainedModel, model)
        for module in (hf.get_input_embeddings(), hf.get_output_embeddings()):
            if isinstance(module, nn.Module):
                for p in module.parameters():
                    p.requires_grad_(False)


def make_optimizer(
    params: list[nn.Parameter], name: str, lr: float, chunk_numel: int, seed: int
) -> Optimizer:
    if name == "torchao":
        from torchao.optim import AdamW8bit

        optimizer: Optimizer = AdamW8bit(
            params, lr=lr, weight_decay=0.0, bf16_stochastic_round=True
        )
        return optimizer
    return ChunkedAdamW8bit(
        params,
        lr=lr,
        weight_decay=0.0,
        bf16_stochastic_round=True,
        chunk_numel=chunk_numel,
        seed=seed,
    )


@dataclass
class LossScale:
    value: float = 2.0**14
    growth_interval: int = 200
    good_steps: int = 0
    skipped: int = 0

    def update(self, finite: bool) -> None:
        if finite:
            self.good_steps += 1
            if self.good_steps % self.growth_interval == 0:
                self.value *= 2.0
            return
        self.value /= 2.0
        self.good_steps = 0
        self.skipped += 1


COMPUTE_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}


def set_lr(optimizer: Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        if isinstance(group["lr"], torch.Tensor):
            group["lr"].fill_(lr)
        else:
            group["lr"] = lr


def configure_allocator() -> None:
    names = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
    if not any(os.environ.get(name) for name in names):
        for name in names:
            os.environ[name] = ALLOC_CONF
        if torch.cuda.is_available():
            torch.cuda.memory._set_allocator_settings(ALLOC_CONF)


def lr_at(step: int, steps: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_gib(device: torch.device, reserved: bool) -> float:
    if device.type != "cuda":
        return 0.0
    peak = (
        torch.cuda.max_memory_reserved(device)
        if reserved
        else torch.cuda.max_memory_allocated(device)
    )
    return round(peak / 2**30, 3)


def parse_mode(name: str | None) -> int | None:
    return None if name is None else int(Mode[name.upper()])


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def save_resume(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    step: int,
    cursor: int,
    scale: LossScale | None,
) -> None:
    generators = getattr(optimizer, "_generators", {})
    state = {
        "step": step,
        "cursor": cursor,
        "params": trainable_state(model),
        "optimizer": optimizer.state_dict(),
        "generators": {str(d): g.get_state() for d, g in generators.items()},
        "scale": None if scale is None else vars(scale),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_resume(
    path: Path, model: nn.Module, optimizer: Optimizer, scale: LossScale | None
) -> tuple[int, int]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    params = dict(model.named_parameters())
    missing = [n for n in state["params"] if n not in params]
    if missing or set(state["params"]) != {n for n, p in params.items() if p.requires_grad}:
        raise ValueError(f"{path} does not match this run's trainable parameters: {missing[:3]}")
    with torch.no_grad():
        for name, value in state["params"].items():
            params[name].copy_(value.to(params[name].device))
    optimizer.load_state_dict(state["optimizer"])
    generators = getattr(optimizer, "_generators", None)
    if generators is not None:
        for device_name, gen_state in state["generators"].items():
            device = torch.device(device_name)
            gen = torch.Generator(device=device)
            gen.set_state(gen_state)
            generators[device] = gen
    if scale is not None and state["scale"] is not None:
        for key, value in state["scale"].items():
            setattr(scale, key, value)
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return int(state["step"]), int(state["cursor"])


def keep_records_before(path: Path, step: int) -> None:
    if not path.exists():
        return
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    kept = [ln for ln in lines if json.loads(ln)["step"] < step]
    path.write_text("".join(ln + "\n" for ln in kept))


def main(
    argv: list[str] | None = None,
    on_phase: PhaseHook | None = None,
    on_model: Callable[[nn.Module], None] | None = None,
) -> None:
    configure_allocator()
    phase = on_phase or (lambda name: None)
    parser = argparse.ArgumentParser(description="Train one experiment arm")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--grad-accum", type=int, default=1, help="rows per step")
    parser.add_argument(
        "--micro-tokens",
        type=int,
        default=0,
        help="padded tokens per micro-batch; rows are stacked up to it (0: one row at a time)",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loss-chunk", type=int, default=256)
    parser.add_argument(
        "--complete-only",
        action="store_true",
        help="only complete rows; with final_code_end, only rows whose last code fits --seq-len",
    )
    parser.add_argument("--mode", choices=MODE_NAMES, help="separate arm: the mode it trains")
    parser.add_argument(
        "--only-mode",
        nargs="+",
        choices=MODE_NAMES,
        help="train these modes' weights, freeze the trunk and every other mode",
    )
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--moe-top-k", type=int, default=2)
    parser.add_argument("--aux-coef", type=float, default=0.01)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="chunked")
    parser.add_argument("--optim-chunk", type=int, default=DEFAULT_CHUNK)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--attention", choices=ATTENTION_CHOICES, default="auto")
    parser.add_argument("--compute-dtype", choices=list(COMPUTE_DTYPES), default="bfloat16")
    parser.add_argument("--dev", type=Path, help="set built by chained_transformer.devcheck")
    parser.add_argument("--dev-every", type=int, default=0, help="steps between dev checks")
    parser.add_argument("--dev-tokens", type=int, default=1024)
    parser.add_argument(
        "--dev-phrases",
        type=Path,
        help="tools.phrase_profile output; chat checks report its phrases per 1,000 words",
    )
    parser.add_argument(
        "--dev-rotate",
        type=int,
        default=1,
        help="split each dev kind into N slices, one per check in turn; the last check uses all",
    )
    parser.add_argument("--dev-batch", type=int, default=0, help="0 picks the largest that fits")
    parser.add_argument("--dev-loss", type=Path, help="held-out rows scored at every dev check")
    parser.add_argument("--dev-loss-rows", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=0, help="steps between resume saves")
    parser.add_argument("--resume", action="store_true", help="continue from OUT/resume.pt")
    parser.add_argument(
        "--route-all", choices=MODE_NAMES, help="send every token through this mode's weights"
    )
    args = parser.parse_args(argv)
    if (args.dev is None) != (args.dev_every == 0):
        parser.error("--dev and --dev-every go together")
    if (args.arm == "separate") != (args.mode is not None):
        parser.error("--mode is required for --arm separate and only valid there")
    if args.only_mode is not None and args.arm not in ("full", "lora"):
        parser.error("--only-mode needs --arm full or lora, the arms with per-mode weights")
    if args.route_all is not None and args.only_mode != [args.route_all]:
        parser.error("--route-all needs --only-mode set to the same mode")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    on_gpu = device.type == "cuda"
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_from_disk(str(args.data))
    if args.complete_only:
        rows = rows.filter(lambda complete: complete, input_columns="complete")
        if "final_code_end" in rows.column_names:
            rows = rows.filter(lambda end: end <= args.seq_len, input_columns="final_code_end")
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)

    model = load_base(args.base, device=device)
    use_attention(model, args.attention)
    model.config.use_cache = False
    cfg = SurgeryConfig(
        lora_rank=args.lora_rank, lora_alpha=2.0 * args.lora_rank, moe_top_k=args.moe_top_k
    )
    built = build(model, args.arm, cfg)
    if on_model is not None:
        on_model(model)
    only_modes = [int(Mode[m.upper()]) for m in args.only_mode] if args.only_mode else None
    configure_trainable(model, args.arm, only_modes, args.freeze_embeddings)
    if not args.no_grad_ckpt:
        model.activation_checkpointing_enable({"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(params, args.optimizer, args.lr, args.optim_chunk, args.seed)
    only_label = parse_mode(args.mode)
    route_all = parse_mode(args.route_all)
    if built.routing is not None:
        built.routing.force(route_all)
    half = args.compute_dtype == "float16"
    scale = LossScale() if half else None

    counts = param_counts(model)
    dev_items = devcheck.load(args.dev) if args.dev else []
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "params": counts, "rows": len(rows)}
    if args.dev:
        meta["dev"] = json.loads((args.dev / "source.json").read_text())
    resume_path = args.out / RESUME_FILE
    first = 0
    cursor = 0
    if args.resume and resume_path.exists():
        first, cursor = load_resume(resume_path, model, optimizer, scale)
        keep_records_before(args.out / "train.jsonl", first)
        keep_records_before(args.out / "dev.jsonl", first + 1)
        print(f"resumed at step {first}", flush=True)
    else:
        (args.out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
        for name in ("train.jsonl", "dev.jsonl"):
            (args.out / name).write_text("")
    log = (args.out / "train.jsonl").open("a")
    tokenizer = load_tokenizer(args.base) if dev_items else None
    profile = (
        tuple(r["phrase"] for r in json.loads(args.dev_phrases.read_text())["phrases"])
        if args.dev_phrases
        else ()
    )
    dev_settings = devcheck.DevSettings(
        answer_tokens=args.dev_tokens, batch_size=args.dev_batch, phrases=profile
    )

    held_rows = load_from_disk(str(args.dev_loss)) if args.dev_loss else None

    def held_out_loss() -> dict[str, Any]:
        assert held_rows is not None
        was_training = model.training
        model.eval()
        sums = torch.zeros(len(MODE_NAMES), dtype=torch.float64)
        counts = torch.zeros(len(MODE_NAMES), dtype=torch.float64)
        with torch.no_grad():
            for i in range(min(args.dev_loss_rows, len(held_rows))):
                batch = make_batch(held_rows[i], args.seq_len, device, None)
                if built.routing is not None:
                    built.routing.set(batch.mode_ids)
                losses = token_losses(model, batch, args.loss_chunk).double().cpu()
                valid = (batch.targets.reshape(-1) != IGNORE).cpu()
                labels = batch.target_labels.reshape(-1).cpu()[valid]
                sums.index_add_(0, labels, losses[valid])
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float64))
        model.train(was_training)
        out = {
            MODE_NAMES[i]: round(float(sums[i] / counts[i]), 5)
            for i in range(len(MODE_NAMES))
            if counts[i] > 0
        }
        out["all"] = round(float(sums.sum() / counts.sum().clamp(min=1)), 5)
        return out

    def dev_check(at: int) -> None:
        if not dev_items or tokenizer is None:
            return
        if built.routing is not None:
            built.routing.clear()
        sync(device)
        begin = time.perf_counter()
        parts = 1 if at == args.steps else args.dev_rotate
        part = (at // args.dev_every) % parts
        chosen = devcheck.rotation(dev_items, parts, part)
        result = devcheck.run(
            model, built.routing, tokenizer, chosen, args.out / "dev-work", dev_settings
        )
        result["slice"] = {"part": part, "of": parts}
        if held_rows is not None:
            result["heldout_loss"] = held_out_loss()
        record = {"step": at, **result, "seconds": round(time.perf_counter() - begin, 1)}
        with (args.out / "dev.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print("dev", json.dumps(record), flush=True)

    if first == 0:
        dev_check(0)
    if on_gpu:
        torch.cuda.reset_peak_memory_stats(device)
    step_times: list[float] = []
    tokens_per_step: list[int] = []
    for step in range(first, args.steps):
        lr = lr_at(step, args.steps, args.warmup, args.lr)
        set_lr(optimizer, lr)
        sync(device)
        start = time.perf_counter()
        sums = torch.zeros(len(MODE_NAMES), device=device)
        counts_by_label = torch.zeros(len(MODE_NAMES), device=device)
        aux_total = 0.0
        tokens = 0
        truncated = 0
        step_rows = []
        for _ in range(args.grad_accum):
            step_rows.append(rows[order[cursor % len(order)]])
            cursor += 1
        lengths = [min(len(r["input_ids"]) - 1, args.seq_len) for r in step_rows]
        for picked in micro_groups(lengths, args.micro_tokens):
            group = [step_rows[i] for i in picked]
            batch = stack_batches([make_batch(r, args.seq_len, device, only_label) for r in group])
            if route_all is not None:
                batch.mode_ids.fill_(route_all)
            truncated += sum(len(r["input_ids"]) > args.seq_len + 1 for r in group)
            if built.routing is not None:
                built.routing.set(batch.mode_ids)
            phase("forward")
            with torch.autocast(
                device.type, dtype=torch.float16, enabled=half, cache_enabled=False
            ):
                losses = token_losses(model, batch, args.loss_chunk)
                valid = batch.targets.reshape(-1) != IGNORE
                loss = row_mean_loss_sum(losses, batch.targets)
                aux = moe_aux_loss(model)
                if aux is not None:
                    loss = loss + args.aux_coef * aux * len(group)
                    aux_total += float(aux.detach()) * len(group)
            phase("backward")
            (loss * (scale.value if scale else 1.0) / args.grad_accum).backward()
            labels = batch.target_labels.reshape(-1)[valid]
            sums.index_add_(0, labels, losses[valid].detach())
            counts_by_label.index_add_(0, labels, torch.ones_like(labels, dtype=sums.dtype))
            tokens += sum(min(len(r["input_ids"]) - 1, args.seq_len) for r in group)
        phase("optimizer")
        if scale is not None:
            torch._foreach_mul_([p.grad for p in params if p.grad is not None], 1.0 / scale.value)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        finite = math.isfinite(grad_norm)
        if scale is not None:
            scale.update(finite)
        if finite or scale is None:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        phase("idle")
        sync(device)
        elapsed = time.perf_counter() - start
        step_times.append(elapsed)
        tokens_per_step.append(tokens)
        by_label = {
            MODE_NAMES[i]: round(float(sums[i] / counts_by_label[i]), 4)
            for i in range(len(MODE_NAMES))
            if counts_by_label[i] > 0
        }
        record = {
            "step": step,
            "loss": round(float(sums.sum() / counts_by_label.sum().clamp(min=1)), 4),
            "loss_by_label": by_label,
            "aux": round(aux_total / args.grad_accum, 4),
            "grad_norm": round(grad_norm, 4),
            "loss_scale": scale.value if scale else None,
            "lr": lr,
            "tokens": tokens,
            "truncated_rows": truncated,
            "step_s": round(elapsed, 3),
            "peak_alloc_gib": peak_gib(device, reserved=False),
            "peak_reserved_gib": peak_gib(device, reserved=True),
        }
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(
            f"step={step} loss={record['loss']} step_s={elapsed:.2f} "
            f"peak={record['peak_alloc_gib']}GiB",
            flush=True,
        )
        done = step + 1
        if args.dev_every and (done % args.dev_every == 0 or done == args.steps):
            dev_check(done)
        if args.save_every and done % args.save_every == 0 and done < args.steps:
            save_resume(resume_path, model, optimizer, done, cursor, scale)
    log.close()
    if resume_path.exists():
        resume_path.unlink()
    steady = step_times[2:] or step_times
    summary = {
        "arm": args.arm,
        "steps": args.steps,
        "seq_len": args.seq_len,
        "params": counts,
        "peak_alloc_gib": peak_gib(device, reserved=False),
        "peak_reserved_gib": peak_gib(device, reserved=True),
        "median_step_s": round(statistics.median(steady), 3),
        "tokens_per_s": round(sum(tokens_per_step[2:] or tokens_per_step) / sum(steady), 1),
        "device": torch.cuda.get_device_name(device) if on_gpu else "cpu",
        "optimizer": args.optimizer,
        "attention": attention_backend(model),
        "attention_math_fallbacks": len(FALLBACKS),
        "compute_dtype": args.compute_dtype,
        "skipped_steps": scale.skipped if scale else 0,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("training complete", json.dumps(summary))


if __name__ == "__main__":
    main()
