from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from chained_transformer.data import encode, read_pairs, sequence
from chained_transformer.generate import Session
from chained_transformer.model import Route
from chained_transformer.runtime import load, restore, save
from chained_transformer.train import Recipe, scores

ROWS = read_pairs(Path("examples/pairs.jsonl"))
ROW = ROWS[0]


def test_pair_guards(tmp_path: Path) -> None:
    for changes in (
        {"thinking": " "},
        {"prompt": "<|im_start|>"},
        {"revision": "missing"},
        {"revision": ROW.revision.replace("len(items)", "len(items) + 1")},
    ):
        with pytest.raises(ValueError):
            type(ROW)(**{**asdict(ROW), **changes})
    with pytest.raises(ValueError, match="literal"):
        replace(ROWS[2], revision="50%")
    path = tmp_path / "pairs"
    path.write_text(json.dumps(asdict(ROW)))
    with pytest.raises(ValueError, match="missing an audience"):
        read_pairs(path)
    path.write_text("\n".join(json.dumps(asdict(r)) for r in (ROW, replace(ROWS[1], split="dev"))))
    with pytest.raises(ValueError, match=":2: .*crosses splits"):
        read_pairs(path)


@pytest.mark.parametrize(("targets", "count"), [("mlp", 6), ("qo+mlp", 10), ("all", 14)])
def test_training_and_cached_switches(targets: str, count: int, tmp_path: Path) -> None:
    model, tok = load("tiny", 4, targets, 5, "cpu")
    assert len(model.adapters) == count
    assert all(k.endswith(("down.weight", "up.weight")) for k in model.weights())
    seq = sequence(ROW, tok, ROW.revision)
    prefix = encode(tok, ROW.handoff)
    start = len(prefix) - 1
    first_code = ROW.revision.index("len(items)\n```") + len(prefix) + 2
    assert seq.prose[start] and not seq.prose[first_code - 1]
    base = model(seq.ids, seq.prose, Route.BASE).logits
    assert not any(a.calls for a in model.adapters)
    torch.testing.assert_close(model(seq.ids, seq.prose, Route.WRITER).logits, base)
    optimizer = torch.optim.AdamW(model.weights().values(), lr=0.01)
    loss = Recipe().loss(model, tok, ROW, Route.WRITER)
    loss.backward()
    assert all(
        a.up.weight.grad is not None and a.up.weight.grad.abs().sum() > 0 for a in model.adapters
    )
    optimizer.step()
    assert Recipe().loss(model, tok, ROW, Route.WRITER) < loss
    calls = [a.calls for a in model.adapters]
    assert torch.equal(model(seq.ids, seq.prose, Route.BASE).logits, base)
    assert calls == [a.calls for a in model.adapters]
    routed = model(seq.ids, seq.prose, Route.WRITER).logits
    assert torch.equal(routed[:, :start], base[:, :start])
    assert not torch.equal(routed[:, start], base[:, start])
    assert not torch.equal(
        model(seq.ids, seq.prose, Route.ALWAYS).logits[:, :start], base[:, :start]
    )
    save(model, tmp_path / "adapter")
    new, _ = load("tiny", 4, targets, 5, "cpu")
    restore(new, tmp_path / "adapter")
    session = Session(new, tok, Route.WRITER)
    session.advance(seq.ids[:start])
    assert session.active == 0 and not any(a.calls for a in new.adapters)
    for i in range(start, len(seq.ids)):
        token = session.advance([seq.ids[i]])
        torch.testing.assert_close(token, routed[0, i], atol=1e-6, rtol=1e-5)
        assert session.active == sum(seq.prose[: i + 1])
    assert all(a.calls == sum(seq.prose) for a in new.adapters)
    follow = encode(tok, "\n" + ROWS[-1].prefix)
    result = session.advance(follow)
    assert session.active == sum(seq.prose)
    combined = new(seq.ids + follow, seq.prose + [False] * len(follow), Route.WRITER)
    torch.testing.assert_close(result, combined.logits[0, -1])


def test_dpo_reference_and_masks() -> None:
    model, tok = load("tiny", 4, "qo+mlp", 1, "cpu")
    recipe = Recipe("dpo", replay=0, kl=0)
    loss = recipe.loss(model, tok, ROW, Route.WRITER)
    assert float(loss.detach()) == pytest.approx(math.log(2))
    loss.backward()
    assert (
        sum(float(p.grad.abs().sum()) for p in model.weights().values() if p.grad is not None) > 0
    )
    seq = sequence(ROW, tok, ROW.original)
    selected, _ = scores(model, seq, Route.ALWAYS, prose_only=True)
    assert len(selected) == sum(seq.prose[:-1])
    with pytest.raises(ValueError):
        recipe.loss(model, tok, ROWS[-1], Route.ALWAYS)
    with pytest.raises(ValueError):
        recipe.loss(model, tok, ROW, Route.BASE)


@pytest.mark.parametrize("route", [Route.WRITER, Route.ALWAYS])
def test_recomputed_gradients_match_full_projection(route: Route) -> None:
    model, tok = load("tiny", 4, "qo+mlp", 5, "cpu")
    with torch.no_grad():
        for a in model.adapters:
            a.up.weight.normal_(0, 0.04)
    seq = sequence(ROW, tok, ROW.revision)
    start = seq.prompt_length - 1
    ids = seq.ids[:-1]
    masks = seq.prose[:-1]
    with torch.no_grad():
        prior = model(ids, masks, Route.BASE).logits[0, start:].log_softmax(-1)
    logp = model(ids, masks, route).logits[0, start:].log_softmax(-1)
    expected = logp.gather(1, torch.tensor(seq.ids[start + 1 :])[:, None]).flatten()
    divergence = torch.nn.functional.kl_div(logp, prior, log_target=True, reduction="none").sum(-1)
    (divergence - expected).mean().backward()
    gradients = {name: p.grad.clone() for name, p in model.weights().items() if p.grad is not None}
    assert gradients.keys() == model.weights().keys()
    model.zero_grad(set_to_none=True)
    model.checkpoint_layers()
    model.train()
    widths = []
    hook = model.base.lm_head.register_forward_pre_hook(
        lambda _, args: widths.append(args[0].shape[0])
    )
    actual, kl = scores(model, seq, route, prose_only=False, reference=True, chunk=11)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kl, divergence)
    calls = model.routing.calls
    (kl - actual).mean().backward()
    hook.remove()
    assert max(widths) == 11 and model.routing.calls > calls
    assert model.routing.mask is None
    for name, p in model.weights().items():
        torch.testing.assert_close(p.grad, gradients[name], atol=1e-6, rtol=1e-4)


def test_supervision_never_replays_rejected_prose() -> None:
    model, tok = load("tiny", 4, "qo+mlp", 0, "cpu")
    recipe = Recipe()
    for route in (Route.WRITER, Route.ALWAYS):
        loss = recipe.loss(model, tok, ROW, route)
        rewritten = replace(
            ROW, original=ROW.original.replace("Here is the solution.", "Bad advice.")
        )
        assert torch.equal(loss, recipe.loss(model, tok, rewritten, route))


@pytest.mark.parametrize("route", list(Route))
def test_batched_decode_matches_separate_prefixes(route: Route) -> None:
    from chained_transformer.generate import complete_batch

    model, tok = load("tiny", 4, "qo+mlp", 123, "cpu")
    with torch.no_grad():
        for a in model.adapters:
            a.up.weight.normal_(0, 0.2)
    prompts = [ROW.prefix, ROWS[-1].handoff, ROW.handoff + "\n\n```python\n"]
    batched = complete_batch(model, tok, route, prompts, 8)
    for result, prefix in zip(batched, prompts, strict=True):
        session = Session(model, tok, route)
        expected, done = session.complete(prefix, 8)
        assert result.response == expected and done == (result.stop == "turn_end")
        assert result.stop == session.stop
        assert (result.calls > 0) == (result.active > 0)
    if route == Route.WRITER:
        assert [r.active for r in batched] == [0, 8, len("\n\n```python\n")]
        assert [r.calls for r in batched] == [0, 8 * len(model.adapters), len(model.adapters)]
    if route == Route.BASE:
        assert model.routing.calls == 0


@pytest.mark.parametrize("route", [Route.BASE, Route.WRITER])
def test_followup_counts_each_turn(route: Route, monkeypatch: pytest.MonkeyPatch) -> None:
    from evals.compare import answer

    model, tok = load("tiny", 4, "mlp", 5, "cpu")
    tokens = iter(b"<think>x</think>25%<|im_end|> <think>y</think>50%<|im_end|> ")

    def next_token(hidden: torch.Tensor) -> torch.Tensor:
        logits = hidden.new_zeros((*hidden.shape[:-1], 256))
        logits[..., next(tokens)] = 1
        return logits

    monkeypatch.setattr(model.base.lm_head, "forward", next_token)
    result = answer(model, tok, ROWS[-1], route, 64, False)
    assert result.exact and result.followup_pass
    assert result.calls == result.followup_calls == result.active * len(model.adapters)
    assert result.active == result.followup_active
    assert (result.followup_calls > 0) == (route == Route.WRITER)
