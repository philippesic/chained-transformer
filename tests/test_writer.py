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
        replace(ROWS[-1], revision="50%")
    path = tmp_path / "pairs"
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
