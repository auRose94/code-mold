"""The field with decision heads: identical to the plain field until taught."""

import os

import pytest
import torch

from nca_lm import decisions, jev
from nca_lm.model_2d_attn import NCA2DAttn_LM
from nca_lm.model_2d_attn_jev import DEFAULT_HEADS, HEADS, NCA2DAttnJev_LM

SHAPE = dict(vocab_size=32, d_model=8, hidden=16, grid_width=4, n_steps=3)


def _pair(**kw):
    torch.manual_seed(0)
    base = NCA2DAttn_LM(**SHAPE)
    torch.manual_seed(0)
    headed = NCA2DAttnJev_LM(**SHAPE, **kw)
    return base, headed


def test_the_heads_are_the_only_addition():
    base, headed = _pair()
    x = torch.randint(0, 32, (2, 12))
    assert torch.equal(base(x), headed(x))
    assert torch.equal(base(x, steps=1), headed(x, steps=1))
    _, states = headed.forward_states(x, steps=2)
    head_logits = headed.decisions(states)
    # right and stop by default; tier only when named, and never the only
    # thing a band's garden can teach: which depth it is
    assert set(head_logits) == {"right", "stop"} == set(DEFAULT_HEADS)
    assert set(HEADS) == {"right", "stop", "tier"}
    assert head_logits["right"].shape == (2, 12, 2)
    # zero: the uniform distribution, confidence 0
    assert all(torch.equal(h, torch.zeros_like(h)) for h in head_logits.values())
    first = head_logits["right"].softmax(-1)[0, 0].tolist()
    assert decisions.answer(first, "noul").confidence == 0.0


def test_named_heads_only_and_sanity_checks():
    _, headed = _pair(heads=["right"], tiers=5)
    assert set(headed.decisions(headed.forward_states(torch.randint(0, 32, (1, 6)))[1])) == {"right"}
    _, tiered = _pair(heads=["tier"], tiers=5)
    assert tiered.decisions(torch.zeros(2, 6, 8))["tier"].shape == (2, 6, 5)
    with pytest.raises(ValueError):
        NCA2DAttnJev_LM(**SHAPE, heads=["wrong"])
    with pytest.raises(ValueError):
        NCA2DAttnJev_LM(**SHAPE, heads=["tier"], tiers=1)


def test_generation_is_the_fields_own():
    base, headed = _pair()
    prompt = torch.randint(0, 32, (1, 5))
    a = base.generate(prompt, max_new_tokens=6, temperature=0.0, seed=0)
    b = headed.generate(prompt, max_new_tokens=6, temperature=0.0, seed=0)
    assert torch.equal(a, b)


def test_a_head_learns_to_read_its_state():
    torch.manual_seed(0)
    headed = NCA2DAttnJev_LM(**SHAPE, heads=["stop"])
    opt = torch.optim.Adam([headed.head_w["stop"], headed.head_b["stop"]], lr=0.1)
    # settled states the size of the field's own, the answer in one channel
    stops = torch.arange(24).reshape(2, 12) % 3 == 0
    states = torch.randn(2, 12, 8) * 0.04
    states[..., 3] = torch.where(stops, 0.2, -0.2)
    labels = {"stop": stops.long()}
    for _ in range(200):
        loss = sum(jev.head_losses(headed.decisions(states), labels).values())
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.02
    scores = jev.head_scores(headed.decisions(states), labels)["stop"]
    assert scores["acc"] == 1.0 and scores["ece"] < 0.05


def test_a_heads_loss_reaches_the_rule_once_the_head_has_moved():
    torch.manual_seed(0)
    headed = NCA2DAttnJev_LM(**SHAPE, heads=["stop"])
    x = torch.randint(0, 32, (2, 12))
    labels = {"stop": jev.stop_labels(x.roll(-1, dims=1), {7})}

    def loss():
        return sum(jev.head_losses(
            headed.decisions(headed.forward_states(x)[1]), labels).values())

    # a zero head reads nothing, so its loss asks nothing of the field yet
    loss().backward()
    assert headed.head_w["stop"].grad.abs().sum() > 0
    assert headed.emb.weight.grad.abs().sum() == 0
    # once the head has moved, the field is asked to carry the answer
    with torch.no_grad():
        headed.head_w["stop"].normal_()
    headed.zero_grad()
    loss().backward()
    assert headed.emb.weight.grad.abs().sum() > 0


def test_checkpoint_round_trip(tmp_path):
    import generate
    _, headed = _pair(heads=["right", "tier"], tiers=3, head_kind="log", clock=4)
    path = str(tmp_path / "jev.pt")
    torch.save({"config": {"arch": "field2d-attn-jev", "d_model": 8, "hidden": 16,
                           "grid_width": 4, "steps": 3, "seed": 0,
                           "heads": "right,tier", "tiers": 3, "head_kind": "log",
                           "clock": 4},
                "vocab_size": 32, "best_val": 1.0,
                "state_dict": headed.state_dict()}, path)
    tokenizer = str(tmp_path / "tok.json")
    from nca_lm.data import train_tokenizer
    train_tokenizer("some text to tokenise", vocab_size=280, path=tokenizer)
    model, _ = generate.load_model(path, device="cpu", tokenizer_path=tokenizer)
    assert isinstance(model, NCA2DAttnJev_LM)
    assert model.head_names == ("right", "tier") and model.tiers == 3
    assert model.head_kind == "log" and model.clock is not None
    x = torch.randint(0, 32, (1, 8))
    assert torch.equal(model(x), headed(x))


def test_trains_with_heads_and_scores_them(tmp_path):
    from test_tier_train_smoke import _garden, _train
    out, _ = _garden(tmp_path)
    proc, log, model_path = _train(
        tmp_path, out, ["--clock", "2"], arch="field2d-attn-jev")
    assert proc.returncode == 0, log
    assert "arch=field2d-attn-jev" in log
    assert "heads=['right', 'stop']" in log
    heads = [line for line in log.splitlines() if line.lstrip().startswith("heads")]
    assert heads and "T1:" in heads[-1] and "T2:" in heads[-1]
    assert all(name in heads[-1] for name in ("right", "stop"))

    # the checkpoint names the model class and keeps every head
    import generate
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    assert ckpt["config"]["tiers"] == 2
    assert any(k.startswith("head_w.right") for k in ckpt["state_dict"])
    model, _ = generate.load_model(model_path, device="cpu",
                                   tokenizer_path=os.path.join(out, "tokenizer.json"))
    assert isinstance(model, NCA2DAttnJev_LM)
    assert model.head_names == DEFAULT_HEADS and model.tiers == 2
