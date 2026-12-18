"""The per-step clock: absent by default, inert at zero, exact in generation."""

import pytest
import torch

from nca_lm import core
from nca_lm.model_2d_attn import NCA2DAttn_LM


def _model(**kw):
    torch.manual_seed(0)
    return NCA2DAttn_LM(vocab_size=32, d_model=8, hidden=16, grid_width=4,
                        n_steps=4, **kw)


def test_no_clock_unless_asked_for():
    assert _model().clock is None
    assert _model(clock=0).clock is None
    assert tuple(_model(clock=6).clock.shape) == (6, 8)


def test_a_zero_clock_leaves_the_model_unchanged():
    plain, clocked = _model(), _model(clock=6)
    x = torch.randint(0, 32, (2, 12))
    assert torch.equal(plain(x), clocked(x))
    assert torch.equal(plain(x, steps=2), clocked(x, steps=2))
    assert clocked.clock.abs().sum() == 0


def test_only_a_clock_lets_the_rule_tell_steps_apart():
    plain, clocked = _model(), _model(clock=6)
    x = torch.randint(0, 32, (2, 12))
    assert torch.equal(plain(x, steps=1), plain(x, steps=1))
    with torch.no_grad():
        clocked.clock.normal_(std=0.5)
    assert not torch.allclose(clocked(x, steps=1), clocked(x, steps=2))


def test_settle_indexed_tells_each_step_its_index():
    seen = []

    def step(states, dropout, t):
        seen.append(t)
        # a product saves its inputs for backward, so a checkpointed segment
        # of these has to be recomputed
        return states * states + float(t)

    def unrolled(x, n):
        for t in range(n):
            x = x * x + float(t)
        return x

    x = torch.arange(1, 7, dtype=torch.float32).reshape(1, 2, 3)
    for segment in (0, 1, 2):
        seen.clear()
        out = core.settle_indexed(step, x, 5, None, segment)
        assert torch.allclose(out, unrolled(x, 5))
        assert seen == list(range(5))

    seen.clear()
    y = x.clone().requires_grad_()
    core.settle_indexed(step, y, 5, None, 2).sum().backward()
    # once in forward and once again in backward: a recomputed step is told
    # the index it had in forward
    assert sorted(seen) == sorted(2 * list(range(5)))
    assert y.grad is not None


@pytest.mark.parametrize("segment", [0, 1, 2, 3])
def test_indexed_and_plain_settling_agree_for_an_index_blind_step(segment):
    def blind(states, dropout, t):
        return states * 1.5 + 1.0

    x = torch.randn(2, 3, 4)
    a = core.settle_checkpointed(lambda s, d: blind(s, d, 0), x, 5, None, segment)
    b = core.settle_indexed(blind, x, 5, None, segment)
    assert torch.allclose(a, b)


def test_gradient_reaches_the_clock_of_the_steps_that_ran():
    m = _model(clock=6)
    m(torch.randint(0, 32, (1, 10))).square().sum().backward()
    assert m.clock.grad is not None
    assert m.clock.grad[:4].abs().sum() > 0
    # the model settles four steps; the last two vectors never ran
    assert m.clock.grad[4:].abs().sum() == 0


def test_generation_matches_the_batch_forward_step_by_step():
    m = _model(clock=6)
    with torch.no_grad():
        m.clock.normal_(std=0.5)
    prompt = torch.randint(0, 32, (1, 6))
    m.n_steps = 3
    out = m.generate(prompt, max_new_tokens=8, temperature=1.0, top_k=1,
                     repetition_penalty=1.0, seed=0)
    ids = prompt
    for k in range(8):
        nxt = m(ids, steps=3)[0, -1].argmax().reshape(1, 1)
        assert out[0, 6 + k] == nxt[0, 0]
        ids = torch.cat([ids, nxt], dim=1)


def test_checkpointing_does_not_change_a_clocked_model():
    m = _model(clock=6)
    with torch.no_grad():
        m.clock.normal_(std=0.5)
    m.train()
    x = torch.randint(0, 32, (2, 12))
    plain = m(x, steps=4)
    plain.square().sum().backward()
    expected = m.clock.grad.clone()
    m.zero_grad()
    m.grad_checkpoint = True
    again = m(x, steps=4)
    again.square().sum().backward()
    assert torch.allclose(plain, again, atol=1e-5)
    assert torch.allclose(expected, m.clock.grad, atol=1e-5)


def test_a_sweep_of_a_clocked_checkpoint_keeps_its_clock():
    import tsweep
    cfg = {"vocab": 32, "d_model": 8, "hidden": 16, "grid_width": 4, "clock": 6}
    swept = tsweep.build_model("field2d-attn", cfg, 3)
    assert tuple(swept.clock.shape) == (6, 8) and swept.n_steps == 3
    assert tsweep.build_model("field2d-attn", cfg | {"clock": 0}, 3).clock is None


def test_a_readout_that_reads_the_clock_generates_what_its_forward_says():
    m = _model(clock=6, clock_read=True)
    with torch.no_grad():
        m.clock.normal_(std=0.5)
    x = torch.randint(0, 32, (1, 6))
    out = m.generate(x, max_new_tokens=8, temperature=0.0, steps=3)
    ids = x
    for k in range(8):
        nxt = m(ids, steps=3)[0, -1].argmax().reshape(1, 1)
        assert out[0, 6 + k] == nxt[0, 0]
        ids = torch.cat([ids, nxt], dim=1)
    # the readout sees the depth as the step's clock vector, nothing more
    states = torch.randn(2, 5, 8)
    assert torch.allclose(m._out(states, 4) - m._out(states, 2),
                          (m.clock[4] - m.clock[2]).expand(2, 5, 8))
    assert torch.equal(_model(clock=6)._out(states, 4), states)
    assert _model(clock=6).clock_read is False
