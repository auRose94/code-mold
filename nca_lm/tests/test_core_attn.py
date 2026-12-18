"""The attention hop's pool: whole, a block of rows at a time, the last row."""

import pytest
import torch
import torch.nn.functional as F

from nca_lm import core_attn


def _weights(d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(d, d, generator=g) / d ** 0.5 for _ in range(3))


def test_each_row_is_a_softmax_over_the_cells_behind_it():
    states = torch.randn(2, 9, 8)
    wq, wk, wv = _weights()
    out = core_attn.causal_attention_pool(states, wq, wk, wv)
    q, k, v = (F.linear(states, w) for w in (wq, wk, wv))
    scores = q @ k.transpose(-2, -1) / 8 ** 0.5
    for i in (0, 4, 8):
        weights = scores[:, i, :i + 1].softmax(-1)
        assert torch.allclose(out[:, i], (weights.unsqueeze(1) @ v[:, :i + 1])[:, 0],
                              atol=1e-6)


def test_the_blocked_pool_is_the_pool_outside_a_gradient(monkeypatch):
    states = torch.randn(2, 37, 8)
    weights = _weights()
    with torch.no_grad():
        whole = core_attn.causal_attention_pool(states, *weights)
        blocked = core_attn.causal_attention_pool_blocked(states, *weights, block=8)
    assert torch.allclose(blocked, whole, atol=1e-6)
    # a long context outside a gradient takes the blocked road by itself
    monkeypatch.setattr(core_attn, "LONG", 16)
    with torch.no_grad():
        assert torch.allclose(core_attn.causal_attention_pool(states, *weights),
                              whole, atol=1e-6)
    # inside one it keeps the whole matrix, which is what backward needs
    monkeypatch.setattr(core_attn, "causal_attention_pool_blocked",
                        lambda *a, **k: pytest.fail("blocked inside a gradient"))
    states.requires_grad_(True)
    assert core_attn.causal_attention_pool(states, *weights).grad_fn is not None


def test_the_last_row_is_the_pools_last_row():
    states = torch.randn(2, 37, 8)
    weights = _weights()
    with torch.no_grad():
        whole = core_attn.causal_attention_pool(states, *weights)[:, -1:]
        last = core_attn.causal_attention_last(states, *weights)
    assert last.shape == (2, 1, 8)
    assert torch.allclose(last, whole, atol=1e-6)
    # nothing is kept for a gradient
    states.requires_grad_(True)
    assert core_attn.causal_attention_last(states, *weights).grad_fn is None
