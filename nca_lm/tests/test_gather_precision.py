"""Neighbourhoods are gathered in the autocast dtype (memory, not maths)."""

import pytest
import torch

from nca_lm import core, core_2d, core_3d, core_4d

BUILDERS = [
    lambda s: core_2d.build_causal_percept_2d(s, 4),
    lambda s: core_3d.build_causal_percept_3d(s, 4, 4),
    lambda s: core_4d.build_causal_percept_4d(s, 4, 4, 2),
]


@pytest.mark.parametrize("build", BUILDERS, ids=["2d", "3d", "4d"])
def test_outside_autocast_nothing_changes(build):
    states = torch.randn(2, 64, 8)
    assert build(states).dtype == torch.float32


@pytest.mark.parametrize("build", BUILDERS, ids=["2d", "3d", "4d"])
def test_under_autocast_the_same_slots_in_low_precision(build):
    torch.manual_seed(0)
    states = torch.randn(2, 64, 8, requires_grad=True)
    full = build(states)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        low = build(states)
    assert low.dtype == torch.bfloat16
    # Same neighbourhood, rounded to bf16.
    assert torch.allclose(low.float(), full, atol=1e-2)
    # Gradients still reach the states.
    low.float().square().sum().backward()
    assert states.grad is not None and torch.isfinite(states.grad).all()


def test_gather_dtype_follows_the_autocast_setting():
    states = torch.randn(1, 4, 4)
    assert core.gather_dtype(states) == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert core.gather_dtype(states) == torch.bfloat16
    assert core.gather_dtype(states) == torch.float32
    assert core.gather_dtype(states.double()) == torch.float64
