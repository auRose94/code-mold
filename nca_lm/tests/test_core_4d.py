"""Tests for the 4D wrapped-hyperprism field.

Smallest legal grid for hand checks: W=2, H=2, Z=2 (slab = 8; thin-grid
constraint W*H*(Z-1) = 4 >= W+1 = 3 satisfied). Cell 12 = (x=0, y=0, z=1,
l=1) has 14 valid neighbors: the whole w=0 slab except x-negative (flats
0-7), the z=0 plane row/positions (8, 9, 10, 11), the y+1 row (10, 11
again), and left is masked (x=0).
"""

import torch
import pytest

from nca_lm import core
from nca_lm.core_4d import (build_causal_percept_4d, causal_offsets_4d,
                            settle_4d, step_field_4d)
from nca_lm.model_4d import NCA4D_LM


def slots_at(states, width, height, depth, i):
    p = build_causal_percept_4d(states, width, height, depth)
    D = states.shape[-1]
    return p[0, i].view(41, D)[:, 0].tolist()


class TestOffsets4D:
    def test_forty_causal_offsets(self):
        assert len(causal_offsets_4d()) == 40
        assert len(set(causal_offsets_4d())) == 40

    def test_no_forward_offsets(self):
        # Every offset must be non-positive in the layer axis, and never
        # forward in more than one axis at a time without a dominating
        # behind-axis. Simplest sound check: flat delta <= 0 on a wide grid.
        W, H, Z = 8, 8, 8
        for dx, dy, dz, dl in causal_offsets_4d():
            delta = dx + W * dy + W * H * dz + W * H * Z * dl
            assert delta < 0 or (delta <= 0), (dx, dy, dz, dl, delta)


class TestPercept4D:
    def test_shape_and_slot_count(self):
        s = torch.randn(2, 16, 3)
        assert build_causal_percept_4d(s, 2, 2, 2).shape == (2, 16, 123)

    def test_thin_grid_raises(self):
        # W*H*(Z-1) = 2*1*1 = 2 < W+1 = 3: causality would break silently.
        with pytest.raises(ValueError, match="too thin"):
            build_causal_percept_4d(torch.randn(1, 8, 2), 2, 1, 2)

    def test_cell12_sees_both_full_slabs(self):
        s = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
        got = slots_at(s, 2, 2, 2, 12)
        # Cell 12 = (x=0, y=0, z=1, l=1). Slot order is dl-major: the 27
        # l-1 slots (dz outer, dy middle, dx inner), then z-plane 9, row 3,
        # left 1. x=0 masks all dx=-1; y=0 masks all dy=-1; z+1=2 masks
        # dz=+1 in the l-1 slab.
        assert got[0] == 12.0
        # l-1 slab, dz=-1 group (y=-1 masked; y=0 -> flats 0,1; y=+1 -> 2,3):
        assert got[1:10] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 3.0]
        # l-1 slab, dz=0 group (same masks -> flats 4,5,6,7):
        assert got[10:19] == [0.0, 0.0, 0.0, 0.0, 4.0, 5.0, 0.0, 6.0, 7.0]
        # l-1 slab, dz=+1 group: z+1 = 2 > depth-1 -> all masked:
        assert got[19:28] == [0.0] * 9
        # z=-1 plane (dw=0): y=-1 masked; y=0 -> 8, 9; y=+1 -> 10, 11:
        assert got[28:37] == [0.0, 0.0, 0.0, 0.0, 8.0, 9.0, 0.0, 10.0, 11.0]
        # y=-1 row (dw=0, dz=0): y=0 -> all masked:
        assert got[37:40] == [0.0, 0.0, 0.0]
        # left (dx=-1): x=0 -> masked:
        assert got[40] == 0.0

    def test_causality_last_cell_isolated(self):
        torch.manual_seed(0)
        s = torch.randn(1, 16, 3)
        p_before = build_causal_percept_4d(s, 2, 2, 2)
        s2 = s.clone()
        s2[0, 15] += 100.0
        p_after = build_causal_percept_4d(s2, 2, 2, 2)
        # Cell 15 is the last: nothing can have it as a 4D neighbor.
        assert torch.equal(p_before[0, :15], p_after[0, :15])
        assert not torch.equal(p_before[0, 15], p_after[0, 15])

    def test_step_residual_form(self):
        torch.manual_seed(0)
        states = torch.randn(2, 16, 4)
        g = torch.Generator().manual_seed(1)
        w1 = torch.randn(32, 41 * 4, generator=g) * 0.05
        b1 = torch.zeros(32)
        w2 = torch.randn(4, 32, generator=g) * 0.05
        b2 = torch.zeros(4)
        out = step_field_4d(states, 2, 2, 2, (w1, b1, w2, b2))
        expected = states + core.mlp(
            build_causal_percept_4d(states, 2, 2, 2), w1, b1, w2, b2)
        assert torch.allclose(out, expected)


class TestNCA4DModel:
    def _scaled_model(self, vocab=19, d=12, hidden=16):
        torch.manual_seed(0)
        m = NCA4D_LM(vocab_size=vocab, d_model=d, hidden=hidden,
                     grid_width=2, grid_height=2, grid_depth=2,
                     grid_layers=2, n_steps=4)
        with torch.no_grad():
            m.w1.mul_(6.0)
            m.w2.mul_(6.0)
            m.w_out.mul_(2.0)
        return m

    def test_forward_shape(self):
        m = NCA4D_LM(vocab_size=37, d_model=16, hidden=16, grid_width=2,
                     grid_height=2, grid_depth=2, grid_layers=2, n_steps=3)
        idx = torch.randint(0, 37, (2, 16))
        assert m(idx).shape == (2, 16, 37)

    def test_incremental_generation_matches_batch(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        gen = m.generate(prompt, max_new_tokens=5, temperature=0)
        assert torch.equal(gen[:, :6], prompt)
        cur = prompt
        for t in range(5):
            with torch.no_grad():
                full = m(cur)
            assert int(full[0, -1].argmax()) == int(gen[0, 6 + t]), (
                f"step {t}: batch != incremental")
            cur = torch.cat([cur, gen[:, 6 + t: 7 + t]], dim=1)
        assert torch.equal(cur, gen)

    def test_generation_wraps_across_layer_boundary(self):
        # Prompt shorter than the slab (8) forces generated cells across the
        # l=0 -> l=1 boundary, exercising slab perception during generation.
        torch.manual_seed(0)
        m = self._scaled_model(vocab=23)
        prompt = torch.randint(0, 23, (1, 4))
        gen = m.generate(prompt, max_new_tokens=6, temperature=0)
        cur = prompt
        for t in range(6):
            with torch.no_grad():
                full = m(cur)
            assert int(full[0, -1].argmax()) == int(gen[0, 4 + t])
            cur = torch.cat([cur, gen[:, 4 + t: 5 + t]], dim=1)

    def test_batched_generation(self):
        torch.manual_seed(0)
        m = NCA4D_LM(vocab_size=13, d_model=8, hidden=8, grid_width=2,
                     grid_height=2, grid_depth=2, grid_layers=2, n_steps=2)
        prompt = torch.randint(0, 13, (2, 4))
        gen = m.generate(prompt, max_new_tokens=3, temperature=0.9, top_k=5,
                         seed=1)
        assert gen.shape == (2, 7)