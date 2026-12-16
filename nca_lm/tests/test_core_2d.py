"""Tests for the 2D wrapped-grid field: perception wiring, causality,
exactness of incremental generation.

Grid convention (width W=4 for hand checks): token i lives at
(r, c) = (i // W, i % W); neighbors of cell i are [self, left, up-left,
up, up-right] — all strictly behind i in raster order.
"""

import torch

from nca_lm import core
from nca_lm.core_2d import build_causal_percept_2d, settle_2d, step_field_2d
from nca_lm.model_2d import NCA2D_LM


def percept_at(states, width, i):
    """Perception vector of cell i, as a flat list of per-dim first values."""
    p = build_causal_percept_2d(states, width)
    D = states.shape[-1]
    return p[0, i].view(5, D)[:, 0].tolist()


def position_coded_states(L, D=1):
    """states[0, i, 0] = i for every cell."""
    return torch.arange(L, dtype=torch.float32).view(1, L, 1)


class TestPercept2D:
    def test_middle_cell_sees_full_neighborhood(self):
        s = position_coded_states(8)
        # i=6 with W=4 -> (r=1, c=2): left 5, up-left 1, up 2, up-right 3.
        assert percept_at(s, 4, 6) == [6.0, 5.0, 1.0, 2.0, 3.0]

    def test_line_start_wraps_up_left_to_previous_line_end(self):
        s = position_coded_states(8)
        # i=4 -> (1, 0): no left, no up-left; up 0; up-right 1. The wrap
        # Rose described: a line's first cell reads the previous line's end
        # only via up-left, which is masked — its up *is* the previous line.
        assert percept_at(s, 4, 4) == [4.0, 0.0, 0.0, 0.0, 1.0]

    def test_line_end_has_no_up_right(self):
        s = position_coded_states(8)
        # i=7 -> (1, 3=W-1): up-right would be position 4+... masked.
        assert percept_at(s, 4, 7) == [7.0, 6.0, 2.0, 3.0, 0.0]

    def test_first_row_has_no_up_neighbors(self):
        s = position_coded_states(8)
        assert percept_at(s, 4, 2) == [2.0, 1.0, 0.0, 0.0, 0.0]
        assert percept_at(s, 4, 0) == [0.0, 0.0, 0.0, 0.0, 0.0]

    def test_percept_width_is_five_by_d(self):
        s = torch.randn(2, 9, 3)
        assert build_causal_percept_2d(s, 4).shape == (2, 9, 15)

    def test_invalid_width_raises(self):
        try:
            build_causal_percept_2d(torch.randn(1, 4, 2), 0)
            assert False, "expected ValueError"
        except ValueError:
            pass


class TestCausality2D:
    def test_mutating_future_leaves_past_untouched(self):
        # Mutating cell m only affects cells m, m+1, m+W-1, m+W, m+W+1.
        torch.manual_seed(0)
        s = torch.randn(1, 12, 3)
        p_before = build_causal_percept_2d(s, 4)
        s2 = s.clone()
        s2[0, 5] += 100.0
        p_after = build_causal_percept_2d(s2, 4)
        assert torch.equal(p_before[0, :5], p_after[0, :5])
        # And exactly the expected cells changed.
        for j in (5, 6, 8, 9, 10):
            assert not torch.equal(p_before[0, j], p_after[0, j])

    def test_step_residual_form(self):
        torch.manual_seed(0)
        states = torch.randn(2, 8, 4)
        g = torch.Generator().manual_seed(1)
        w1 = torch.randn(32, 20, generator=g) * 0.05  # (hidden, 5*4)
        b1 = torch.zeros(32)
        w2 = torch.randn(4, 32, generator=g) * 0.05
        b2 = torch.zeros(4)
        out = step_field_2d(states, 4, (w1, b1, w2, b2))
        expected = states + core.mlp(build_causal_percept_2d(states, 4),
                                     w1, b1, w2, b2)
        assert torch.allclose(out, expected)

    def test_settle_zero_steps_is_identity(self):
        states = torch.randn(1, 8, 4)
        params = (torch.zeros(4, 20), torch.zeros(4),
                  torch.zeros(4, 4), torch.zeros(4))
        assert torch.equal(settle_2d(states, 4, params, 0), states)


class TestModel2D:
    def test_forward_shape(self):
        m = NCA2D_LM(vocab_size=37, d_model=16, hidden=16, grid_width=4,
                     n_steps=3)
        idx = torch.randint(0, 37, (2, 10))
        assert m(idx).shape == (2, 10, 37)

    def test_rule_is_cheap(self):
        # 5-neighbour perception: the rule should be ~4x smaller than the
        # 1D rule at radius 20 — that's the point of the promotion.
        m = NCA2D_LM(vocab_size=8192, d_model=128, hidden=128, grid_width=64,
                     n_steps=16)
        rule = m.w1.numel() + m.w2.numel() + m.b1.numel() + m.b2.numel()
        assert rule < 200_000

    def test_incremental_generation_matches_batch(self):
        torch.manual_seed(0)
        m = NCA2D_LM(vocab_size=19, d_model=12, hidden=16, grid_width=4,
                     n_steps=4)
        with torch.no_grad():
            m.w1.mul_(6.0)
            m.w2.mul_(6.0)
            m.w_out.mul_(2.0)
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

    def test_generation_wraps_across_row_boundary(self):
        # Prompt shorter than W forces generated cells to cross the 0->1
        # row boundary, exercising up-left wrapping during generation.
        torch.manual_seed(0)
        m = NCA2D_LM(vocab_size=23, d_model=8, hidden=8, grid_width=3,
                     n_steps=3)
        with torch.no_grad():
            m.w1.mul_(5.0)
            m.w2.mul_(5.0)
        prompt = torch.randint(0, 23, (1, 2))
        gen = m.generate(prompt, max_new_tokens=6, temperature=0)
        cur = prompt
        for t in range(6):
            with torch.no_grad():
                full = m(cur)
            assert int(full[0, -1].argmax()) == int(gen[0, 2 + t])
            cur = torch.cat([cur, gen[:, 2 + t: 3 + t]], dim=1)

    def test_batched_generation(self):
        torch.manual_seed(0)
        m = NCA2D_LM(vocab_size=13, d_model=8, hidden=8, grid_width=3,
                     n_steps=2)
        prompt = torch.randint(0, 13, (2, 4))
        gen = m.generate(prompt, max_new_tokens=3, temperature=0.9, top_k=5,
                         seed=1)
        assert gen.shape == (2, 7)