import math
import os
import random

import pytest
import torch
import torch.nn.functional as F

from nca_lm.data import DATA_DIR
from nca_lm.model_2d import NCA2D_LM
from nca_lm.model_4d_attn import NCA4DAttn_LM
from train import (DEPTH_CAPABLE, RUNAWAY_NATS, band_ppl_str, band_step,
                   band_weights, checkpoint_path_for, clip_grad_norm_safe,
                   get_device, marker_path_for, model_score, parse_depths, token_loss)


def small4d(**kw):
    m = NCA4DAttn_LM(vocab_size=48, d_model=8, hidden=12, grid_width=4,
                     grid_height=2, grid_depth=2, grid_layers=2, n_steps=3, **kw)
    # Scale the rule so trajectories differ per step: std=0.02 weights make
    # every depth look alike and the checks vacuous.
    with torch.no_grad():
        m.w1.mul_(4.0)
        m.w2.mul_(2.0)
        for w in (m.wq, m.wk, m.wv):
            w.mul_(3.0)
    return m.eval()


class TestNCA4DAttn:
    def test_rule_sees_42_cells_and_counts_params(self):
        m = small4d()
        V, D, H = 48, 8, 12
        assert m.w1.shape == (H, 42 * D)
        expected = (V * D + D + H * 42 * D + H + D * H + D + 3 * D * D
                    + V * D + V)
        assert m.n_params == expected
        assert m.arch == "field4d-attn"

    def test_forward_shape_and_steps_override(self):
        m = small4d()
        x = torch.randint(0, 48, (2, 16))
        assert m(x).shape == (2, 16, 48)
        assert torch.equal(m(x), m(x, steps=3))
        assert not torch.allclose(m(x, steps=3), m(x, steps=1))

    def test_generation_is_exact_incremental(self):
        m = small4d()
        torch.manual_seed(0)
        prompt = torch.randint(0, 48, (1, 16))
        out = m.generate(prompt, max_new_tokens=6, temperature=0.0)
        # Greedy generation must equal recomputing the whole sequence.
        full = m(out[:, :-1]).argmax(dim=-1)
        assert torch.equal(out[0, 16:], full[0, 15:])

    def test_zero_signal_leaves_the_model_unchanged(self):
        m = small4d()
        x = torch.randint(0, 48, (2, 16))
        with torch.no_grad():
            m.err_vec.normal_()
        assert torch.allclose(m(x), m(x, signal=torch.zeros(2, 16, 1)))


class TestParseDepthsAndWeights:
    def test_parse(self):
        assert parse_depths("8,16,32") == [8, 16, 32]
        assert parse_depths(None) == [None]

    def test_inv_depth_sampling_equalises_cost_per_band(self):
        depths = [8, 16, 32, 64, 128]
        p = band_weights(depths, "inv")
        assert sum(p) == pytest.approx(1.0)
        # Each band's expected loop-steps p_i * T_i is identical...
        assert len({round(pi * d, 9) for pi, d in zip(p, depths)}) == 1
        # ...so total expected depth grows with the band count, not the max.
        expected = sum(pi * d for pi, d in zip(p, depths))
        assert expected / 8 == pytest.approx(2.58, abs=0.01)   # not 31x
        assert sum(depths) / 8 == pytest.approx(31.0)

    def test_uniform_and_unknown_mode(self):
        assert band_weights([8, 16], "uniform") == [0.5, 0.5]
        with pytest.raises(ValueError):
            band_weights([8, 16], "nope")

    def test_every_depth_capable_arch_builds(self):
        import tsweep
        cfg = {"vocab": 32, "d_model": 8, "hidden": 8, "grid_width": 4,
               "grid_height": 4, "grid_depth": 2, "grid_layers": 2}
        for arch in DEPTH_CAPABLE:
            assert tsweep.build_model(arch, cfg, 2) is not None

    def test_every_depth_capable_arch_takes_a_depth_override(self):
        import torch
        import tsweep
        cfg = {"vocab": 32, "d_model": 8, "hidden": 8, "grid_width": 4,
               "grid_height": 4, "grid_depth": 2, "grid_layers": 2}
        x = torch.randint(0, 32, (2, 16))
        for arch in DEPTH_CAPABLE:
            model = tsweep.build_model(arch, cfg, 3).eval()
            with torch.no_grad():
                trained_depth = model(x)
                assert model(x, steps=3).equal(trained_depth)
                assert not model(x, steps=1).equal(trained_depth)

    def test_band_ppl_str(self):
        assert band_ppl_str([8, 16], [math.log(50.0), math.log(49.5)]) == "T8:50.0  T16:49.5"
        assert band_ppl_str([None], [math.log(40.0)]) == "T*:40.0"
        assert band_ppl_str([8], [100.0]) == f"T8:{math.exp(20):.1f}"  # capped, no overflow

    def test_checkpoint_and_marker_follow_the_base(self, tmp_path):
        base = str(tmp_path / "run")
        assert checkpoint_path_for("field2d", base) == os.path.join(base, "checkpoint-field2d.pt")
        assert marker_path_for("field2d", base) == os.path.join(base, "TRAINING_COMPLETE-field2d")
        assert checkpoint_path_for("field2d").startswith(DATA_DIR)

    def test_device(self):
        # Asking for the CPU is honoured; auto takes CUDA where there is one;
        # and where there is none, asking for CUDA by name is an error rather
        # than a silent fallback to the CPU.
        has_gpu = torch.cuda.is_available()
        assert get_device("cpu").type == "cpu"
        assert get_device("auto").type == ("cuda" if has_gpu else "cpu")
        if has_gpu:
            assert get_device("cuda").type == "cuda"
        else:
            with pytest.raises(SystemExit):
                get_device("cuda")

    def test_model_score_is_not_moved_by_runaway_positions(self):
        # A deep band's raw mean is its tail; selection must see the rest.
        quiet = {"loss": math.log(40.0), "capped": math.log(40.0), "runaway": 0.0}
        deep = {"loss": 1e6, "capped": math.log(50.0), "runaway": 0.001}
        assert model_score([quiet]) == pytest.approx(math.log(40.0))
        assert model_score([quiet, deep]) == pytest.approx(
            (math.log(40.0) + math.log(50.0)) / 2)

    def test_token_loss_matches_cross_entropy_without_a_clamp(self):
        logits, y = torch.randn(2, 6, 5), torch.randint(0, 5, (2, 6))
        assert torch.allclose(token_loss(logits, y),
                              F.cross_entropy(logits.reshape(-1, 5), y.reshape(-1)))

    def test_clamp_turns_a_runaway_position_into_no_gradient(self):
        # One runaway position among a hundred: unclamped it is the loss.
        logits = torch.zeros(1, 100, 4)
        y = torch.zeros(1, 100, dtype=torch.long)
        logits[0, 7, 0] = -1000.0
        # Position 7: 1000 + ln(3) nats; the other 99: ln(4) each.
        runaway = 1000.0 + math.log(3.0)
        assert token_loss(logits, y).item() == pytest.approx((99 * math.log(4) + runaway) / 100)
        expected = (99 * math.log(4) + 20.0) / 100
        assert token_loss(logits, y, 20.0).item() == pytest.approx(expected)

        logits.requires_grad_(True)
        token_loss(logits, y, 20.0).backward()
        assert logits.grad[0, 7].abs().sum() == 0          # the runaway: silent
        assert logits.grad[0, :7].abs().sum() > 0          # the rest: as before

    def test_tail_keeps_a_shrunk_gradient_on_runaway_positions(self):
        def grads(clamp, tail):
            logits = torch.zeros(1, 100, 4)
            logits[0, 7, 0] = -1000.0
            logits.requires_grad_(True)
            y = torch.zeros(1, 100, dtype=torch.long)
            loss = token_loss(logits, y, clamp, tail)
            loss.backward()
            return loss.item(), logits.grad

        full, g_full = grads(0.0, 0.0)
        runaway = 1000.0 + math.log(3.0)
        loss, g = grads(20.0, 0.05)
        assert loss == pytest.approx((99 * math.log(4) + 20 + 0.05 * (runaway - 20)) / 100)
        # The runaway keeps 5% of the gradient it would have had unclamped...
        assert torch.allclose(g[0, 7], 0.05 * g_full[0, 7])
        # ...and every other position is exactly as it was.
        assert torch.allclose(g[0, :7], g_full[0, :7]) and torch.allclose(g[0, 8:], g_full[0, 8:])


class TestClipGradNormSafe:
    def params(self, *values):
        p = torch.nn.Parameter(torch.zeros(len(values)))
        p.grad = torch.tensor(values)
        return [p]

    def test_matches_torch_for_ordinary_gradients(self):
        g = torch.Generator().manual_seed(0)
        a, b = torch.nn.Parameter(torch.randn(6, generator=g)), torch.nn.Parameter(torch.randn(6, generator=g))
        a.grad, b.grad = torch.randn(6, generator=g), torch.randn(6, generator=g)
        theirs = [torch.nn.Parameter(a.detach().clone()), torch.nn.Parameter(b.detach().clone())]
        theirs[0].grad, theirs[1].grad = a.grad.clone(), b.grad.clone()
        norm, finite = clip_grad_norm_safe([a, b], 0.5)
        torch_norm = torch.nn.utils.clip_grad_norm_(theirs, 0.5).item()
        assert finite and norm == pytest.approx(torch_norm, rel=1e-5)
        assert torch.allclose(a.grad, theirs[0].grad) and torch.allclose(b.grad, theirs[1].grad)

    def test_below_the_norm_nothing_is_touched(self):
        params = self.params(0.3, -0.4)
        norm, finite = clip_grad_norm_safe(params, 1.0)
        assert finite and norm == pytest.approx(0.5)
        assert params[0].grad.tolist() == pytest.approx([0.3, -0.4])

    def test_huge_finite_gradients_keep_their_direction(self):
        # torch.nn.utils.clip_grad_norm_ zeroes these: the squared norm is
        # inf in fp32, the coefficient 0, the step silently lost.
        params = self.params(1e30, -1e30, 5e29)
        norm, finite = clip_grad_norm_safe(params, 1.0)
        assert finite and norm > 1e30
        assert params[0].grad.norm().item() == pytest.approx(1.0, rel=1e-5)
        assert params[0].grad[0] > 0 > params[0].grad[1]

    def test_non_finite_gradient_is_reported_not_clipped(self):
        params = self.params(1.0, float("nan"))
        norm, finite = clip_grad_norm_safe(params, 1.0)
        assert not finite and math.isinf(norm)
        assert params[0].grad[0].item() == 1.0 and math.isnan(params[0].grad[1].item())


def grads_of(model, x, y, steps):
    """Gradients of one band's full loss. Overwrites .grad as a side effect."""
    model.zero_grad()
    F.cross_entropy(model(x, steps=steps).reshape(-1, 48), y.reshape(-1)).backward()
    return {n: p.grad.clone() for n, p in model.named_parameters()}


def snap(model):
    return {n: p.grad.clone() for n, p in model.named_parameters()}


class TestBandStep:
    def _setup(self):
        torch.manual_seed(1)
        m = NCA2D_LM(vocab_size=48, d_model=8, hidden=12, grid_width=4, n_steps=3)
        with torch.no_grad():
            m.w1.mul_(4.0)
            m.w2.mul_(2.0)
        m.eval()
        return m, torch.randint(0, 48, (2, 16)), torch.randint(0, 48, (2, 16))

    @staticmethod
    def ce(m, x, y, steps):
        return F.cross_entropy(m(x, steps=steps).reshape(-1, 48), y.reshape(-1)).item()

    def test_single_depth_matches_plain_cross_entropy(self):
        m, x, y = self._setup()
        loss = band_step(m, x, y, [None], None, random.Random(0))
        assert loss == pytest.approx(self.ce(m, x, y, None), rel=1e-5)

    def test_every_band_equals_the_mean_of_separate_backward_passes(self):
        m, x, y = self._setup()
        m.zero_grad()
        loss = band_step(m, x, y, [1, 3], None, random.Random(0))
        got = snap(m)                      # capture before the reference pass
        g1, g3 = grads_of(m, x, y, 1), grads_of(m, x, y, 3)
        assert got["w1"].abs().sum() > 0   # non-vacuous: gradients flowed
        for n, grad in got.items():
            assert torch.allclose(grad, (g1[n] + g3[n]) / 2, atol=1e-7), n
        assert loss == pytest.approx((self.ce(m, x, y, 1) + self.ce(m, x, y, 3)) / 2,
                                     rel=1e-4)

    def test_sampled_band_uses_the_drawn_depth_only(self):
        m, x, y = self._setup()
        m.zero_grad()
        loss = band_step(m, x, y, [1, 3], [1.0, 0.0], random.Random(0))
        got = snap(m)
        ref = grads_of(m, x, y, 1)
        for n, grad in got.items():
            assert torch.allclose(grad, ref[n], atol=1e-7), n
        assert loss == pytest.approx(self.ce(m, x, y, 1), rel=1e-4)
