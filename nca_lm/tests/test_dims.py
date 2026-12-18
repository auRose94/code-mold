"""Tests for the attention-hop field and the 3D wrapped-grid field."""

import pytest
import torch

from nca_lm import core, core_attn, core_3d
from nca_lm.model_2d_attn import NCA2DAttn_LM
from nca_lm.model_3d import NCA3D_LM


class TestAttentionPool:
    def test_position_zero_attends_only_itself(self):
        states = torch.randn(1, 5, 4)
        g = torch.Generator().manual_seed(0)
        wq = torch.randn(4, 4, generator=g)
        wk = torch.randn(4, 4, generator=g)
        wv = torch.randn(4, 4, generator=g)
        pooled = core_attn.causal_attention_pool(states, wq, wk, wv)
        v0 = torch.nn.functional.linear(states[0, 0], wv)
        assert torch.allclose(pooled[0, 0], v0, atol=1e-6)

    def test_shape(self):
        states = torch.randn(2, 7, 6)
        pooled = core_attn.causal_attention_pool(
            states, torch.randn(6, 6), torch.randn(6, 6), torch.randn(6, 6))
        assert pooled.shape == (2, 7, 6)

    def test_causality(self):
        torch.manual_seed(0)
        states = torch.randn(1, 6, 4)
        wq, wk, wv = (torch.randn(4, 4) for _ in range(3))  # drawn once
        p_before = core_attn.causal_attention_pool(states, wq, wk, wv)
        states2 = states.clone()
        states2[0, 5] += 50.0
        p_after = core_attn.causal_attention_pool(states2, wq, wk, wv)
        assert torch.allclose(p_before[0, :5], p_after[0, :5], atol=1e-5)


class TestNCA2DAttnModel:
    def _scaled_model(self, vocab=19, d=12, hidden=16):
        torch.manual_seed(0)
        m = NCA2DAttn_LM(vocab_size=vocab, d_model=d, hidden=hidden,
                         grid_width=4, n_steps=4)
        with torch.no_grad():
            m.w1.mul_(6.0)
            m.w2.mul_(6.0)
            m.w_out.mul_(2.0)
        return m

    def test_forward_shape(self):
        m = NCA2DAttn_LM(vocab_size=37, d_model=16, hidden=16, grid_width=4,
                         n_steps=3)
        idx = torch.randint(0, 37, (2, 10))
        assert m(idx).shape == (2, 10, 37)

    def test_params_stay_small(self):
        m = NCA2DAttn_LM(vocab_size=8192, d_model=128, hidden=128, grid_width=64,
                         n_steps=16)
        assert m.n_params < 2_600_000  # rule + 3 attn matrices + emb/readout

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

    def test_batched_generation(self):
        torch.manual_seed(0)
        m = NCA2DAttn_LM(vocab_size=13, d_model=8, hidden=8, grid_width=3,
                         n_steps=2)
        prompt = torch.randint(0, 13, (2, 4))
        gen = m.generate(prompt, max_new_tokens=3, temperature=0.9, top_k=5,
                         seed=1)
        assert gen.shape == (2, 7)


class TestPercept3D:
    """Grid W=4, H=2 (plane=8): cell 9 = (x=1, y=0, z=1); cell 12 = (0,1,1)."""

    def slots(self, states, width, height, i):
        p = core_3d.build_causal_percept_3d(states, width, height)
        D = states.shape[-1]
        return p[0, i].view(14, D)[:, 0].tolist()

    def test_shape_and_slot_count(self):
        s = torch.randn(2, 16, 3)
        assert core_3d.build_causal_percept_3d(s, 4, 2).shape == (2, 16, 42)

    def test_invalid_dims_raise(self):
        try:
            core_3d.build_causal_percept_3d(torch.randn(1, 4, 2), 0, 2)
            assert False, "expected ValueError"
        except ValueError:
            pass

    def test_cell9_row_edge_and_plane(self):
        s = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
        # Cell 9 (x=1, y=0, z=1): left=8; up-* masked (y=0); plane slab rows
        # y-1 masked; y=0 row -> 0, 1, 2; y+1 row -> 4, 5, 6.
        assert self.slots(s, 4, 2, 9) == [9, 8, 0, 0, 0,
                                          0, 0, 0, 0, 1, 2, 4, 5, 6]

    def test_cell12_column_edge(self):
        s = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
        # Cell 12 (x=0, y=1, z=1): left masked (x=0); up=8; up-right=9;
        # plane: (dx=-1)*masked on x=0; (0,-1,-1)=0; (+1,-1,-1)=1; (0,0,-1)=4;
        # (+1,0,-1)=5; y+1 masked (y=1=H-1).
        assert self.slots(s, 4, 2, 12) == [12, 0, 0, 8, 9,
                                           0, 0, 1, 0, 4, 5, 0, 0, 0]

    def test_causality_last_cell_isolated(self):
        torch.manual_seed(0)
        s = torch.randn(1, 16, 3)
        p_before = core_3d.build_causal_percept_3d(s, 4, 2)
        s2 = s.clone()
        s2[0, 15] += 100.0
        p_after = core_3d.build_causal_percept_3d(s2, 4, 2)
        # No cell can have 15 as a neighbor: percepts unchanged elsewhere.
        assert torch.equal(p_before[0, :15], p_after[0, :15])
        assert not torch.equal(p_before[0, 15], p_after[0, 15])


class TestNCA3DModel:
    def _scaled_model(self, vocab=19, d=12, hidden=16):
        torch.manual_seed(0)
        m = NCA3D_LM(vocab_size=vocab, d_model=d, hidden=hidden,
                     grid_width=4, grid_height=2, n_steps=4)
        with torch.no_grad():
            m.w1.mul_(6.0)
            m.w2.mul_(6.0)
            m.w_out.mul_(2.0)
        return m

    def test_forward_shape(self):
        m = NCA3D_LM(vocab_size=37, d_model=16, hidden=16, grid_width=4,
                     grid_height=2, n_steps=3)
        idx = torch.randint(0, 37, (2, 10))
        assert m(idx).shape == (2, 10, 37)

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

    def test_generation_wraps_across_plane_boundary(self):
        # Prompt shorter than the plane (8) forces generated cells across
        # z=0 -> z=1, exercising plane-slab perception during generation.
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
        m = NCA3D_LM(vocab_size=13, d_model=8, hidden=8, grid_width=3,
                     grid_height=2, n_steps=2)
        prompt = torch.randint(0, 13, (2, 4))
        gen = m.generate(prompt, max_new_tokens=3, temperature=0.9, top_k=5,
                         seed=1)
        assert gen.shape == (2, 7)


class TestNCA3DAttnModel:
    """The Phase-6 flagship: 3D perception + attention hop combined."""

    def _scaled_model(self, vocab=19, d=12, hidden=16):
        from nca_lm.model_3d_attn import NCA3DAttn_LM
        torch.manual_seed(0)
        m = NCA3DAttn_LM(vocab_size=vocab, d_model=d, hidden=hidden,
                         grid_width=4, grid_height=2, n_steps=4)
        with torch.no_grad():
            m.w1.mul_(6.0)
            m.w2.mul_(6.0)
            m.w_out.mul_(2.0)
        return m

    def test_forward_shape(self):
        from nca_lm.model_3d_attn import NCA3DAttn_LM
        m = NCA3DAttn_LM(vocab_size=37, d_model=16, hidden=16, grid_width=4,
                         grid_height=2, n_steps=3)
        idx = torch.randint(0, 37, (2, 10))
        assert m(idx).shape == (2, 10, 37)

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

    def test_batched_generation(self):
        from nca_lm.model_3d_attn import NCA3DAttn_LM
        torch.manual_seed(0)
        m = NCA3DAttn_LM(vocab_size=13, d_model=8, hidden=8, grid_width=3,
                         grid_height=2, n_steps=2)
        prompt = torch.randint(0, 13, (2, 4))
        gen = m.generate(prompt, max_new_tokens=3, temperature=0.9, top_k=5,
                         seed=1)
        assert gen.shape == (2, 7)

class TestXavierInit:
    """Fixed std=0.02 ignores fan-in and explodes at D=5120 (the 8M->50M
    smoke finding): init must scale as 1/sqrt(fan_in)."""

    def test_rule_weights_scale_with_fan_in(self):
        from nca_lm.model_3d_attn import NCA3DAttn_LM
        torch.manual_seed(0)
        m = NCA3DAttn_LM(vocab_size=100, d_model=512, hidden=512,
                         grid_width=8, grid_height=4, n_steps=2)
        fan_in_w1, fan_out_w1 = 15 * 512, 512
        expected = (2.0 / (fan_in_w1 + fan_out_w1)) ** 0.5  # xavier normal std
        got = m.w1.std().item()
        assert abs(got - expected) / expected < 0.15, (got, expected)
        assert m.w2.std().item() > 0

    def test_fresh_model_loss_near_ln_vocab(self):
        # The actual failure mode: untrained logits in the tens of thousands.
        from nca_lm.model_3d_attn import NCA3DAttn_LM
        import math
        torch.manual_seed(0)
        m = NCA3DAttn_LM(vocab_size=8192, d_model=512, hidden=512,
                         grid_width=8, grid_height=4, n_steps=8)
        idx = torch.randint(0, 8192, (1, 64))
        loss = torch.nn.functional.cross_entropy(
            m(idx).reshape(-1, 8192), idx.reshape(-1))
        assert loss.item() < 2.5 * math.log(8192), loss.item()

    @pytest.mark.parametrize("arch", ["field2d-attn", "field3d-attn", "field4d-attn"])
    def test_every_hop_field_starts_at_the_same_scale(self, arch):
        """A matched comparison needs one init: Xavier for rule and readout."""
        import math
        import tsweep
        cfg = {"vocab": 256, "d_model": 32, "hidden": 64, "grid_width": 4,
               "grid_height": 4, "grid_depth": 2, "grid_layers": 2}
        m = tsweep.build_model(arch, cfg, 8)
        for w in (m.w1, m.w2, m.w_out):
            fan_in, fan_out = w.shape[1], w.shape[0]
            assert w.std().item() == pytest.approx(
                (2.0 / (fan_in + fan_out)) ** 0.5, rel=0.2)
        x = torch.arange(64)[None, :] % 256
        with torch.no_grad():
            logits = m(x)
        # Eight steps at a sane scale do not blow the loss away from ln(V).
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 256), x.reshape(-1))
        assert loss.item() < 2.5 * math.log(256), loss.item()


class TestZeroInitRule:
    """core.zero_init_rule: the untrained rule is the identity map."""

    @pytest.mark.parametrize("arch", ["field2d", "field2d-attn", "field3d-attn",
                                      "field4d-attn"])
    def test_every_depth_gives_the_embedding_readout(self, arch):
        import tsweep
        torch.manual_seed(0)
        cfg = {"vocab": 32, "d_model": 8, "hidden": 16, "grid_width": 4,
               "grid_height": 4, "grid_depth": 2, "grid_layers": 2}
        m = tsweep.build_model(arch, cfg, 8)
        core.zero_init_rule(m)
        x = torch.randint(0, 32, (2, 16))
        with torch.no_grad():
            deep = m(x, steps=128)
        for steps in (1, 8, 32):
            assert torch.equal(m(x, steps=steps), deep)

    def test_the_rule_can_leave_the_fixed_point(self):
        # With w2 at zero only w2 has a gradient; one step breaks the symmetry.
        from nca_lm.model_2d_attn import NCA2DAttn_LM
        torch.manual_seed(0)
        m = NCA2DAttn_LM(vocab_size=32, d_model=8, hidden=16, grid_width=4,
                         n_steps=8)
        core.zero_init_rule(m)
        m(torch.randint(0, 32, (2, 16))).square().mean().backward()
        assert m.w2.grad.abs().sum() > 0 and m.w1.grad.abs().sum() == 0


class TestSettleCheckpointed:
    """core.settle_checkpointed: segments trade kept states for recomputation."""

    @pytest.mark.parametrize("segment", [1, 2, 3, 7, 20])
    def test_segments_do_not_change_the_maths(self, segment):
        x = torch.randn(2, 3, requires_grad=True)
        step = lambda s, dropout: s * 0.9 + 1.0
        plain = core.settle_checkpointed(step, x, 7, None, 0)
        got = core.settle_checkpointed(step, x, 7, None, segment)
        assert torch.allclose(got, plain)
        expected = torch.autograd.grad(plain.sum(), x, retain_graph=True)[0]
        assert torch.allclose(torch.autograd.grad(got.sum(), x)[0], expected)


class TestGradCheckpoint:
    """Checkpointing trades compute for memory; it must not change the maths."""

    @pytest.mark.parametrize("arch", ["field2d-attn", "field3d-attn", "field4d-attn"])
    @pytest.mark.parametrize("segment", [1, 3])
    def test_same_logits_and_gradients_as_the_plain_forward(self, arch, segment):
        import tsweep
        torch.manual_seed(0)
        cfg = {"vocab": 32, "d_model": 8, "hidden": 16, "grid_width": 4,
               "grid_height": 4, "grid_depth": 2, "grid_layers": 2}
        x = torch.randint(0, 32, (2, 16))
        model = tsweep.build_model(arch, cfg, 3)
        model.train()

        model.grad_checkpoint = False
        plain = model(x)
        plain.square().sum().backward()
        expected = {n: (None if p.grad is None else p.grad.clone())
                    for n, p in model.named_parameters()}

        model.zero_grad()
        model.grad_checkpoint = True
        model.ckpt_segment = segment
        recompute = model(x)
        recompute.square().sum().backward()
        assert torch.allclose(plain, recompute, atol=1e-5)
        for n, p in model.named_parameters():
            # err_vec only enters through the error signal: ungraded either way.
            if expected[n] is None:
                assert p.grad is None, n
            else:
                assert torch.allclose(expected[n], p.grad, atol=1e-5), n

    def _counting_model(self, n_steps=8):
        from nca_lm.model_2d_attn import NCA2DAttn_LM
        torch.manual_seed(0)
        m = NCA2DAttn_LM(vocab_size=32, d_model=8, hidden=16, grid_width=4,
                         n_steps=n_steps, grad_checkpoint=True)
        calls = []
        step = m._step
        # Records the index each call is given, so a test can check that the
        # settling loop tells a step where it is.
        m._step = lambda states, dropout, t=0: (calls.append(t), step(states, dropout, t))[1]
        return m, calls

    def test_ignored_outside_training(self):
        """Evaluation and generation must not pay for recomputation."""
        m, calls = self._counting_model()
        m.eval()
        with torch.no_grad():
            m(torch.randint(0, 32, (1, 16)))
        # Each step ran exactly once, in order: nothing is recomputed at
        # evaluation.
        assert calls == list(range(m.n_steps))

        calls.clear()
        m.train()
        m(torch.randint(0, 32, (1, 16))).square().sum().backward()
        # In training every step runs once more, for its backward pass.
        assert sorted(calls) == sorted(2 * list(range(m.n_steps)))

    def test_segments_cover_every_step_once(self, monkeypatch):
        """Eight steps in segments of 3: three segments (3, 3, 2), each run
        once forward and once again in backward."""
        import torch.utils.checkpoint
        segments = []
        real = torch.utils.checkpoint.checkpoint

        def spy(function, step, states, n, start, dropout, use_reentrant):
            segments.append((start, n))
            return real(function, step, states, n, start, dropout,
                        use_reentrant=use_reentrant)

        monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", spy)
        m, calls = self._counting_model(n_steps=8)
        m.ckpt_segment = 3
        m.train()
        m(torch.randint(0, 32, (1, 16))).square().sum().backward()
        # Each segment starts where the last one stopped: a recomputed step
        # is told the index it had in forward.
        assert segments == [(0, 3), (3, 3), (6, 2)]
        assert sorted(calls) == sorted(2 * list(range(8)))
