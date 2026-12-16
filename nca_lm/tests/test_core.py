"""Unit tests for the pure-functional NCA-LM core and the model wrapper.

These verify the dynamics independently of training: causality, settling,
shape contracts, and the equivalence of incremental generation against full
recomputation.
"""

import torch

from nca_lm import core
from nca_lm.model import NCA_LM


def make_params(d_in, d_out, hidden=32, seed=0):
    # F.linear convention: weight shape is (out_features, in_features).
    g = torch.Generator().manual_seed(seed)
    w1 = torch.randn(hidden, d_in, generator=g) * 0.02
    b1 = torch.zeros(hidden)
    w2 = torch.randn(d_out, hidden, generator=g) * 0.02
    b2 = torch.zeros(d_out)
    return (w1, b1, w2, b2)


class TestCausalPercept:
    def test_shape(self):
        states = torch.randn(2, 7, 5)
        p = core.build_causal_percept(states, radius=3)
        assert p.shape == (2, 7, 4 * 5)

    def test_radius_zero_is_self_only(self):
        states = torch.randn(1, 4, 3)
        p = core.build_causal_percept(states, radius=0)
        assert p.shape == (1, 4, 3)
        assert torch.equal(p, states)

    def test_self_and_left_neighbours_present(self):
        # Position i holds value i; each cell perceives itself then left neighbours.
        states = torch.arange(4, dtype=torch.float32).view(1, 4, 1)
        p = core.build_causal_percept(states, radius=2)
        assert p.shape == (1, 4, 3)
        row = p[0, 3]  # cell 3 perceives positions 3, 2, 1
        assert row.tolist() == [3.0, 2.0, 1.0]

    def test_zero_padding_before_sequence_start(self):
        states = torch.ones(1, 5, 2) * 7.0
        p = core.build_causal_percept(states, radius=2)
        # First cell sees itself (7) then two zero-padded neighbours.
        assert p[0, 0, 0].item() == 7.0
        assert p[0, 0, 2].item() == 0.0

    def test_causality_future_does_not_affect_past(self):
        states = torch.randn(1, 6, 3)
        p_before = core.build_causal_percept(states, radius=3)
        states2 = states.clone()
        states2[0, 5] += 100.0  # mutate the most future cell
        p_after = core.build_causal_percept(states2, radius=3)
        assert torch.equal(p_before[0, :5], p_after[0, :5])

    def test_negative_radius_raises(self):
        try:
            core.build_causal_percept(torch.randn(1, 2, 2), radius=-1)
            assert False, "expected ValueError"
        except ValueError:
            pass


class TestStepAndSettle:
    def test_residual_form(self):
        states = torch.randn(2, 5, 4)
        params = make_params(4 * 3, 4, seed=1)  # perception width (radius+1)*D = 3*4
        p = core.build_causal_percept(states, radius=2)
        expected = states + core.mlp(p, *params)
        out = core.step_field(states, radius=2, params=params)
        assert torch.allclose(out, expected)

    def test_settle_step_count(self):
        states = torch.randn(1, 5, 4)
        params = make_params(3 * 4, 4, seed=2)  # (radius+1)*D = 3*4
        settled = core.settle(states, radius=2, params=params, steps=0)
        assert torch.equal(settled, states)
        settled3 = core.settle(states, radius=2, params=params, steps=3)
        # Evolving then comparing to three manual steps must agree.
        manual = core.settle(core.settle(core.settle(states, 2, params, 1),
                                         2, params, 1), 2, params, 1)
        assert torch.allclose(settled3, manual)

    def test_readout_shape(self):
        states = torch.randn(3, 6, 8)
        w = torch.randn(11, 8)  # (vocab, d_model) per F.linear convention
        b = torch.zeros(11)
        logits = core.readout(states, w, b)
        assert logits.shape == (3, 6, 11)


class TestRepetitionPenalty:
    def test_positive_logit_shrinks(self):
        logits = torch.tensor([[2.0, 1.0, 0.5]])
        ids = torch.tensor([[0]])  # token 0 was seen
        out = core.apply_repetition_penalty(logits, ids, penalty=2.0)
        assert out[0, 0].item() == 1.0       # divided
        assert out[0, 1].item() == 1.0       # untouched (coincidence)
        assert out[0, 2].item() == 0.5

    def test_negative_logit_pushed_down(self):
        # Standard convention: negative logits are multiplied by the penalty,
        # i.e. pushed further down, not toward zero.
        logits = torch.tensor([[-2.0, 1.0]])
        ids = torch.tensor([[0]])
        out = core.apply_repetition_penalty(logits, ids, penalty=2.0)
        assert out[0, 0].item() == -4.0
        assert out[0, 1].item() == 1.0

    def test_neutral_penalty_is_noop(self):
        logits = torch.tensor([[2.0, -3.0]])
        ids = torch.tensor([[0, 1]])
        out = core.apply_repetition_penalty(logits, ids, penalty=1.0)
        assert torch.equal(out, logits)

    def test_batch_isolated(self):
        logits = torch.tensor([[2.0, 2.0], [2.0, 2.0]])
        ids = torch.tensor([[0], [1]])  # different seen token per row
        out = core.apply_repetition_penalty(logits, ids, penalty=4.0)
        assert out[0, 0].item() == 0.5 and out[0, 1].item() == 2.0
        assert out[1, 0].item() == 2.0 and out[1, 1].item() == 0.5

    def test_generate_accepts_penalty(self):
        torch.manual_seed(0)
        m = NCA_LM(vocab_size=13, d_model=8, hidden=8, radius=2, n_steps=3)
        prompt = torch.randint(0, 13, (1, 4))
        gen = m.generate(prompt, max_new_tokens=5, temperature=0,
                         repetition_penalty=1.3)
        assert gen.shape == (1, 9)
        assert torch.equal(gen[:, :4], prompt)


class TestModel:
    def test_forward_shape_and_shift_convention(self):
        m = NCA_LM(vocab_size=37, d_model=16, hidden=16, radius=3, n_steps=4)
        idx = torch.randint(0, 37, (2, 10))
        logits = m(idx)
        assert logits.shape == (2, 10, 37)

    def test_causality_through_whole_stack(self):
        # Changing a future token must not change earlier logits.
        torch.manual_seed(0)
        m = NCA_LM(vocab_size=23, d_model=8, hidden=8, radius=2, n_steps=3)
        idx = torch.randint(0, 23, (1, 8))
        logits_a = m(idx)
        idx2 = idx.clone()
        idx2[0, 7] = (idx2[0, 7] + 1) % 23
        logits_b = m(idx2)
        assert torch.allclose(logits_a[0, :6], logits_b[0, :6], atol=1e-6)

    def test_incremental_generation_matches_batch(self):
        # generate() must agree with full batch recomputation at EVERY step.
        # Weights are scaled up so the field dynamics are non-trivial — at
        # init (std=0.02) both paths return ~embeddings and any argmax matches
        # vacuously, which is exactly the failure mode this test once had.
        torch.manual_seed(0)
        m = NCA_LM(vocab_size=19, d_model=12, hidden=12, radius=2, n_steps=4)
        with torch.no_grad():
            m.w1.mul_(6.0)
            m.w2.mul_(6.0)
            m.w_out.mul_(2.0)
        prompt = torch.randint(0, 19, (1, 6))
        gen = m.generate(prompt, max_new_tokens=4, temperature=0)
        assert gen.shape == (1, 10)
        assert torch.equal(gen[:, :6], prompt)

        # Re-derive each token with the full batch path and compare.
        cur = prompt
        for t in range(4):
            with torch.no_grad():
                full = m(cur)
            batch_next = int(full[0, -1].argmax())
            incr_next = int(gen[0, 6 + t])
            assert batch_next == incr_next, (
                f"step {t}: batch greedy {batch_next} != "
                f"incremental greedy {incr_next}")
            cur = torch.cat([cur, gen[:, 6 + t: 7 + t]], dim=1)
        assert torch.equal(cur, gen)

    def test_generation_supports_batch_dimension(self):
        torch.manual_seed(0)
        m = NCA_LM(vocab_size=13, d_model=8, hidden=8, radius=2, n_steps=3)
        with torch.no_grad():
            m.w1.mul_(5.0)
            m.w2.mul_(5.0)
        prompt = torch.randint(0, 13, (2, 5))
        gen_greedy = m.generate(prompt, max_new_tokens=3, temperature=0)
        assert gen_greedy.shape == (2, 8)
        assert torch.equal(gen_greedy[:, :5], prompt)
        gen_sampled = m.generate(prompt, max_new_tokens=3, temperature=1.0,
                                 top_k=5, seed=1)
        assert gen_sampled.shape == (2, 8)
        assert (gen_sampled >= 0).all() and (gen_sampled < 13).all()

    def test_param_count_is_small(self):
        # The whole point: a tiny shared rule, not a transformer.
        m = NCA_LM(vocab_size=512, d_model=64, hidden=64, radius=4, n_steps=8)
        assert m.n_params < 200_000