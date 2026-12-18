"""Mixture-of-experts routing: top-k gate, expert application, balance loss."""

import pytest
import torch

from nca_lm import core, moe


def router_logits(values):
    return torch.tensor([values], dtype=torch.float32)


class TestRoute:
    def test_top_k_indices_are_the_largest_probabilities(self):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(3, 8, generator=g)
        indices, weights = moe.route(logits, 3)
        order = logits.softmax(-1).argsort(-1, descending=True)
        assert torch.equal(indices, order[:, :3])
        # The gate is convex: a cell's mixed update stays in range.
        assert torch.allclose(weights.sum(-1), torch.ones(3))

    def test_k_1_weight_is_exactly_one(self):
        # A top-1 cell must get exactly its expert's output, so the routed
        # rule can reduce to the dense one bit for bit (the equivalence test).
        indices, weights = moe.route(torch.randn(5, 4), 1)
        assert torch.equal(weights, torch.ones(5, 1))

    def test_ties_break_toward_the_lower_index(self):
        # topk alone does not promise this; the stable sort does.
        indices, weights = moe.route(router_logits([0.0, 0.0, 0.0, 0.0]), 2)
        assert indices.tolist() == [[0, 1]]
        assert weights.tolist() == [[0.5, 0.5]]
        indices, _ = moe.route(router_logits([0.3, 0.1, 0.3, 0.2]), 3)
        assert indices.tolist() == [[0, 2, 3]]   # 0.3-tie breaks 0 before 2

    def test_k_out_of_range_raises(self):
        with pytest.raises(ValueError):
            moe.route(torch.randn(2, 3), 0)
        with pytest.raises(ValueError):
            moe.route(torch.randn(2, 3), 4)

    def test_gradients_flow_to_the_weights(self):
        # The renormalised weights sum to one, so their bare sum is constant
        # and carries no gradient; the top weight genuinely tracks the logits.
        logits = torch.randn(2, 5, requires_grad=True)
        weights = moe.route(logits, 2)[1]
        weights[..., 0].sum().backward()
        assert logits.grad is not None and logits.grad.abs().sum() > 0


class TestApplyExperts:
    @staticmethod
    def stacks(E=4, d_in=6, d_out=3, hidden=5, seed=0):
        g = torch.Generator().manual_seed(seed)
        return (torch.randn(E, hidden, d_in, generator=g),
                torch.randn(E, hidden, generator=g),
                torch.randn(E, d_out, hidden, generator=g),
                torch.randn(E, d_out, generator=g))

    def test_matches_core_mlp_per_cell(self):
        g = torch.Generator().manual_seed(1)
        percept = torch.randn(2, 7, 6, generator=g)
        w1, b1, w2, b2 = self.stacks()
        indices, weights = moe.route(torch.randn(2, 7, 4, generator=g), 2)
        out = moe.apply_experts(percept, w1, b1, w2, b2, indices, weights)
        # Reference: each cell assembles its chosen experts by hand.
        ref = torch.zeros_like(out)
        for slot in range(2):
            for b in range(2):
                for l in range(7):
                    e = int(indices[b, l, slot])
                    y = core.mlp(percept[b, l:l + 1], w1[e], b1[e], w2[e],
                                 b2[e])
                    ref[b, l] += weights[b, l, slot] * y[0]
        assert torch.allclose(out, ref, atol=1e-6)

    def test_a_one_hot_gate_picks_its_expert_exactly(self):
        percept = torch.randn(3, 4, 6)
        w1, b1, w2, b2 = self.stacks()
        indices = torch.zeros(3, 4, 2, dtype=torch.long)
        indices[..., 0] = 1                        # every cell: expert 1
        weights = torch.zeros(3, 4, 2)
        weights[..., 0] = 1.0
        out = moe.apply_experts(percept, w1, b1, w2, b2, indices, weights)
        assert torch.allclose(out, core.mlp(percept, w1[1], b1[1], w2[1], b2[1]))

    def test_gradient_reaches_exactly_the_chosen_experts(self):
        percept = torch.randn(2, 6, 6)
        w1, b1, w2, b2 = (torch.nn.Parameter(t) for t in self.stacks())
        indices = torch.zeros(2, 6, 1, dtype=torch.long)
        indices[0, :3] = 1                         # expert 1: a few cells
        indices[1, :] = 2                          # expert 2: the rest of batch
        weights = torch.ones(2, 6, 1)
        moe.apply_experts(percept, w1, b1, w2, b2, indices, weights).sum().backward()
        for stack in (w1, b1, w2, b2):
            assert stack.grad is not None
            assert stack.grad[0].abs().sum() > 0   # the untouched default
            assert stack.grad[1].abs().sum() > 0
            assert stack.grad[2].abs().sum() > 0
            assert stack.grad[3].abs().sum() == 0   # never chosen

    def test_dropout_sits_between_the_expert_layers(self):
        percept = torch.randn(2, 5, 6)
        w1, b1, w2, b2 = self.stacks()
        indices = torch.zeros(2, 5, 1, dtype=torch.long)
        weights = torch.ones(2, 5, 1)
        out = moe.apply_experts(percept, w1, b1, w2, b2, indices, weights,
                                dropout=torch.nn.Dropout(1.0))
        # With the hidden layer fully dropped each expert returns b2, and the
        # convex gate sums the biases back to b2.
        assert torch.allclose(out, b2[0].expand(2, 5, 3))


class TestLoadBalanceLoss:
    def test_uniform_routing_costs_one(self):
        # Equal logits give every expert a 1/E share of cells and probability.
        assert moe.load_balance_loss(torch.zeros(32, 4), 1) == pytest.approx(1.0)

    def test_collapsed_routing_costs_the_expert_count(self):
        logits = router_logits([100.0, -100.0, -100.0, -100.0])
        assert moe.load_balance_loss(logits, 1) == pytest.approx(4.0)

    def test_loss_is_lower_when_balanced_than_when_collapsed(self):
        g = torch.Generator().manual_seed(2)
        spread = moe.load_balance_loss(torch.randn(64, 4, generator=g), 1)
        collapsed = moe.load_balance_loss(router_logits([9.0, 0.0, 0.0, 0.0]), 1)
        assert spread < collapsed

    def test_stays_between_one_and_the_expert_count(self):
        g = torch.Generator().manual_seed(3)
        for k in (1, 2):
            loss = moe.load_balance_loss(torch.randn(32, 4, generator=g), k)
            assert 1.0 <= loss <= 4.0

    def test_gradient_pushes_the_winner_down_and_the_losers_up(self):
        # The winner's logit is pushed down hardest (f weights it alone);
        # the losers rise a little through the softmax coupling.
        logits = torch.tensor([[5.0, 0.0, 0.0, 0.0]], requires_grad=True)
        moe.load_balance_loss(logits, 1).backward()
        assert logits.grad[0, 0] > 0
        assert torch.all(logits.grad[0, 1:] < 0)
        assert logits.grad[0, 0] > logits.grad[0, 1:].abs().max()

    def test_top_k_counts_every_assignment(self):
        # With k = E every cell assigns to every expert: f is uniform and
        # only the probability skew can raise the loss above one.
        g = torch.Generator().manual_seed(4)
        logits = torch.randn(16, 3, generator=g)
        assert moe.load_balance_loss(logits, 3) == pytest.approx(1.0, abs=1e-5)
