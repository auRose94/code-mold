"""The routed hop-field model: dense equivalence, routing, aux loss, loading."""

import pytest
import torch
import torch.nn.functional as F

import depth_analysis as da
import tsweep
from nca_lm import core_attn, core_2d, moe, shapes
from nca_lm.model_2d_attn import NCA2DAttn_LM
from nca_lm.model_2d_attn_moe import NCA2DAttnMoE_LM

CFG = dict(vocab_size=48, d_model=8, hidden=12, grid_width=4, n_steps=3)


def small_moe(experts=4, top_k=1, **kw):
    m = NCA2DAttnMoE_LM(vocab_size=CFG["vocab_size"], d_model=CFG["d_model"],
                        hidden=CFG["hidden"], grid_width=CFG["grid_width"],
                        n_steps=CFG["n_steps"], experts=experts, top_k=top_k,
                        **kw)
    # Scale the rule so trajectories differ per step, as in the dense tests.
    with torch.no_grad():
        m.w1.mul_(4.0)
        m.w2.mul_(2.0)
        for w in (m.wq, m.wk, m.wv):
            w.mul_(3.0)
    return m.eval()


def dense_twin():
    return NCA2DAttn_LM(seed=0, **CFG)


def load_dense_into(model, dense):
    """The dense rule becomes expert 0; everything else is shared verbatim."""
    sd, target = dense.state_dict(), model.state_dict()
    for k in ("emb.weight", "wq", "wk", "wv", "w_out", "b_out"):
        target[k] = sd[k]
    for k in ("w1", "b1", "w2", "b2"):
        target[k] = sd[k].unsqueeze(0)
    model.load_state_dict(target)


class TestDenseEquivalence:
    def test_one_expert_is_the_dense_model_bit_for_bit(self):
        dense = dense_twin()
        moe1 = NCA2DAttnMoE_LM(experts=1, top_k=1, seed=0, **CFG)
        load_dense_into(moe1, dense)
        x = torch.randint(0, 48, (2, 16))
        with torch.no_grad():
            for steps in (None, 1, 2):
                want = dense(x) if steps is None else dense(x, steps=steps)
                got = moe1(x) if steps is None else moe1(x, steps=steps)
                assert torch.equal(got, want)

    def test_one_expert_generates_like_the_dense_model(self):
        dense = dense_twin()
        moe1 = NCA2DAttnMoE_LM(experts=1, top_k=1, seed=0, **CFG)
        load_dense_into(moe1, dense)
        torch.manual_seed(0)
        prompt = torch.randint(0, 48, (1, 16))
        a = dense.generate(prompt, max_new_tokens=6, temperature=0.0)
        b = moe1.generate(prompt, max_new_tokens=6, temperature=0.0)
        assert torch.equal(a, b)

    def test_expert_and_router_params_match_the_shapes_budget(self):
        m = small_moe(experts=4)
        rule = sum(p.numel() for p in m.rule_params())
        router = m.w_router.numel() + m.b_router.numel()
        assert rule + router == shapes.rule_params("field2d-attn-moe", 8, 12,
                                                   experts=4)

    def test_param_count(self):
        V, D, H, E = 48, 8, 12, 4
        m = small_moe(experts=E)
        expected = (V * D + E * (H * 6 * D + H + D * H + D) + E * 6 * D + E
                    + 3 * D * D + V * D + V)
        assert m.n_params == expected
        assert m.arch == "field2d-attn-moe"


class TestRoutingAndAux:
    def test_gradients_reach_every_expert_with_a_dense_gate(self):
        # top_k = experts routes every cell through every expert: a convex
        # mix, so all four experts sit in the graph no matter the input.
        m = small_moe(experts=4, top_k=4)
        with torch.no_grad():
            m.w_router.zero_()
            m.b_router.zero_()
        m.train()
        x = torch.randint(0, 48, (2, 16))
        y = torch.randint(0, 48, (2, 16))
        (F.cross_entropy(m(x).reshape(-1, 48), y.reshape(-1))
         + m.last_aux_loss).backward()
        for stack in m.rule_params():
            assert stack.grad is not None
            assert all(g > 0 for g in stack.grad.abs().sum(
                dim=tuple(range(1, stack.grad.dim()))))

    def test_gradients_reach_every_expert_with_top_1(self):
        m = small_moe(experts=4, top_k=1)
        x = torch.randint(0, 48, (2, 16))
        # The same pure functions the rule uses, so the coverage claim is
        # about this exact batch rather than luck.
        states = m.emb(x)
        percept2d = core_2d.build_causal_percept_2d(states, m.grid_width)
        pooled = core_attn.causal_attention_pool(states, *m.attn_params())
        logits = F.linear(torch.cat([percept2d, pooled], dim=-1),
                          m.w_router, m.b_router)
        indices, _ = moe.route(logits, m.top_k)
        assert set(indices.flatten().tolist()) == {0, 1, 2, 3}
        m.train()
        y = torch.randint(0, 48, (2, 16))
        F.cross_entropy(m(x).reshape(-1, 48), y.reshape(-1)).backward()
        for stack in m.rule_params():
            assert stack.grad is not None
            assert all(g > 0 for g in stack.grad.abs().sum(
                dim=tuple(range(1, stack.grad.dim()))))

    def test_aux_loss_is_none_in_eval_and_under_no_grad(self):
        m = small_moe()
        x = torch.randint(0, 48, (1, 8))
        with torch.no_grad():
            m.eval()(x)
            assert m.last_aux_loss is None
            m.train()
            m(x)
            assert m.last_aux_loss is None

    def test_aux_loss_is_the_first_step_balance_loss_with_a_depth_of_one(self):
        m = small_moe(experts=4, top_k=1).train()
        x = torch.randint(0, 48, (2, 12))
        states = m.emb(x)
        percept2d = core_2d.build_causal_percept_2d(states, m.grid_width)
        pooled = core_attn.causal_attention_pool(states, *m.attn_params())
        logits = F.linear(torch.cat([percept2d, pooled], dim=-1),
                          m.w_router, m.b_router)
        m(x, steps=1)
        assert torch.allclose(m.last_aux_loss.detach(),
                              moe.load_balance_loss(logits, m.top_k).detach())

    def test_aux_loss_accumulates_over_the_settling_steps(self):
        m = small_moe(experts=4, top_k=1).train()
        x = torch.randint(0, 48, (2, 12))
        m(x, steps=1)
        one = m.last_aux_loss.detach().clone()
        m(x, steps=3)
        assert m.last_aux_loss.requires_grad
        assert not torch.allclose(one, m.last_aux_loss.detach())

    def test_aux_loss_is_lower_for_balanced_than_for_collapsed_routing(self):
        balanced = small_moe(experts=4, top_k=1).train()
        with torch.no_grad():
            balanced.w_router.zero_()
            balanced.b_router.zero_()
        collapsed = small_moe(experts=4, top_k=1).train()
        with torch.no_grad():
            collapsed.b_router[0] = 100.0
        x = torch.randint(0, 48, (2, 12))
        balanced(x)
        collapsed(x)
        # Ties break to the lower index, so the zero router sends every cell
        # to expert 0 while its probabilities stay uniform — the Switch loss
        # reads the probabilities, and reads balance. The stored loss is the
        # sum over the settling steps: three steps, 1.0 each when balanced.
        assert balanced.last_aux_loss.detach() == pytest.approx(3.0)
        assert collapsed.last_aux_loss.detach() == pytest.approx(12.0)

    def test_aux_loss_carries_gradient_into_the_router(self):
        m = small_moe(experts=4, top_k=1).train()
        x = torch.randint(0, 48, (2, 12))
        y = torch.randint(0, 48, (2, 12))
        (F.cross_entropy(m(x).reshape(-1, 48), y.reshape(-1))
         + m.last_aux_loss).backward()
        assert m.w_router.grad is not None
        assert m.w_router.grad.abs().sum() > 0


class TestGeneration:
    @pytest.mark.parametrize("experts,top_k", [(3, 2), (4, 1)])
    def test_generation_is_exact_incremental(self, experts, top_k):
        m = small_moe(experts=experts, top_k=top_k)
        torch.manual_seed(0)
        prompt = torch.randint(0, 48, (1, 16))
        out = m.generate(prompt, max_new_tokens=6, temperature=0.0)
        # Greedy generation must equal recomputing the whole sequence.
        full = m(out[:, :-1]).argmax(dim=-1)
        assert torch.equal(out[0, 16:], full[0, 15:])


class TestLoading:
    @staticmethod
    def _tokenizer(tmp_path):
        # A tokenizer the way train.py leaves one, small enough to train fast.
        from nca_lm.data import train_tokenizer
        path = str(tmp_path / "tok.json")
        return train_tokenizer("def add(a, b):\n    return a + b\n" * 20,
                               vocab_size=300, path=path)

    def _save(self, path, model, config):
        torch.save({"state_dict": model.state_dict(), "config": config,
                    "vocab_size": CFG["vocab_size"], "best_val": 2.5}, path)

    def test_train_format_checkpoint_round_trips(self, tmp_path):
        m = small_moe(experts=4, top_k=2)
        config = {"arch": "field2d-attn-moe", "vocab": 48, "d_model": 8,
                  "hidden": 12, "grid_width": 4, "steps": 3, "dropout": 0.0,
                  "seed": 0, "experts": 4, "top_k": 2}
        path = str(tmp_path / "model-moe.pt")
        self._save(path, m, config)
        tok = self._tokenizer(tmp_path)
        from generate import load_model
        loaded, _ = load_model(path, device="cpu",
                               tokenizer_path=str(tmp_path / "tok.json"))
        assert type(loaded) is NCA2DAttnMoE_LM
        assert (loaded.experts, loaded.top_k) == (4, 2)
        for k, v in m.state_dict().items():
            assert torch.equal(loaded.state_dict()[k], v), k
        x = torch.randint(0, 48, (1, 8))
        assert torch.equal(loaded(x), m(x))

    def test_config_without_expert_keys_takes_the_defaults(self, tmp_path):
        m = small_moe(experts=8, top_k=1)
        config = {"arch": "field2d-attn-moe", "vocab": 48, "d_model": 8,
                  "hidden": 12, "grid_width": 4, "steps": 3, "dropout": 0.0,
                  "seed": 0}
        path = str(tmp_path / "model-moe.pt")
        self._save(path, m, config)
        self._tokenizer(tmp_path)
        from generate import load_model
        loaded, _ = load_model(path, device="cpu",
                               tokenizer_path=str(tmp_path / "tok.json"))
        assert type(loaded) is NCA2DAttnMoE_LM
        assert (loaded.experts, loaded.top_k) == (8, 1)
        x = torch.randint(0, 48, (1, 8))
        assert torch.equal(loaded(x), m(x))

    def test_tsweep_builds_the_arch_and_takes_a_depth_override(self):
        cfg = {"vocab": 48, "d_model": 8, "hidden": 12, "grid_width": 4,
               "experts": 3, "top_k": 2}
        m = tsweep.build_model("field2d-attn-moe", cfg, 3).eval()
        assert m.arch == "field2d-attn-moe"
        assert (m.experts, m.top_k) == (3, 2)
        x = torch.randint(0, 48, (2, 16))
        assert torch.equal(m(x), m(x, steps=3))
        assert not torch.allclose(m(x, steps=1), m(x))


class TestDepthTools:
    def test_state_norms_runs_on_the_moe_model(self):
        m = small_moe(experts=3, top_k=2)
        x = torch.randint(0, 48, (2, 16))
        norms = da.state_norms(m, x, steps=2)
        assert norms.shape == (3, 2, 16)
        assert torch.isfinite(norms).all()
