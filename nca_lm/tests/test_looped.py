"""Tests for LoopedLM: shapes, causality, and exact incremental generation."""

import torch

from nca_lm import core
from nca_lm.looped_model import LoopedLM


def scaled_model(vocab=19, d=12, hidden=16, heads=2, loops=3, scale=5.0):
    torch.manual_seed(0)
    m = LoopedLM(vocab_size=vocab, d_model=d, hidden=hidden, n_heads=heads,
                 n_loops=loops)
    with torch.no_grad():
        for p in (m.wq, m.wk, m.wv, m.wo, m.fc1.weight, m.fc2.weight):
            p.mul_(scale)
        m.w_out.mul_(2.0)
    return m


class TestForward:
    def test_shape(self):
        m = LoopedLM(vocab_size=37, d_model=16, hidden=16, n_heads=4, n_loops=3)
        idx = torch.randint(0, 37, (2, 10))
        assert m(idx).shape == (2, 10, 37)

    def test_param_count_is_small(self):
        # Shared block: ~2.2M params at vocab 8192, comparable to NCA coder.
        m = LoopedLM(vocab_size=8192, d_model=128, hidden=128, n_heads=4,
                     n_loops=12)
        assert m.n_params < 3_000_000
        block_params = (m.n_params - 2 * 8192 * 128)  # emb + readout
        assert block_params < 200_000, "block must stay tiny; it is shared"

    def test_heads_must_divide_width(self):
        try:
            LoopedLM(vocab_size=10, d_model=10, n_heads=3, n_loops=1)
            assert False, "expected ValueError"
        except ValueError:
            pass


class TestCausality:
    def test_future_token_does_not_affect_past_logits(self):
        m = scaled_model(loops=4)
        idx = torch.randint(0, 19, (1, 8))
        a = m(idx)
        idx2 = idx.clone()
        idx2[0, 7] = (idx2[0, 7] + 1) % 19
        b = m(idx2)
        assert torch.allclose(a[0, :7], b[0, :7], atol=1e-5)


class TestExactIncrementalGeneration:
    def test_per_step_matches_batch(self):
        # The critical test: KV-cached incremental generation must be
        # equivalent to full batch recomputation at every step, with
        # non-trivial (scaled) weights so the check is not vacuous.
        m = scaled_model(loops=3, scale=4.0)
        prompt = torch.randint(0, 19, (1, 6))
        gen = m.generate(prompt, max_new_tokens=4, temperature=0)
        assert gen.shape == (1, 10)
        assert torch.equal(gen[:, :6], prompt)

        cur = prompt
        for t in range(4):
            full = m(cur)
            batch_next = int(full[0, -1].argmax())
            incr_next = int(gen[0, 6 + t])
            assert batch_next == incr_next, (
                f"step {t}: batch greedy {batch_next} != "
                f"incremental greedy {incr_next}")
            cur = torch.cat([cur, gen[:, 6 + t: 7 + t]], dim=1)
        assert torch.equal(cur, gen)

    def test_logits_match_batch_closely(self):
        # Stronger than argmax: the incremental logits themselves. Compare
        # like with like — batch logits of the token at position L must match
        # the incrementally-evolved logits of that same token.
        m = scaled_model(loops=3, scale=4.0)
        prompt = torch.randint(0, 19, (1, 6))
        gen = m.generate(prompt, max_new_tokens=2, temperature=0)
        cur = prompt
        for t in range(2):
            nxt = gen[:, len(prompt[0]) + t: len(prompt[0]) + t + 1]
            # Batch: logits of the newly appended token's position.
            with torch.no_grad():
                cur = torch.cat([cur, nxt], dim=1)
                full = m(cur)
                batch_logits = full[0, -1]
            # Incremental: evolve that token against caches of its prefix.
            with torch.no_grad():
                _, (ks, vs) = m.forward_with_cache(cur[:, :-1])
                x = m.emb(nxt)
                for l in range(m.n_loops):
                    h = m.ln1(x)
                    q, k, v = m._attn_proj(h)
                    x = x + core.causal_mha_cached(
                        q, torch.cat([ks[l], k], dim=2),
                        torch.cat([vs[l], v], dim=2), m.wo)
                    x = x + m._mlp(m.ln2(x))
                incr_logits = core.readout(x, m.w_out, m.b_out)[0, -1]
            assert torch.allclose(batch_logits, incr_logits, atol=1e-4), (
                f"step {t}: max abs diff "
                f"{(batch_logits - incr_logits).abs().max().item():.2e}")

    def test_batched_generation(self):
        m = scaled_model(vocab=13, d=8, hidden=8, heads=2, loops=2)
        prompt = torch.randint(0, 13, (2, 5))
        gen = m.generate(prompt, max_new_tokens=3, temperature=0.9, top_k=5,
                         seed=1)
        assert gen.shape == (2, 8)
        assert (gen >= 0).all() and (gen < 13).all()

    def test_repetition_penalty_accepted(self):
        m = scaled_model(vocab=13, d=8, hidden=8, heads=2, loops=2, scale=3.0)
        prompt = torch.randint(0, 13, (1, 4))
        gen = m.generate(prompt, max_new_tokens=4, temperature=0.9,
                         top_k=10, repetition_penalty=1.3, seed=2)
        assert gen.shape == (1, 8)