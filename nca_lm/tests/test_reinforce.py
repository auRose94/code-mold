"""Tests for RLVR: salt/food rewards, group advantages, policy loss math."""

import math

import pytest
import torch

from nca_lm.battery import TASKS
from nca_lm.reinforce import (group_advantages, policy_gradient_loss,
                              reward_for, rlvr_step, sample_group)


class TestRewards:
    def test_correct_is_food(self):
        r, v = reward_for("def add(a, b):\n    return a + b\n", TASKS[0])
        assert r == 1.0 and "food" in v

    def test_crash_is_salt(self):
        r, v = reward_for("def f(:\n    pass", TASKS[0])
        assert r == -0.5 and "salt" in v

    def test_runs_but_wrong_is_bland(self):
        r, v = reward_for("def add(a, b):\n    return a - b\n", TASKS[0])
        assert r == -0.1 and "bland" in v

    def test_no_code_is_salt(self):
        r, _ = reward_for(None, TASKS[0])
        assert r == -0.5


class TestGroupAdvantages:
    def test_group_mode_zero_mean_unit_std(self):
        r = torch.tensor([0.0, 0.0, 1.0, 1.0])
        adv = group_advantages(r)
        assert adv.mean().abs() < 1e-6
        assert adv.std(unbiased=False).sub(1.0).abs() < 1e-3

    def test_uniform_group_gives_zero_in_group_mode(self):
        adv = group_advantages(torch.tensor([1.0, 1.0, 1.0]))
        assert adv.abs().sum() == 0

    def test_food_above_salt(self):
        adv = group_advantages(torch.tensor([0.0, 1.0]))
        assert adv[1] > adv[0]

    def test_baseline_mode_keeps_signal_in_uniform_salt_group(self):
        # The cold-start fix: all-salt group with baseline 0.0 still pushes.
        adv = group_advantages(torch.tensor([-0.5, -0.5, -0.5]), baseline=0.0)
        assert (adv < 0).all()


class TestPolicyGradientLoss:
    def _toy(self, K=2, L=5, prompt_len=2, V=7):
        logits = torch.randn(K, L, V)
        y = torch.full((K, L), -100)
        y[:, prompt_len:L] = torch.randint(0, V, (K, L - prompt_len))
        return logits, y

    def test_loss_finite_and_decreases_on_high_prob_tokens(self):
        K, L, pl, V = 2, 5, 2, 7
        # One-hot-ish logits: high prob on target tokens.
        y = torch.randint(0, V, (K, L))
        logits = torch.full((K, L, V), -10.0)
        for k in range(K):
            for l in range(L):
                logits[k, l, y[k, l]] = 10.0
        adv = torch.tensor([1.0, 1.0])
        good = policy_gradient_loss(logits, y, adv, 0)
        logits_bad = logits.scatter(-1, y.unsqueeze(-1), -10.0)  # low on target
        bad = policy_gradient_loss(logits_bad, y, adv, 0)
        assert torch.isfinite(good) and good < bad

    def test_prompt_masked_out(self):
        logits, y = self._toy()
        adv = torch.tensor([1.0, -1.0])
        base = policy_gradient_loss(logits, y, adv, 2)
        # Scrambling prompt-position logits must not change the loss.
        scrambled = logits.clone()
        scrambled[:, :2] = torch.randn(2, 2, logits.shape[-1])
        masked = policy_gradient_loss(scrambled, y, adv, 2)
        assert torch.isclose(base, masked, atol=1e-5)

    def test_pad_targets_excluded(self):
        logits = torch.randn(2, 6, 9)
        y = torch.full((2, 6), -100)
        y[:, 3:] = 0  # pads at 0..2, then target 0 everywhere
        adv = torch.tensor([1.0, -1.0])
        loss = policy_gradient_loss(logits, y, adv, 1)  # prompt_len=1 < pad end
        assert torch.isfinite(loss)  # gather(-100) would have exploded


class TestBackoff:
    def test_rate_limit_responses_retry_with_backoff(self):
        from nca_lm.data_pipeline import backoff_delay
        assert backoff_delay(429, 0) == 45.0
        assert backoff_delay(503, 1) == 90.0

    def test_exhausted_retries_give_up(self):
        from nca_lm.data_pipeline import backoff_delay
        assert backoff_delay(429, 2) is None
        assert backoff_delay(404, 0) is None


BOILING_Q = "At what temperature does water boil at standard pressure?"


class _StubTok:
    """Word-per-token stub: encode yields distinct small ids, decode a
    canned answer — the fact verifier must see food whatever the untrained
    mold actually samples."""

    def __init__(self, vocab: int = 32,
                 text: str = "The boiling point of water is 100 c."):
        self.vocab = vocab
        self.text = text

    def encode(self, prompt: str):
        class _R:
            ids = [(i * 7 + 1) % self.vocab
                   for i in range(len(prompt.split()))]
        return _R()

    def decode(self, ids) -> str:
        return self.text


class TestFactTaskStep:
    def _tiny(self, V=32):
        from nca_lm.model import NCA_LM
        torch.manual_seed(0)
        model = NCA_LM(vocab_size=V, d_model=8, hidden=8, radius=2,
                       n_steps=3)
        return model, torch.optim.Adam(model.parameters(), lr=1e-3)

    def test_sample_group_prompt_override(self):
        model, _ = self._tiny()
        ids, sampled = sample_group(model, _StubTok(), "unused", "cpu", k=2,
                                    max_new_tokens=2, prompt="Q\n")
        assert ids.shape == (2, 1)  # the stub prompt is one word long
        assert len(sampled) == 2

    def test_mixed_code_and_fact_batch_learns_from_both(self):
        from nca_lm.truth import FactTask
        model, opt = self._tiny()
        tasks = [TASKS[0], FactTask(context=BOILING_Q)]
        tel = rlvr_step(model, _StubTok(), opt, tasks, "cpu", k=2,
                        max_new_tokens=4, gen_budget=24)
        # The stub's canned text answers the boiling question (food) but
        # is a syntax error as code (salt): both verifiers fired.
        assert tel["food"] == 2 and tel["salt"] == 2
        assert tel["groups"] == 2
        assert tel["reward"] == pytest.approx((2 * 1.0 + 2 * -0.5) / 4)
        assert math.isfinite(tel["loss"])

    def test_fact_task_defaults_to_seed_facts(self):
        from nca_lm.truth import FactTask
        model, opt = self._tiny()
        tel = rlvr_step(model, _StubTok(), opt,
                        [FactTask(context=BOILING_Q)], "cpu", k=1,
                        max_new_tokens=4)
        assert tel["food"] == 1 and tel["salt"] == 0
