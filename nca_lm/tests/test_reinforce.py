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


class TestCalibration:
    """The verifier's verdict, taught to the field's own confidence."""

    def test_stated_confidence_averages_the_completion_only(self):
        from nca_lm.reinforce import calibration_penalty, stated_confidence
        p = torch.tensor([[9.0, 0.2, 0.4, 0.9, 9.0], [9.0, 0.6, 0.2, 9.0, 9.0]])
        y = torch.tensor([[-100, 3, 4, 5, -100], [-100, 3, 4, -100, -100]])
        assert stated_confidence(p, y).tolist() == pytest.approx([0.5, 0.4])
        # sure and right, sure and wrong, diffident and right
        penalty = calibration_penalty(torch.tensor([0.9, 0.9, 0.3]),
                                      torch.tensor([True, False, True]))
        assert penalty.item() == pytest.approx((0.01 + 0.81 + 0.49) / 3)
        assert calibration_penalty(torch.tensor([0.0, 1.0]),
                                   torch.tensor([False, True])).item() == 0.0

    @staticmethod
    def _headed(lr=0.1):
        from nca_lm.model_2d_attn_jev import NCA2DAttnJev_LM
        torch.manual_seed(0)
        model = NCA2DAttnJev_LM(vocab_size=32, d_model=8, hidden=16, grid_width=4,
                               n_steps=3)
        # only the heads learn here: what is measured is the head's lesson
        opt = torch.optim.Adam([*model.head_w.parameters(), *model.head_b.parameters()],
                               lr=lr)
        return model, opt

    def test_a_group_the_policy_gradient_has_nothing_to_say_about_still_teaches_it(self):
        from nca_lm.truth import FactTask
        model, opt = self._headed()
        # every sample is food and the baseline already says so: no advantage
        silent = rlvr_step(model, _StubTok(), opt, [FactTask(context=BOILING_Q)],
                           "cpu", k=2, max_new_tokens=4, baseline=1.0)
        assert silent["groups"] == 0
        tel = rlvr_step(model, _StubTok(), opt, [FactTask(context=BOILING_Q)],
                        "cpu", k=2, max_new_tokens=4, baseline=1.0,
                        calibration_weight=1.0)
        # a zero head states one half; the verdict is right, so it costs 0.25
        assert tel["groups"] == 1
        assert tel["confidence"] == pytest.approx(0.5, abs=1e-3)
        assert tel["miscalibration"] == pytest.approx(0.5, abs=1e-3)
        assert tel["loss"] == pytest.approx(0.25, abs=1e-3)

    def test_the_head_learns_what_the_verifier_says_about_it(self):
        from nca_lm.truth import FactTask
        model, opt = self._headed()
        for _ in range(12):
            tel = rlvr_step(model, _StubTok(), opt, [FactTask(context=BOILING_Q)],
                            "cpu", k=2, max_new_tokens=4, baseline=1.0,
                            calibration_weight=1.0)
        # the stub's answer is food on every step (the counts are per step)
        assert tel["food"] == 2 and tel["salt"] == 0
        assert tel["confidence"] > 0.6 and tel["miscalibration"] < 0.4

    def test_without_the_weight_nothing_changes(self):
        from nca_lm.truth import FactTask
        model, opt = self._headed()
        tel = rlvr_step(model, _StubTok(), opt, [FactTask(context=BOILING_Q)],
                        "cpu", k=2, max_new_tokens=4, baseline=1.0,
                        calibration_weight=0.0)
        assert tel["groups"] == 0 and tel["confidence"] == 0.0
