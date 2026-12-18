"""Tests for typed decisions: answer/confidence math, questions, calibration."""

import math

import pytest
import torch

from nca_lm.decisions import (Decision, Question, answer, brier,
                              calibration_loss, expected_calibration_error,
                              log_loss, parse_question, reliability_curve,
                              validate_question)


class TestAnswer:
    def test_noul_one_hot_is_true_with_full_confidence(self):
        d = answer([1.0, 0.0], "noul")
        assert d.value is True and d.confidence == 1.0

    def test_noul_uniform_is_zero_confidence(self):
        d = answer([0.5, 0.5], "noul")
        assert d.confidence == 0.0

    def test_noul_known_confidence(self):
        # (0.6 - 0.5) / (1 - 0.5) = 0.2
        d = answer([0.6, 0.4], "noul")
        assert d.value is True and abs(d.confidence - 0.2) < 1e-12

    def test_noul_false_when_false_leads(self):
        d = answer([0.2, 0.8], "noul")
        assert d.value is False and d.confidence == pytest.approx(0.6)

    def test_noul_tie_breaks_toward_true(self):
        # The lower index is "true"; a tie must not waffle.
        assert answer([0.5, 0.5], "noul").value is True

    def test_choice_mode_is_argmax(self):
        d = answer([0.1, 0.2, 0.7], "choice")
        assert d.value == 2 and d.confidence == pytest.approx(0.55)

    def test_choice_tie_breaks_toward_lower_index(self):
        assert answer([0.4, 0.4, 0.2], "choice").value == 0

    def test_choice_items_give_the_chosen_string(self):
        d = answer([0.1, 0.9], "choice", items=["red", "blue"])
        assert d.value == "blue"

    def test_score_value_is_probability_weighted_average(self):
        # 0*0.2 + 1*0.3 + 2*0.5 = 1.3
        d = answer([0.2, 0.3, 0.5], "score")
        assert d.value == pytest.approx(1.3)

    def test_score_one_hot_has_full_confidence(self):
        d = answer([0.0, 0.0, 1.0], "score")
        assert d.value == 2.0 and d.confidence == 1.0

    def test_score_known_confidence(self):
        # n=4: MAD_uniform = 1.0; mode 1: MAD = 0.1*1 + 0.2*1 + 0.1*2 = 0.5
        d = answer([0.1, 0.6, 0.2, 0.1], "score")
        assert d.confidence == pytest.approx(0.5)

    def test_score_mass_far_from_center_clamps_to_zero(self):
        # MAD = 0.7 exceeds MAD_uniform = 2/3 (n=3): the subtraction goes
        # negative and the clamp keeps confidence honest at 0.
        assert answer([0.2, 0.3, 0.5], "score").confidence == 0.0

    def test_score_uniform_has_zero_confidence(self):
        # MAD = MAD_uniform regardless of where the mode lands, so even an
        # off-center mode gives 0 here — via the clamp, not the subtraction.
        assert answer([0.25] * 4, "score").confidence == 0.0

    def test_decision_holds_the_distribution(self):
        d = answer([0.3, 0.7], "noul")
        assert isinstance(d, Decision) and d.distribution == [0.3, 0.7]

    def test_rejects_unknown_kind(self):
        with pytest.raises(ValueError):
            answer([0.5, 0.5], "maybe")

    def test_rejects_short_distribution(self):
        with pytest.raises(ValueError):
            answer([1.0], "noul")

    def test_rejects_unnormalised_distribution(self):
        with pytest.raises(ValueError):
            answer([0.5, 0.6], "choice")

    def test_rejects_negative_probability(self):
        with pytest.raises(ValueError):
            answer([-0.1, 1.1], "choice")

    def test_rejects_non_binary_noul(self):
        with pytest.raises(ValueError):
            answer([1 / 3] * 3, "noul")

    def test_rejects_items_for_noul(self):
        with pytest.raises(ValueError):
            answer([0.5, 0.5], "noul", items=["a", "b"])

    def test_rejects_items_length_mismatch(self):
        with pytest.raises(ValueError):
            answer([0.5, 0.5], "choice", items=["a"])


class TestQuestion:
    def test_valid_choice_question_round_trips(self):
        obj = {"type": "choice", "instructions": "Pick a primary colour.",
               "criteria": "exactly one", "items": ["red", "green", "blue"]}
        q = parse_question(obj)
        assert q.type == "choice" and q.items == ["red", "green", "blue"]

    def test_valid_noul_question_has_no_items(self):
        obj = {"type": "noul", "instructions": "Is 2 even?",
               "criteria": "true only if even"}
        assert parse_question(obj).items is None

    def test_bad_type_is_rejected(self):
        obj = {"type": "essay", "instructions": "i", "criteria": "c"}
        assert validate_question(obj) and "type" in validate_question(obj)[0]

    def test_empty_instructions_rejected(self):
        obj = {"type": "noul", "instructions": "  ", "criteria": "c"}
        assert any("instructions" in e for e in validate_question(obj))

    def test_choice_needs_items(self):
        obj = {"type": "choice", "instructions": "i", "criteria": "c"}
        assert any("items" in e for e in validate_question(obj))

    def test_choice_needs_distinct_items(self):
        obj = {"type": "choice", "instructions": "i", "criteria": "c",
               "items": ["a", "a"]}
        assert any("distinct" in e for e in validate_question(obj))

    def test_single_item_rejected(self):
        obj = {"type": "score", "instructions": "i", "criteria": "c",
               "items": ["only"]}
        assert any("items" in e for e in validate_question(obj))

    def test_noul_with_items_rejected(self):
        obj = {"type": "noul", "instructions": "i", "criteria": "c",
               "items": ["true", "false"]}
        assert any("fixed" in e for e in validate_question(obj))

    def test_non_object_rejected(self):
        assert validate_question(["noul"]) != []


class TestBrier:
    def test_correct_one_hots_score_zero(self):
        assert brier([[1.0, 0.0], [0.0, 1.0]], [0, 1]) == 0.0

    def test_wrong_one_hot_is_two_for_binary(self):
        assert brier([[1.0, 0.0]], [1]) == 2.0

    def test_uniform_on_binary_is_half(self):
        assert brier([[0.5, 0.5]], [0]) == pytest.approx(0.5)

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            brier([[0.5, 0.5]], [])

    def test_rejects_empty_batch(self):
        with pytest.raises(ValueError):
            brier([], [])

    def test_rejects_out_of_range_answer(self):
        with pytest.raises(ValueError):
            brier([[0.5, 0.5]], [5])


class TestLogLoss:
    def test_certain_and_correct_costs_nothing(self):
        assert log_loss([[1.0, 0.0]], [0]) == 0.0

    def test_uniform_on_binary_is_log_two(self):
        assert log_loss([[0.5, 0.5]], [0]) == pytest.approx(math.log(2.0))

    def test_certain_and_wrong_is_huge_but_finite(self):
        loss = log_loss([[0.0, 1.0]], [0])
        assert math.isfinite(loss) and loss > 20.0


def _calibrated_batch(n_per_bin: int = 20, bins: int = 10):
    """Binary questions calibrated by construction: in each bin, exactly
    the confidence-sized fraction of the argmax answers is correct.

    Only the upper bins are reachable: a binary distribution's top
    probability is >= 0.5, so confidence sweeps [0.5, 1) and bins 5..bins-1
    are the ones that can be filled.
    """
    probs, correct = [], []
    for m in range(bins // 2, bins):
        c = (m + 0.5) / bins
        for i in range(n_per_bin):
            probs.append([c, 1.0 - c])
            correct.append(0 if i < round(n_per_bin * c) else 1)
    return probs, correct


class TestExpectedCalibrationError:
    def test_perfectly_calibrated_data_has_tiny_error(self):
        probs, correct = _calibrated_batch()
        assert expected_calibration_error(probs, correct) < 1e-6

    def test_overconfident_data_has_large_error(self):
        # Always claims 0.9, is right half the time: ECE = 0.4.
        probs = [[0.9, 0.1]] * 100
        correct = [0] * 50 + [1] * 50
        ece = expected_calibration_error(probs, correct)
        assert ece == pytest.approx(0.4, abs=1e-9)

    def test_confidence_of_one_lands_in_last_bin(self):
        probs, correct = [[1.0, 0.0]], [0]
        assert expected_calibration_error(probs, correct, bins=10) == 0.0
        accs, _, ns = reliability_curve(probs, correct, bins=10)
        assert ns == [1] and accs == [1.0]

    def test_single_bin_covers_everything(self):
        probs, correct = _calibrated_batch()
        ece = expected_calibration_error(probs, correct, bins=1)
        # Aggregate accuracy equals aggregate confidence here too, so even
        # one bin is calibrated; the point is that bins=1 is a valid ask.
        assert ece < 1e-6

    def test_rejects_bad_bins(self):
        with pytest.raises(ValueError):
            expected_calibration_error([[0.5, 0.5]], [0], bins=0)


class TestReliabilityCurve:
    def test_diagonal_for_calibrated_data(self):
        probs, correct = _calibrated_batch()
        accs, confs, ns = reliability_curve(probs, correct)
        # Binary confidence cannot dip below 0.5, so only the upper half
        # of the bins fill; every filled bin lies on the diagonal.
        assert len(accs) == len(confs) == len(ns) == 5
        assert sum(ns) == len(probs)
        for a, c in zip(accs, confs):
            assert a == pytest.approx(c, abs=1e-9)

    def test_overconfident_data_sits_below_the_diagonal(self):
        probs = [[0.9, 0.1]] * 100
        correct = [0] * 50 + [1] * 50
        accs, confs, _ = reliability_curve(probs, correct)
        assert len(accs) == 1 and confs[0] - accs[0] == pytest.approx(0.4)

    def test_empty_bins_are_dropped_in_order(self):
        probs = [[0.95, 0.05]] * 30
        correct = [0] * 30
        _, confs, ns = reliability_curve(probs, correct, bins=10)
        assert ns == [30] and confs == [pytest.approx(0.95)]


class TestCalibrationLoss:
    def test_matches_pure_brier(self):
        probs = [[0.8, 0.2], [0.3, 0.7]]
        correct = [0, 1]
        got = calibration_loss(torch.tensor(probs), torch.tensor(correct))
        assert got.item() == pytest.approx(brier(probs, correct))

    def test_matches_pure_log_loss(self):
        probs = [[0.8, 0.2], [0.3, 0.7]]
        correct = [0, 1]
        got = calibration_loss(torch.tensor(probs), torch.tensor(correct),
                               kind="log")
        assert got.item() == pytest.approx(log_loss(probs, correct))

    def test_gradient_flows_to_the_head(self):
        logits = torch.randn(4, 3, requires_grad=True)
        correct = torch.tensor([0, 1, 2, 1])
        loss = calibration_loss(torch.softmax(logits, dim=-1), correct)
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0

    def test_perfect_one_hots_give_zero_brier(self):
        probs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        assert calibration_loss(probs, torch.tensor([0, 1])).item() == 0.0

    def test_rejects_unknown_kind(self):
        with pytest.raises(ValueError):
            calibration_loss(torch.tensor([[0.5, 0.5]]), torch.tensor([0]),
                             kind="mse")

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError):
            calibration_loss(torch.tensor([[0.5, 0.5]]),
                             torch.tensor([0, 1]))

    def test_rejects_empty_batch(self):
        with pytest.raises(ValueError):
            calibration_loss(torch.zeros(0, 2), torch.zeros(0, dtype=torch.long))

    def test_rejects_out_of_range_index(self):
        with pytest.raises(ValueError):
            calibration_loss(torch.tensor([[0.5, 0.5]]), torch.tensor([2]))
