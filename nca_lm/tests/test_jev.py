"""Jev-style cells: the labels, the heads' losses and scores, confidence gating."""

import pytest
import torch

from nca_lm import decisions, jev


def test_right_labels_mark_the_fields_own_mistakes():
    logits = torch.tensor([[[0.0, 1.0, 0.0], [5.0, 0.0, 0.0]]])  # picks 1, then 0
    y = torch.tensor([[1, 1]])
    assert jev.right_labels(logits, y).tolist() == [[jev.TRUE, jev.FALSE]]


def test_stop_labels_mark_where_the_turn_ends():
    y = torch.tensor([[3, 7, 7, 3]])
    assert jev.stop_labels(y, {7}).tolist() == [[jev.FALSE, jev.TRUE, jev.TRUE, jev.FALSE]]


def test_tier_labels_cover_every_position_or_none():
    assert jev.tier_labels(torch.zeros(2, 3, dtype=torch.long), 1).tolist() == [[1] * 3] * 2
    assert jev.tier_labels(torch.zeros(2, dtype=torch.long), None).tolist() == [jev.IGNORE] * 2


def test_a_head_is_trained_only_where_it_has_a_label():
    logits = {"right": torch.zeros(2, 4, 2, requires_grad=True),
              "tier": torch.zeros(2, 4, 3, requires_grad=True),
              "stop": torch.zeros(2, 4, 2)}
    labels = {"right": torch.tensor([[jev.TRUE, jev.FALSE, jev.IGNORE, jev.IGNORE],
                                     [jev.IGNORE] * 4]),
              "tier": torch.full((2, 4), jev.IGNORE)}
    losses = jev.head_losses(logits, labels)
    # tier has no labelled position and stop has no label at all
    assert set(losses) == {"right"}
    # a zero head is the uniform guess: Brier 0.5 over two choices
    assert losses["right"].item() == pytest.approx(0.5)
    losses["right"].backward()
    assert logits["right"].grad is not None and logits["tier"].grad is None


def test_scores_read_a_perfect_head_and_a_uniform_one():
    perfect = {"right": torch.tensor([[[8.0, -8.0], [-8.0, 8.0]]])}
    labels = {"right": torch.tensor([[jev.TRUE, jev.FALSE]])}
    scores = jev.head_scores(perfect, labels)["right"]
    assert scores["acc"] == 1.0
    assert scores["ece"] == pytest.approx(0.0, abs=1e-6)
    assert scores["brier"] == pytest.approx(0.0, abs=1e-6)
    assert "right acc 1.000 ece 0.000" in jev.scores_str({"right": scores})

    uniform = {"right": torch.zeros(1, 4, 2)}
    labels = {"right": torch.tensor([[jev.TRUE, jev.TRUE, jev.FALSE, jev.FALSE]])}
    scores = jev.head_scores(uniform, labels)["right"]
    # half right at half confidence is calibrated and worthless
    assert scores["acc"] == 0.5 and scores["ece"] < 0.06
    assert scores["brier"] == pytest.approx(0.5)


def test_a_confident_shallow_field_is_read_and_the_rest_falls_back():
    shallow = torch.zeros(1, 3, 5)
    deep = torch.ones(1, 3, 5)
    # true first: sure it is right, sure it is wrong, leaning right
    right = torch.tensor([[[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]]])
    out = jev.gated_logits(shallow, right, deep, threshold=0.5)
    assert out[0, 0].tolist() == [0.0] * 5
    assert out[0, 1].tolist() == [1.0] * 5
    assert out[0, 2].tolist() == [0.0] * 5
    assert jev.share_confident(right, 0.5) == pytest.approx(2 / 3)
    assert jev.share_confident(right, 0.95) == 0.0
    # one probability squeezed out of the head would quietly gate every
    # position by the first one's; it is refused
    with pytest.raises(ValueError, match="distribution"):
        jev.gated_logits(shallow, right[..., jev.TRUE], deep, threshold=0.5)


def test_a_heads_distribution_answers_through_the_decisions_module():
    probs = [0.5, 0.5]
    assert decisions.answer(probs, "noul").confidence == 0.0
