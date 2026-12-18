"""The heads' readings: capped loss, selective risk, the gated readout."""

import pytest
import torch
import torch.nn.functional as F

from nca_lm import jev, jev_probe


def _two_vocab(n=4):
    """Logits over two tokens whose loss is hand-checked: the true token
    at logit 0, the other at ``-a`` gives loss log(1 + e^-a)."""
    a = torch.tensor([0.0, 1.0, 2.0, 10.0])
    logits = torch.stack([torch.zeros(n), -a], dim=-1)[None]
    return logits, torch.zeros(1, n, dtype=torch.long)


def test_each_positions_loss_is_capped_where_the_trainer_caps_it():
    logits, y = _two_vocab()
    nll = jev_probe.token_nll(logits, y)
    assert nll.shape == y.shape
    assert nll[0, :3].tolist() == pytest.approx(torch.log1p(torch.exp(-torch.tensor([0., 1., 2.]))).tolist())
    assert nll.max() <= jev_probe.CAP
    # a sure wrong pick is cut to the cap, not carried in full
    wrong = torch.tensor([[[0.0, 30.0]]])
    assert jev_probe.token_nll(wrong, torch.zeros(1, 1, dtype=torch.long)).item() == jev_probe.CAP


def test_selective_risk_reads_the_claimed_positions():
    p = torch.tensor([0.95, 0.92, 0.65, 0.55, 0.40])
    ok = torch.tensor([True, True, False, True, True])
    rows = jev_probe.selective(p, ok, thresholds=(0.9, 0.5))
    assert rows == [(0.9, pytest.approx(2 / 5), pytest.approx(0.0)),
                    (0.5, pytest.approx(4 / 5), pytest.approx(1 / 4))]
    # nothing claimed at a threshold no one reaches
    assert jev_probe.selective(p, ok, thresholds=(0.999,)) == [(0.999, 0.0, 1.0)]


def test_the_gate_table_reads_both_fields_and_the_one_that_knows():
    # two positions: the shallow field is right at the first, wrong at the second
    shallow = torch.tensor([[[4.0, 0.0], [0.0, 4.0]]])
    deep = torch.tensor([[[0.0, 4.0], [4.0, 0.0]]])
    y = torch.zeros(1, 2, dtype=torch.long)
    right = torch.tensor([[[0.9, 0.1], [0.9, 0.1]]])   # sure of both: wrong about the second
    ok = shallow.argmax(-1) == y
    table = jev_probe.gate_table(shallow, right, deep, y, ok, thresholds=(0.5, 0.99))
    good, bad = F.cross_entropy(shallow[0], y[0], reduction="none")
    assert table["shallow"] == pytest.approx(((good + bad) / 2).item())
    assert table["deep"] == pytest.approx(((bad + good) / 2).item())
    assert table["gated"][0.5] == pytest.approx(table["shallow"])
    assert table["gated"][0.99] == pytest.approx(table["deep"])
    assert table["oracle"] == pytest.approx(good.item())


def test_gating_matches_jev_gated_logits():
    good_logits = torch.tensor([4.0, 0.0, 0.0, 0.0, 0.0])
    shallow = good_logits.repeat(1, 3, 1)
    deep = torch.tensor([0.0, 4.0, 0.0, 0.0, 0.0]).repeat(1, 3, 1)
    y = torch.zeros(1, 3, dtype=torch.long)
    # sure, not sure, sure: read shallow, deep, shallow
    right = torch.tensor([[[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]]])
    gated = jev_probe.token_nll(jev.gated_logits(shallow, right, deep, 0.5), y).mean()
    good = F.cross_entropy(good_logits[None], torch.zeros(1, dtype=torch.long)).item()
    bad = F.cross_entropy(deep[0, 0][None], torch.zeros(1, dtype=torch.long)).item()
    assert gated.item() == pytest.approx((2 * good + bad) / 3, abs=1e-6)


def test_the_turn_ends_where_the_stop_head_says():
    assert jev_probe.stop_at([0.1, 0.4, 0.9, 0.99], 0.5) == 3
    assert jev_probe.stop_at([0.1, 0.4], 0.5) == 2


class _Dots:
    """A tokenizer that reads a full stop as a sentence end, like the probe."""

    @staticmethod
    def decode(tokens):
        return " ".join("." if t == 46 else "word" for t in tokens)


def test_the_dial_report_reads_the_token_and_the_head():
    eos = 999
    ended = [{"token": t, "p_stop": p} for t, p in
             zip([120, 120, 46, 120, 120, 46, eos, 120, 46],
                 [0.1, 0.1, 0.1, 0.1, 0.9, 0.99, 1.0, 1.0, 1.0])]
    # cut off after its second sentence: the right count, but never ended
    cut = [{"token": t, "p_stop": 0.1} for t in [120, 120, 46, 120, 120, 46]]
    dial = jev_probe.dial_report({16: [ended, cut]}, _Dots, eos, {16: 2}, thresholds=(0.5,))
    by_token, by_head = dial["end token"][16], dial["stop head 0.5"][16]
    # the end token lets two sentences through both; the head ends the first after one
    assert by_token["sentences"] == [2, 2] and by_head["sentences"] == [1, 2]
    assert by_token["ended"] == [True, False] and by_head["ended"] == [True, False]
    # an answer that was cut off is not exact, whatever it had said by then
    assert by_token["exact"] == 0.5 and by_token["ended_share"] == 0.5
    assert by_head["exact"] == 0.0 and by_head["mean"] == 1.5
