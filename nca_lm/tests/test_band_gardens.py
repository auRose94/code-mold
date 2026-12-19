"""Bands that read their own gardens, and a band drawn before its batch."""

import os
import random

import numpy as np
import pytest
import torch

from nca_lm.model_2d_attn import NCA2DAttn_LM
from train import (band_step, band_weights, choose_bands, garden_dataset,
                   holdout_dataset, parse_band_gardens, token_loss)


def test_parse_band_gardens():
    assert parse_band_gardens(["8=/g/a", " 16 = /g/b "]) == {8: "/g/a", 16: "/g/b"}
    assert parse_band_gardens([]) == {}


@pytest.mark.parametrize("bad", [["/g/a"], ["x=/g/a"], ["8="], ["= /g/a"],
                                 ["8=/a", "8=/b"]])
def test_parse_band_gardens_refuses_what_it_cannot_read(bad):
    with pytest.raises(SystemExit):
        parse_band_gardens(bad)


def test_choose_bands_draws_the_sequence_the_inline_draw_did():
    depths, weights = [8, 16, 32], [0.5, 0.3, 0.2]
    inline = random.Random(0)
    expected = [depths[inline.choices(range(3), weights)[0]] for _ in range(200)]
    rng = random.Random(0)
    assert [choose_bands(depths, weights, rng)[0] for _ in range(200)] == expected
    # no weights: every band, every step, and no draw is consumed
    assert choose_bands(depths, None, rng) == depths
    assert choose_bands([None], None, rng) == [None]


def _tiny(**kw):
    torch.manual_seed(0)
    return NCA2DAttn_LM(vocab_size=32, d_model=8, hidden=16, grid_width=4,
                        n_steps=2, **kw)


def test_each_band_reads_its_own_batch():
    m = _tiny()
    batches = {d: (torch.randint(0, 32, (2, 12)), torch.randint(0, 32, (2, 12)))
               for d in (1, 2)}
    xs = {d: b[0] for d, b in batches.items()}
    ys = {d: b[1] for d, b in batches.items()}
    got = band_step(m, xs, ys, [1, 2], None, random.Random(0))
    expected = sum(token_loss(m(batches[d][0], steps=d), batches[d][1]).item()
                   for d in (1, 2)) / 2
    assert got == pytest.approx(expected, rel=1e-5)
    assert m.w1.grad is not None


def test_a_draw_already_made_is_the_one_used():
    m = _tiny()
    x, y = torch.randint(0, 32, (2, 12)), torch.randint(0, 32, (2, 12))
    other = torch.randint(0, 32, (2, 12))
    # the weights would always draw band 2; the caller drew band 1
    got = band_step(m, {1: x, 2: other}, {1: y, 2: y}, [1, 2], [0.0, 1.0],
                    random.Random(0), chosen=[1])
    assert got == pytest.approx(token_loss(m(x, steps=1), y).item(), rel=1e-5)
    every = band_step(m, {1: x, 2: other}, {1: y, 2: y}, [1, 2], None,
                      random.Random(0))
    expected = (token_loss(m(x, steps=1), y).item()
                + token_loss(m(other, steps=2), y).item()) / 2
    assert every == pytest.approx(expected, rel=1e-5)


def test_one_batch_or_a_dictionary_for_each_but_not_one_of_each():
    m = _tiny()
    x, y = torch.randint(0, 32, (2, 12)), torch.randint(0, 32, (2, 12))
    with pytest.raises(TypeError):
        band_step(m, {1: x}, y, [1, 2], None, random.Random(0))


def test_garden_dataset(tmp_path):
    np.save(os.path.join(tmp_path, "shard_00000.npy"),
            np.arange(100, dtype=np.int32))
    ds = garden_dataset(str(tmp_path), seq_len=16)
    assert len(ds) == (100 - 16 - 1) // 16 + 1
    with pytest.raises(SystemExit):
        garden_dataset(str(tmp_path / "elsewhere"), seq_len=16)


def test_a_holdout_shorter_than_a_window_is_scored_on_whole_rows(tmp_path, capsys):
    np.save(os.path.join(tmp_path, "shard_00000.npy"),
            np.arange(200, dtype=np.int32))
    assert len(garden_dataset(str(tmp_path), seq_len=256)) == 0
    # three rows of 64 fit (a window of 192 wants 193 tokens); nothing is
    # scored at zero and reported as a perfect loss
    ds = holdout_dataset(str(tmp_path), seq_len=256, row=64)
    assert len(ds) == 1 and ds[0][0].numel() == 192
    assert "scored on 192-token ones" in capsys.readouterr().out
    assert len(holdout_dataset(str(tmp_path), seq_len=64, row=64)) == 3
    with pytest.raises(SystemExit, match="too little"):
        holdout_dataset(str(tmp_path), seq_len=256, row=256)


def test_bands_may_be_drawn_in_proportion_to_their_gardens():
    depths = [8, 16, 32, 64, 128]
    assert band_weights(depths, "tokens", sizes=[20, 30, 70, 200, 400]) == \
        pytest.approx([n / 720 for n in (20, 30, 70, 200, 400)])
    with pytest.raises(ValueError, match="garden size per band"):
        band_weights(depths, "tokens")
    with pytest.raises(ValueError, match="sizes"):
        band_weights(depths, "tokens", sizes=[0, 30, 70, 200, 400])
