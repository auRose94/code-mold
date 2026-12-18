"""The routed rule in the trainer: its balancing term reaches the gradients
and not the reported loss, and the arch trains end to end."""

import os
import random
import subprocess
import sys

import pytest
import torch

from nca_lm.model_2d_attn_moe import NCA2DAttnMoE_LM
from train import DEPTH_CAPABLE, band_step, token_loss, with_auxiliary

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def _moe():
    torch.manual_seed(0)
    return NCA2DAttnMoE_LM(vocab_size=32, d_model=8, hidden=16, grid_width=4,
                           n_steps=2, experts=2, top_k=1)


def test_the_arch_is_depth_capable():
    assert "field2d-attn-moe" in DEPTH_CAPABLE


def test_with_auxiliary_adds_the_term_only_when_asked_and_only_when_there():
    loss = torch.tensor(3.0)

    class Routed:
        last_aux_loss = torch.tensor(0.5)

    class Dense:
        last_aux_loss = None

    assert with_auxiliary(loss, Routed(), 0.0) is loss
    assert with_auxiliary(loss, Routed(), 0.1).item() == pytest.approx(3.05)
    assert with_auxiliary(loss, Dense(), 0.1) is loss
    assert with_auxiliary(loss, object(), 0.1) is loss


def test_the_term_reaches_the_gradients_and_not_the_reported_loss():
    x, y = torch.randint(0, 32, (2, 12)), torch.randint(0, 32, (2, 12))
    plain, routed = _moe(), _moe()
    plain.train()
    routed.train()
    reported = band_step(routed, x, y, [1, 2], None, random.Random(0),
                         aux_weight=0.5)
    plain.eval()
    expected = sum(token_loss(plain(x, steps=d), y).item() for d in (1, 2)) / 2
    assert reported == pytest.approx(expected, rel=1e-4)
    assert routed.last_aux_loss is not None and routed.last_aux_loss.item() > 0

    plain.train()
    band_step(plain, x, y, [1, 2], None, random.Random(0), aux_weight=0.0)
    assert any(not torch.equal(a.grad, b.grad)
               for a, b in zip(plain.parameters(), routed.parameters()))


def test_nothing_is_collected_outside_training():
    m = _moe()
    m.eval()
    with torch.no_grad():
        m(torch.randint(0, 32, (1, 8)))
    assert m.last_aux_loss is None


def test_trains_end_to_end_and_loads_back(tmp_path):
    sys.path.insert(0, os.path.dirname(__file__))
    from test_tier_train_smoke import _garden
    from tokenizers import Tokenizer
    out, _ = _garden(tmp_path)
    tokenizer_path = os.path.join(out, "tokenizer.json")
    model_path = str(tmp_path / "moe.pt")
    proc = subprocess.run(
        [sys.executable, "-u", "train.py", "--arch", "field2d-attn-moe",
         "--grid-width", "8", "--experts", "2", "--top-k", "1",
         "--shards-dir", os.path.join(out, "tier2"),
         "--val-shards-dir", os.path.join(out, "tier2", "holdout"),
         "--tokenizer", tokenizer_path,
         "--vocab", str(Tokenizer.from_file(tokenizer_path).get_vocab_size()),
         "--band-garden", f"1={os.path.join(out, 'tier1')}",
         "--d-model", "16", "--hidden", "16", "--steps", "1", "--seq-len", "48",
         "--epochs", "1", "--batch", "8", "--lr", "1e-3", "--dropout", "0.0",
         "--multi-depth", "1,2", "--band-sampling", "inv",
         "--eval-every", "8", "--eval-windows", "4", "--epoch-eval-windows", "4",
         "--save-every", "0", "--out", model_path,
         "--ckpt-dir", str(tmp_path / "run")],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    log = proc.stdout + proc.stderr
    assert proc.returncode == 0, log
    assert "arch=field2d-attn-moe" in log and "experts=2 top_k=1" in log
    assert "val T1:" in log and "T2:" in log

    import generate
    model, _ = generate.load_model(model_path, device="cpu",
                                   tokenizer_path=tokenizer_path)
    assert isinstance(model, NCA2DAttnMoE_LM)
    assert model.experts == 2 and model.top_k == 1
