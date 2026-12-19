"""End to end on CPU: the tier corpus -> a garden per band -> train.py.

Nothing mocked: each band reads only its own tier's garden, is scored on
that tier's holdout, and a banded run under a clock saves a checkpoint that
``generate.load_model`` hands back with its clock.
"""

import os
import subprocess
import sys

import pytest
from tokenizers import Tokenizer

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def _garden(tmp_path):
    from nca_lm import tiers
    out = str(tmp_path / "tiers")
    manifest = tiers.build(out, prompts=360, seed=0, vocab=300,
                           shard_tokens=1024, log=lambda *_: None)
    return out, manifest


def _train(tmp_path, out, extra, holdout=True, arch="field2d-attn"):
    model_path = str(tmp_path / "model.pt")
    tier = lambda n: os.path.join(out, f"tier{n}")    # noqa: E731
    holdout_dir = (["--val-shards-dir", os.path.join(tier(2), "holdout")]
                   if holdout else [])
    proc = subprocess.run(
        [sys.executable, "-u", "train.py", "--arch", arch,
         "--grid-width", "8",
         "--shards-dir", tier(2), *holdout_dir,
         "--tokenizer", os.path.join(out, "tokenizer.json"),
         "--vocab", str(Tokenizer.from_file(os.path.join(out, "tokenizer.json"))
                        .get_vocab_size()),
         "--band-garden", f"1={tier(1)}", "--band-garden", f"2={tier(2)}",
         "--d-model", "16", "--hidden", "16", "--steps", "1", "--seq-len", "48",
         "--epochs", "1", "--batch", "8", "--lr", "1e-3", "--dropout", "0.0",
         "--multi-depth", "1,2", "--band-sampling", "inv",
         "--eval-every", "4", "--eval-windows", "4", "--epoch-eval-windows", "4",
         "--save-every", "0", "--out", model_path,
         "--ckpt-dir", str(tmp_path / "run"), *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    log = proc.stdout + proc.stderr
    return proc, log, model_path


def test_each_band_trains_on_its_own_tier(tmp_path):
    out, _ = _garden(tmp_path)
    proc, log, model_path = _train(tmp_path, out, ["--clock", "2"])
    assert proc.returncode == 0, log
    assert "band 1: own garden" in log and "band 2: own garden" in log
    assert "multi-band training: depths [1, 2], one band per step" in log
    assert "val T1:" in log and "T2:" in log
    assert "saved model" in log and os.path.exists(model_path)

    import torch
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    assert ckpt["config"]["clock"] == 2
    assert "clock" in ckpt["state_dict"]

    import generate
    model, _ = generate.load_model(model_path, device="cpu",
                                   tokenizer_path=os.path.join(out, "tokenizer.json"))
    assert model.clock is not None and tuple(model.clock.shape) == (2, 16)


def test_without_a_clock_the_checkpoint_has_none(tmp_path):
    out, _ = _garden(tmp_path)
    proc, log, model_path = _train(tmp_path, out, [])
    assert proc.returncode == 0, log
    import torch
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    assert ckpt["config"]["clock"] == 0
    assert not any(k.startswith("clock") for k in ckpt["state_dict"])


def test_a_garden_for_a_depth_that_is_not_a_band_is_refused(tmp_path):
    out, _ = _garden(tmp_path)
    proc, log, _ = _train(tmp_path, out, ["--band-garden",
                                          f"4={os.path.join(out, 'tier4')}"])
    assert proc.returncode != 0
    assert "that are not bands" in log


def test_band_gardens_need_a_separate_holdout_directory(tmp_path):
    out, _ = _garden(tmp_path)
    proc, log, _ = _train(tmp_path, out, [], holdout=False)
    assert proc.returncode != 0
    assert "--band-garden needs --shards-dir and --val-shards-dir" in log


def test_a_fine_tune_onto_more_bands_begins_where_the_fewer_ended(tmp_path):
    out, _ = _garden(tmp_path)
    two, log, taught = _train(tmp_path, out, ["--band-readout"])
    assert two.returncode == 0, log
    deeper = ["--band-garden", f"4={os.path.join(out, 'tier4')}",
              "--multi-depth", "1,2,4", "--band-readout"]
    # a fine-tune asked of a checkpoint that is not there is not a run
    # from scratch
    gone, log, _ = _train(tmp_path, out, deeper + ["--init-from",
                                                   str(tmp_path / "nowhere.pt")])
    assert gone.returncode != 0 and "no such checkpoint" in log
    three, log, grown = _train(tmp_path, out, deeper + ["--init-from", taught])
    assert three.returncode == 0, log
    assert "readouts [1, 2] -> [1, 2, 4]" in log
    import torch
    bands = torch.load(grown, map_location="cpu", weights_only=False)["state_dict"]["w_band"]
    assert bands.shape[0] == 3
