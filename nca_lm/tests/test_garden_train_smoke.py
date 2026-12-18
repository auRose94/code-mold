"""End to end on CPU with a toy harvest: garden -> shards -> train.py -> checkpoint.

Exercises the pieces a real run depends on and nothing here is mocked: a
garden with documents, task pairs and a package-level holdout; a multi-band
run with 1/depth-sampled bands on the 4D field with the attention hop; a
checkpoint the sweep tool can load.
"""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.dirname(__file__))


def make_toy_harvest(root, n_packages=24):
    src = root / "src"
    src.mkdir(parents=True)
    rows = []
    for p in range(n_packages):
        parts = []
        for f in range(3):
            body = "\n".join(
                f'def fn_{p}_{f}_{k}(x):\n    """Compute value {k} for case {p}."""\n'
                f'    total = x + {k}\n    return total * {k + 1}\n' for k in range(6))
            parts.append(f"# ---- pkg{p}-1.0/pkg{p}/mod{f}.py\n{body}")
        (src / f"{p:05d}_pkg{p}.txt").write_text("\n\n".join(parts) + "\n")
        rows.append({"rank": p, "project": f"pkg{p}", "status": "accepted",
                     "file": f"{p:05d}_pkg{p}.txt", "n_files": 3})
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("arch,grid", [
    # 64 tokens = two hyperprisms (4*4*2) or four planes (4*4) of context.
    ("field4d-attn", ["--grid-width", "4", "--grid-height", "4", "--grid-depth", "2",
                      "--grid-layers", "1"]),
    ("field3d-attn", ["--grid-width", "4", "--grid-height", "4"]),
])
def test_garden_to_checkpoint(tmp_path, arch, grid):
    import test_code_garden as helper
    from nca_lm import code_garden as cg
    from nca_lm.data import train_tokenizer

    harvest = tmp_path / "harvest"
    make_toy_harvest(harvest)
    tok_path = tmp_path / "tokenizer.json"
    tok = train_tokenizer((harvest / "src" / "00000_pkg0.txt").read_text() + helper.SRC_A,
                          vocab_size=300, path=str(tok_path))
    V = tok.get_vocab_size()
    garden = tmp_path / "garden"
    stats = cg.build_garden(str(harvest), tok, str(garden), shard_tokens=400,
                            holdout_fraction=0.25)
    assert stats["packages"] == 24 and stats["task_pairs"] == 24 * 3 * 6
    assert stats["shards"]["train"] >= 1 and stats["shards"]["holdout"] >= 1

    out = tmp_path / "model.pt"
    # The run's rolling checkpoint must not touch the repo's own: a test run
    # of the trainer on a training machine would overwrite a paused run.
    real = os.path.join(ROOT, "data", f"checkpoint-{arch}.pt")
    before = os.stat(real).st_mtime_ns if os.path.exists(real) else None
    proc = subprocess.run(
        [sys.executable, "-u", "train.py", "--arch", arch, *grid,
         "--shards-dir", str(garden), "--val-shards-dir", str(garden / "holdout"),
         "--tokenizer", str(tok_path), "--vocab", str(V),
         "--d-model", "16", "--hidden", "16", "--steps", "2", "--seq-len", "64",
         "--epochs", "1", "--batch", "4", "--lr", "1e-3", "--dropout", "0.0",
         "--num-workers", "0", "--multi-depth", "1,2", "--band-sampling", "inv",
         "--eval-every", "5", "--eval-windows", "4", "--epoch-eval-windows", "4",
         "--band-loss-clamp", "20",
         "--save-every", "0", "--out", str(out), "--ckpt-dir", str(tmp_path / "run")],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    log = proc.stdout + proc.stderr
    assert proc.returncode == 0, log
    assert "multi-band training: depths [1, 2], one band per step" in log
    assert "val T1:" in log and "T2:" in log
    # A learning-curve point mid-epoch, scored at both bands, followed by
    # the capped mean and the share of positions that ran away.
    mid = [line for line in log.splitlines() if "eval step" in line]
    assert mid and "T1:" in mid[-1] and "T2:" in mid[-1], log
    assert any("capped val" in line and "runaway" in line for line in log.splitlines()), log
    assert "saved model" in log and out.exists()
    after = os.stat(real).st_mtime_ns if os.path.exists(real) else None
    assert after == before

    import torch
    import tsweep
    ckpt = torch.load(str(out), map_location="cpu", weights_only=False)
    assert ckpt["config"]["arch"] == arch
    model, cfg, _, missing = tsweep.load_for_sweep(str(out), 3, "cpu")
    assert not missing
    assert model(torch.randint(0, V, (1, 64))).shape == (1, 64, V)
