"""run_ab.sh: the matched-parameter topology A/B launcher (dry run only)."""

import os
import subprocess

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
SCRIPT = os.path.join(ROOT, "run_ab.sh")


def dry_run(tmp_path, *args):
    proc = subprocess.run(["bash", SCRIPT, str(tmp_path / "garden"), str(tmp_path / "ab"),
                           "--dry-run", *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=60,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def arms(out):
    """{arm name: command line} from a dry-run listing."""
    result, name = {}, None
    for line in out.splitlines():
        if line.startswith("=== arm "):
            name = line.split()[2].rstrip(":")
        elif line.startswith("  python3") and name:
            result[name] = line.strip()
    return result


def test_three_arms_with_matched_rule_budgets(tmp_path):
    got = arms(dry_run(tmp_path))
    assert list(got) == ["2d", "3d", "4d"]
    # Same budget, so the more slots a topology perceives, the narrower
    # its rule.
    assert "--arch field2d-attn --grid-width 64 " in got["2d"]
    assert "--arch field3d-attn --grid-width 32 --grid-height 8 " in got["3d"]
    assert "--arch field4d-attn --grid-width 8 --grid-height 4 --grid-depth 4 --grid-layers 2 " in got["4d"]
    assert "--hidden 13952 " in got["2d"]
    assert "--hidden 6080 " in got["3d"]
    assert "--hidden 2240 " in got["4d"]


def test_everything_else_is_identical(tmp_path):
    got = arms(dry_run(tmp_path))
    # Strip the per-arm differences; what remains must be the same run.
    def common(cmd):
        for bit in ("field2d-attn --grid-width 64", "field3d-attn --grid-width 32 --grid-height 8",
                    "field4d-attn --grid-width 8 --grid-height 4 --grid-depth 4 --grid-layers 2"):
            cmd = cmd.replace(bit, "ARCH")
        return cmd.replace("--hidden 13952", "--hidden H").replace(
            "--hidden 6080", "--hidden H").replace("--hidden 2240", "--hidden H")

    lines = {common(c).rsplit("--out", 1)[0] for c in got.values()}
    assert len(lines) == 1
    (line,) = lines
    for needle in ("--d-model 256", "--seq-len 1024", "--batch 4", "--steps 8",
                   "--multi-depth 8,16,32", "--band-sampling inv",
                   "--band-loss-clamp 20", "--epochs 1",
                   "--seed 0", "--dropout 0.0", "--eval-every 2000",
                   "--eval-windows 512", "--grad-checkpoint",
                   f"--shards-dir {tmp_path}/garden ",
                   f"--val-shards-dir {tmp_path}/garden/holdout ",
                   f"--tokenizer {tmp_path}/garden/tokenizer.json"):
        assert needle in line, needle
    assert "--resume" not in line


def test_selecting_arms_and_passing_resume(tmp_path):
    got = arms(dry_run(tmp_path, "--resume", "4d", "2d"))
    assert list(got) == ["4d", "2d"]
    assert all("--resume" in c for c in got.values())


def test_knobs_come_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("AB_D_MODEL", "128")
    monkeypatch.setenv("AB_BUDGET", "6000000")
    monkeypatch.setenv("AB_SEQ", "512")
    monkeypatch.setenv("AB_BATCH", "2")
    monkeypatch.setenv("AB_EPOCHS", "3")
    monkeypatch.setenv("AB_BANDS", "8,16")
    monkeypatch.setenv("AB_SAMPLING", "uniform")
    monkeypatch.setenv("AB_EVAL_EVERY", "0")
    monkeypatch.setenv("AB_EVAL_WINDOWS", "64")
    monkeypatch.setenv("AB_EXTRA", "--lr 1e-4")
    (cmd,) = arms(dry_run(tmp_path, "3d")).values()
    for needle in ("--d-model 128", "--seq-len 512", "--batch 2", "--epochs 3",
                   "--multi-depth 8,16", "--band-sampling uniform",
                   "--eval-every 0", "--eval-windows 64", "--lr 1e-4"):
        assert needle in cmd, needle


def test_unknown_argument_is_refused(tmp_path):
    proc = subprocess.run(["bash", SCRIPT, str(tmp_path / "garden"), str(tmp_path / "ab"),
                           "--dry-run", "5d"],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2 and "unknown argument: 5d" in proc.stderr


def test_real_run_needs_a_finished_garden(tmp_path):
    proc = subprocess.run(["bash", SCRIPT, str(tmp_path / "garden"), str(tmp_path / "ab")],
                          cwd=ROOT, capture_output=True, text=True, timeout=60,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert proc.returncode == 1
    assert "missing:" in proc.stderr and "no shards" in proc.stderr


def test_a_routed_arm_matches_the_dense_budget_over_its_experts(tmp_path):
    (cmd,) = arms(dry_run(tmp_path, "moe")).values()
    assert "--arch field2d-attn-moe --grid-width 64 " in cmd
    assert "--experts 8 --top-k 1 --aux-weight 0.01" in cmd
    from nca_lm import shapes
    hidden = int(cmd.split("--hidden ")[1].split()[0])
    dense = shapes.matched_hidden("field2d-attn", 256, 25_000_000)
    # the dense arm's budget, spent on eight narrow experts and a router
    spent = shapes.rule_params("field2d-attn-moe", 256, hidden, experts=8)
    assert 25_000_000 * 0.95 <= spent <= 25_000_000
    assert shapes.rule_params("field2d-attn-moe", 256, hidden + 64, experts=8) > 25_000_000
    assert hidden < dense // 8 + 64


def test_the_routed_arm_s_experts_come_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("AB_EXPERTS", "4")
    monkeypatch.setenv("AB_TOPK", "2")
    monkeypatch.setenv("AB_AUX", "0.05")
    (cmd,) = arms(dry_run(tmp_path, "moe")).values()
    assert "--experts 4 --top-k 2 --aux-weight 0.05" in cmd
    from nca_lm import shapes
    hidden = int(cmd.split("--hidden ")[1].split()[0])
    assert shapes.rule_params("field2d-attn-moe", 256, hidden, experts=4) <= 25_000_000
    assert shapes.rule_params("field2d-attn-moe", 256, hidden + 64, experts=4) > 25_000_000
