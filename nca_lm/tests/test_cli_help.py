"""Every command-line entry point must be able to print its own help.

argparse validates a help string when the argument is added, so one bare
``%`` in a help text makes the whole program exit before it does anything.
"""

import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CLIS = [["train.py"], ["tsweep.py"], ["generate.py"], ["bench_fit.py"],
        ["depth_analysis.py"], ["chat.py"], ["-m", "nca_lm.code_garden"],
        ["-m", "nca_lm.pypi_harvest"], ["-m", "nca_lm.stack_fns"],
        ["-m", "nca_lm.mix_gardens"]]
CLIS += [["-m", "nca_lm.tiers"], ["-m", "nca_lm.tier_probe"], ["-m", "nca_lm.jev_probe"],
         ["-m", "nca_lm.distill", "questions"], ["-m", "nca_lm.distill", "answers"],
         ["-m", "nca_lm.distill", "garden"]]


@pytest.mark.parametrize("cli", CLIS, ids=lambda c: " ".join(c))
def test_help_exits_cleanly(cli):
    proc = subprocess.run([sys.executable, *cli, "--help"], cwd=ROOT,
                          capture_output=True, text=True, timeout=120,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout
