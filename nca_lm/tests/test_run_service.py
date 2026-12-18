import os
import shutil
import subprocess
import time

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
SCRIPT = os.path.join(ROOT, "run_service.sh")


def sh(code: str, cwd=None) -> subprocess.CompletedProcess:
    """Run a snippet with the supervisor's helpers sourced (never its loop)."""
    return subprocess.run(["bash", "-c", f'source "{SCRIPT}"; {code}'],
                          capture_output=True, text=True, cwd=cwd, timeout=60)


class TestArchFromArgs:
    def test_reads_space_and_equals_forms(self):
        assert sh("arch_from_args --corpus code --arch field4d --steps 16").stdout.strip() == "field4d"
        assert sh("arch_from_args --arch=field2d-attn --resume").stdout.strip() == "field2d-attn"

    def test_defaults_to_field_like_train_py(self):
        assert sh("arch_from_args --corpus code").stdout.strip() == "field"

    def test_values_containing_arch_are_not_mistaken_for_the_flag(self):
        assert sh("arch_from_args --out data/my-arch.pt --steps 16").stdout.strip() == "field"
        assert sh("arch_from_args --note arch --arch field4d").stdout.strip() == "field4d"


class TestCkptDirFromArgs:
    def test_reads_space_and_equals_forms(self):
        assert sh("ckpt_dir_from_args --arch field3d-attn --ckpt-dir data/big").stdout.strip() == "data/big"
        assert sh("ckpt_dir_from_args --ckpt-dir=data/big").stdout.strip() == "data/big"

    def test_defaults_to_data(self):
        assert sh("ckpt_dir_from_args --arch field3d-attn").stdout.strip() == "data"


class TestIsComplete:
    def test_only_own_marker_or_the_manual_switch_completes(self, tmp_path):
        (tmp_path / "data").mkdir()
        assert sh("is_complete field4d", cwd=tmp_path).returncode != 0
        (tmp_path / "data" / "TRAINING_COMPLETE-field3d-attn").touch()
        assert sh("is_complete field4d", cwd=tmp_path).returncode != 0
        (tmp_path / "data" / "TRAINING_COMPLETE-field4d").touch()
        assert sh("is_complete field4d", cwd=tmp_path).returncode == 0

    def test_a_run_with_its_own_checkpoint_dir_is_completed_there_only(self, tmp_path):
        (tmp_path / "data").mkdir()
        (tmp_path / "big").mkdir()
        (tmp_path / "data" / "TRAINING_COMPLETE-field3d-attn").touch()   # a paused run's
        assert sh("is_complete field3d-attn big", cwd=tmp_path).returncode != 0
        (tmp_path / "big" / "TRAINING_COMPLETE-field3d-attn").touch()
        assert sh("is_complete field3d-attn big", cwd=tmp_path).returncode == 0

    def test_unsuffixed_marker_stops_every_supervisor(self, tmp_path):
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "TRAINING_COMPLETE").touch()
        for arch in ("field", "field4d", "field3d-attn"):
            assert sh(f"is_complete {arch}", cwd=tmp_path).returncode == 0


class TestKillTree:
    def test_kills_descendants_and_spares_strangers(self):
        token = f"killtree-test-{os.getpid()}"
        stranger = subprocess.Popen(["sleep", "300"])
        tree = subprocess.Popen(["bash", "-c", f"bash -c 'sleep 300 # {token}' & wait"])
        try:
            time.sleep(0.5)
            sh(f"kill_tree {tree.pid}")
            time.sleep(0.5)
            assert tree.poll() is not None
            assert stranger.poll() is None
            # The grandchild sleep is gone too: no orphaned descendants.
            assert subprocess.run(["pgrep", "-f", token], capture_output=True).returncode == 1
        finally:
            stranger.kill()
            stranger.wait()
            for pid in (tree.pid, *subprocess.run(["pgrep", "-f", token], capture_output=True,
                                                  text=True).stdout.split()):
                try:
                    os.kill(int(pid), 9)
                except (ProcessLookupError, ValueError):
                    pass


FAKE_TRAINER = '''
import os, sys, time
runs = int(open("data/runs").read()) if os.path.exists("data/runs") else 0
runs += 1
open("data/runs", "w").write(str(runs))
print(f"fake trainer run {runs}", flush=True)
assert sys.argv[1] == "--resume", sys.argv          # supervisor must resume
arch = sys.argv[sys.argv.index("--arch") + 1]
ckpt = sys.argv[sys.argv.index("--ckpt-dir") + 1] if "--ckpt-dir" in sys.argv else "data"
if os.path.exists("data/FAIL_TWICE") and runs < 3:
    sys.exit(1)                                       # crash: must be relaunched
if os.path.exists("data/HANG_ONCE") and runs == 1:
    time.sleep(3600)                                  # hung: watchdog must kill it
os.makedirs(ckpt, exist_ok=True)
open(f"{ckpt}/TRAINING_COMPLETE-{arch}", "w").write("done")
'''


@pytest.fixture
def fake_box(tmp_path):
    """A scratch checkout: the real supervisor, a fake train.py, fast clocks."""
    (tmp_path / "data").mkdir()
    shutil.copy(SCRIPT, tmp_path / "run_service.sh")
    (tmp_path / "train.py").write_text(FAKE_TRAINER)
    env = dict(os.environ, NCA_DEVICE="", NCA_LOG="data/svc.log", NCA_BACKOFF_SECONDS="0",
               NCA_POLL_SECONDS="1", NCA_STALL_MINUTES="2")
    return tmp_path, env


def run_supervisor(box, *args):
    tmp_path, env = box
    return subprocess.run(["bash", "./run_service.sh", "--arch", "field4d", *args],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)


class TestSupervise:
    def test_stops_on_its_own_arch_marker(self, fake_box):
        tmp_path, _ = fake_box
        proc = run_supervisor(fake_box)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (tmp_path / "data" / "runs").read_text() == "1"
        log = (tmp_path / "data" / "svc.log").read_text()
        assert "data/TRAINING_COMPLETE-field4d found" in log
        assert (tmp_path / "data" / "TRAINING_COMPLETE-field4d").exists()

    def test_relanches_after_crashes_until_complete(self, fake_box):
        tmp_path, _ = fake_box
        (tmp_path / "data" / "FAIL_TWICE").touch()
        proc = run_supervisor(fake_box)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (tmp_path / "data" / "runs").read_text() == "3"
        log = (tmp_path / "data" / "svc.log").read_text()
        assert log.count("trainer exited (code 1)") == 2

    def test_watchdog_kills_a_hung_trainer_and_resumes(self, fake_box):
        tmp_path, _ = fake_box
        (tmp_path / "data" / "HANG_ONCE").touch()
        proc = run_supervisor(fake_box)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (tmp_path / "data" / "runs").read_text() == "2"
        log = (tmp_path / "data" / "svc.log").read_text()
        assert "STALL" in log and "killing trainer" in log

    def test_a_run_with_its_own_checkpoint_dir_ignores_an_older_runs_marker(self, fake_box):
        # Same --arch as a finished run: its marker in data/ must not stop the
        # new one, whose own marker then lives in its checkpoint directory.
        tmp_path, _ = fake_box
        (tmp_path / "data" / "TRAINING_COMPLETE-field4d").write_text("done")
        proc = run_supervisor(fake_box, "--ckpt-dir", "big")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (tmp_path / "data" / "runs").read_text() == "1"
        assert (tmp_path / "big" / "TRAINING_COMPLETE-field4d").exists()
        assert "big/TRAINING_COMPLETE-field4d found" in (tmp_path / "data" / "svc.log").read_text()

    def test_exits_at_once_when_already_complete(self, fake_box):
        tmp_path, env = fake_box
        (tmp_path / "data" / "TRAINING_COMPLETE-field4d").write_text("done")
        proc = run_supervisor(fake_box)
        assert proc.returncode == 0
        assert not (tmp_path / "data" / "runs").exists()
