"""Tests for crash-safe checkpointing: atomic save + full-state resume."""

import os
import tempfile

import torch

from train import atomic_save, CHECKPOINT_PATH, score_verdict


class TestAtomicSave:
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ckpt.pt")
            atomic_save({"a": torch.tensor([1.0, 2.0])}, path)
            assert os.path.exists(path)
            assert not os.path.exists(path + ".tmp")
            loaded = torch.load(path, weights_only=False)
            assert torch.equal(loaded["a"], torch.tensor([1.0, 2.0]))

    def test_replace_never_corrupts_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ckpt.pt")
            atomic_save({"v": 1}, path)
            atomic_save({"v": 2}, path)
            assert torch.load(path, weights_only=False)["v"] == 2


class TestResumeState:
    def test_full_state_round_trip(self):
        """Model + optimizer + scheduler state must survive a save/load."""
        from nca_lm.model_2d import NCA2D_LM
        m1 = NCA2D_LM(vocab_size=32, d_model=8, hidden=8, grid_width=2,
                      n_steps=2)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
        sched1 = torch.optim.lr_scheduler.OneCycleLR(
            opt1, max_lr=1e-3, total_steps=10)

        idx = torch.randint(0, 32, (1, 4))
        loss = m1(idx).sum()
        loss.backward()
        opt1.step()
        sched1.step()

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, CHECKPOINT_PATH)
            atomic_save({"model": m1.state_dict(),
                         "opt": opt1.state_dict(),
                         "sched": sched1.state_dict(),
                         "epoch": 3, "steps_into_epoch": 7,
                         "global_step": 12, "best_val": 4.5,
                         "best_state": None, "patience_count": 2,
                         "torch_rng": torch.get_rng_state()}, path)

            m2 = NCA2D_LM(vocab_size=32, d_model=8, hidden=8, grid_width=2,
                          n_steps=2)
            opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
            sched2 = torch.optim.lr_scheduler.OneCycleLR(
                opt2, max_lr=1e-3, total_steps=10)
            ck = torch.load(path, weights_only=False)
            m2.load_state_dict(ck["model"])
            opt2.load_state_dict(ck["opt"])
            sched2.load_state_dict(ck["sched"])
            torch.set_rng_state(ck["torch_rng"])

        # Weights identical after restore.
        for (k1, v1), (k2, v2) in zip(m1.state_dict().items(),
                                      m2.state_dict().items()):
            assert torch.equal(v1, v2), f"weight mismatch at {k1}"
        # Optimizer step counters restored.
        assert opt2.state_dict()["state"][
            list(opt2.state_dict()["state"].keys())[0]]["step"] == \
            opt1.state_dict()["state"][
                list(opt1.state_dict()["state"].keys())[0]]["step"]
        # Scheduler + bookkeeping restored.
        assert sched2.get_last_lr() == sched1.get_last_lr()
        assert ck["epoch"] == 3 and ck["steps_into_epoch"] == 7
        assert ck["best_val"] == 4.5 and ck["patience_count"] == 2

    def test_resume_skips_batches_exactly(self):
        """Deterministic per-epoch shuffle: same generator = same order."""
        torch.manual_seed(0)
        ids = torch.arange(64)
        from nca_lm.data import SlidingWindowDataset
        ds = SlidingWindowDataset(ids, seq_len=4, stride=4)
        batches = []
        for epoch_seed in (0, 1):
            g = torch.Generator()
            g.manual_seed(0 + epoch_seed)
            dl = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True,
                                             generator=g)
            batches.append([b[0][0].tolist() for b in dl])
        # Same seed -> same order (resume skip depends on this).
        assert len(batches[0]) > 0
        g = torch.Generator()
        g.manual_seed(0)
        dl2 = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True,
                                          generator=g)
        again = [b[0][0].tolist() for b in dl2]
        assert again == batches[0]
        assert batches[1] != batches[0]  # different epochs differ


class TestScoreVerdict:
    """A run whose deepest band overflows before the rule settles is still
    starting: it has no score yet to be out of patience against."""

    def test_before_any_finite_score_a_nan_epoch_waits(self):
        assert score_verdict(3.0, float("inf")) == "best"
        assert score_verdict(float("nan"), float("inf")) == "waiting"
        assert score_verdict(float("inf"), float("inf")) == "waiting"

    def test_once_a_best_exists_a_diverged_epoch_is_a_worse_one(self):
        assert score_verdict(3.5, 3.0) == "worse"
        assert score_verdict(float("nan"), 3.0) == "worse"
        assert score_verdict(3.0, 3.0) == "worse"  # not better by enough
        assert score_verdict(2.99, 3.0) == "best"
