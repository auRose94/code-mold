import math

import pytest
import torch
import torch.nn.functional as F

import depth_analysis as da
from nca_lm import core_2d
from nca_lm.model_2d import NCA2D_LM
from tsweep import load_val_slice


class TestPerPositionNll:
    def test_mean_equals_flat_cross_entropy(self):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(3, 7, 50, generator=g)
        y = torch.randint(0, 50, (3, 7), generator=g)
        nll = da.per_position_nll(logits, y)
        assert nll.shape == (3, 7)
        flat = F.cross_entropy(logits.reshape(-1, 50), y.reshape(-1))
        assert nll.mean().item() == pytest.approx(flat.item(), rel=1e-5)

    def test_perfect_prediction_costs_nothing(self):
        logits = torch.full((1, 4, 10), -20.0)
        logits[0, torch.arange(4), torch.arange(4) + 1] = 20.0
        y = torch.arange(1, 5).unsqueeze(0)
        assert da.per_position_nll(logits, y).max() < 1e-6


class TestSettlingStats:
    def test_cascade_grows_geometrically(self):
        base = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(0))
        traj = torch.stack([1.5 ** t * base for t in range(6)])
        norms, change = da.settling_stats(traj)
        assert norms.shape == (6,) and change.shape == (5,)
        assert da.geometric_growth(norms, 1, 5) == pytest.approx(1.5, rel=1e-5)
        assert change.tolist() == pytest.approx([0.5] * 5, rel=1e-4)

    def test_fixed_point_settles(self):
        g = torch.Generator().manual_seed(1)
        fixed = torch.randn(2, 3, 4, generator=g)
        bump = torch.randn(2, 3, 4, generator=g)
        traj = torch.stack([fixed + 0.5 ** t * bump for t in range(9)])
        norms, change = da.settling_stats(traj)
        assert da.geometric_growth(norms, 4, 8) == pytest.approx(1.0, abs=5e-3)
        assert change[0] > 0.2 and change[-1] < 0.02
        assert all(a > b for a, b in zip(change[:-1], change[1:]))
        # The bump halves per step, so past the first step so must the change.
        ratio = change[2:] / change[1:-1]
        assert (ratio - 0.5).abs().max() < 0.02

    def test_growth_is_static_for_constant_norm(self):
        assert da.geometric_growth(torch.full((5,), 3.0), 1) == pytest.approx(1.0)

    def test_growth_degenerate_window_is_nan(self):
        assert math.isnan(da.geometric_growth(torch.ones(3), 2))


class TestBandStats:
    def test_disjoint_strengths_give_oracle_headroom(self):
        # Band A is perfect on the first half, band B on the second.
        nll = torch.tensor([[0.0, 0.0, 4.0, 4.0], [4.0, 4.0, 0.0, 0.0]])
        s = da.band_stats(nll)
        assert s["ppl"] == pytest.approx([math.exp(2.0)] * 2)
        assert s["win_rate"] == [0.5, 0.5]
        assert s["tie_rate"] == 0.0
        assert s["oracle_ppl"] == pytest.approx(1.0)
        assert s["oracle_gain"] == pytest.approx(1.0 - 1.0 / math.exp(2.0))
        assert s["edge_mean_abs_nll_gap"] == pytest.approx(4.0)
        assert s["edge_disagree_rate"] == 1.0

    def test_identical_bands_are_all_ties_with_no_headroom(self):
        s = da.band_stats(torch.tensor([[1.0, 2.0, 3.0]] * 3))
        assert s["win_rate"] == [0.0, 0.0, 0.0]
        assert s["tie_rate"] == 1.0
        assert s["oracle_gain"] == pytest.approx(0.0, abs=1e-6)

    def test_single_band(self):
        s = da.band_stats(torch.tensor([[0.5, 1.5]]))
        assert s["ppl"] == pytest.approx([math.exp(1.0)])
        assert s["win_rate"] == [1.0]
        assert s["oracle_gain"] == 0.0

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            da.band_stats(torch.empty(2, 0))

    def test_a_diverged_band_is_the_worst_band_not_a_crash(self):
        # T past the cliff gives non-finite positions; the comparison must
        # still produce numbers (that band simply never wins).
        nll = torch.tensor([[1.0, 2.0, 3.0], [float("nan"), float("inf"), 5.0]])
        s = da.band_stats(nll)
        assert s["win_rate"] == [1.0, 0.0]
        assert s["oracle_ppl"] == pytest.approx(math.exp(2.0))
        assert s["oracle_gain"] == 0.0


class TestRobustStats:
    def test_a_few_runaways_own_the_mean_and_nothing_else(self):
        # 999 ordinary positions at 3 nats, one at five thousand.
        nll = torch.full((1000,), 3.0)
        nll[7] = 5000.0
        s = da.robust_stats(nll)
        assert s["ppl"] > 1000                      # the mean is the runaway
        assert s["median_ppl"] == pytest.approx(math.exp(3.0))
        assert s["capped_ppl"] == pytest.approx(math.exp((999 * 3.0 + 50.0) / 1000))
        assert s["runaway"] == pytest.approx(0.001)
        assert s["max_nll"] == pytest.approx(5000.0)

    def test_a_mean_past_float_range_has_no_perplexity(self):
        assert da.robust_stats(torch.tensor([1e6]))["ppl"] is None

    def test_an_ordinary_band_is_untouched(self):
        nll = torch.tensor([1.0, 2.0, 3.0, 40.0])
        s = da.robust_stats(nll)
        assert s["ppl"] == s["capped_ppl"] == pytest.approx(nll.mean().exp().item())
        assert s["runaway"] == 0.0

    def test_non_finite_positions_count_as_runaways(self):
        nll = torch.tensor([2.0, float("nan"), 3.0])
        s = da.robust_stats(nll)
        assert s["ppl"] == pytest.approx(math.exp(2.5))
        assert s["runaway"] == pytest.approx(1 / 3)
        assert s["capped_ppl"] == pytest.approx(math.exp((2.0 + 50.0 + 3.0) / 3))

    def test_all_non_finite(self):
        s = da.robust_stats(torch.tensor([float("nan")]))
        assert s["ppl"] is None and s["median_ppl"] is None
        assert s["runaway"] == 1.0


class TestOctavePairs:
    def test_every_octave_and_the_full_span(self):
        assert da.octave_pairs([8, 16, 32, 48, 64, 128]) == [
            (8, 16), (16, 32), (32, 64), (64, 128), (8, 128)]

    def test_two_bands_are_their_own_span(self):
        assert da.octave_pairs([8, 16]) == [(8, 16)]
        assert da.octave_pairs([8, 16, 32]) == [(8, 16), (16, 32), (8, 32)]


class TestGateStats:
    def _case(self):
        # 1,000 settled positions at 2 nats in both bands that did not grow;
        # 10 that run away at the deep band, cost 3 nats at the shallow one,
        # and grew e^5 since it.
        nll_s = torch.cat([torch.full((1000,), 2.0), torch.full((10,), 3.0)])
        nll_d = torch.cat([torch.full((1000,), 2.1), torch.full((10,), 1e6)])
        growth = torch.cat([torch.full((1000,), 0.05), torch.full((10,), 5.0)])
        return nll_s, nll_d, growth

    def test_a_gate_on_separated_growth_matches_the_oracle(self):
        nll_s, nll_d, growth = self._case()
        g = da.gate_stats(nll_s, nll_d, growth)
        assert g["hot"] == 10 and g["hot_share"] == pytest.approx(10 / 1010)
        assert g["shallow_at_hot"] == {"median_nll": 3.0, "mean_nll": 3.0, "share_hot": 0.0}
        assert g["gate"]["missed"] == 0 and g["gate"]["false_alarms"] == 0
        assert 0.05 < g["gate"]["threshold"] < 5.0
        expected = math.exp((1000 * 2.1 + 10 * 3.0) / 1010)
        assert g["oracle"]["capped_ppl"] == pytest.approx(expected)
        assert g["gate"]["gated"]["capped_ppl"] == pytest.approx(expected)
        assert g["oracle"]["runaway"] == g["gate"]["gated"]["runaway"] == 0.0
        assert g["deep"]["capped_ppl"] > g["oracle"]["capped_ppl"]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_the_threshold_search_runs_on_whatever_device_the_data_is_on(self):
        nll_s, nll_d, growth = self._case()
        g = da.gate_stats(nll_s.cuda(), nll_d.cuda(), growth.cuda())
        cpu = da.gate_stats(nll_s, nll_d, growth)
        assert g["gate"]["threshold"] == cpu["gate"]["threshold"]
        assert g["gate"]["gated"]["capped_ppl"] == pytest.approx(cpu["gate"]["gated"]["capped_ppl"])

    def test_without_runaways_there_is_nothing_to_gate(self):
        g = da.gate_stats(torch.full((50,), 2.0), torch.full((50,), 2.0), torch.zeros(50))
        assert g["hot"] == 0 and "gate" not in g and "oracle" not in g

    def test_overlapping_growth_costs_exactly_one_error(self):
        # A runaway that grew less than one ordinary position did: whichever
        # way the threshold goes, it is wrong about one of the two.
        nll_s = torch.tensor([2.0] * 100 + [3.0])
        nll_d = torch.tensor([2.0] * 100 + [1e6])
        growth = torch.tensor([0.0] * 100 + [4.9])
        growth[7] = 5.0                       # an ordinary position that grew more
        g = da.gate_stats(nll_s, nll_d, growth)
        assert g["gate"]["missed"] + g["gate"]["false_alarms"] == 1

    def test_first_seen_counts_no_step_before_the_shallow_band(self):
        # One ordinary, one hot position, five steps; the shallow band is step 2.
        nll_s, nll_d = torch.tensor([2.0, 3.0]), torch.tensor([2.0, 1e6])
        from_shallow = torch.tensor([[9.0, 9.0], [9.0, 9.0], [1.0, 1.0],
                                     [1.0, 5.0], [1.0, 9.0]])   # rows: steps 0..4
        g = da.gate_stats(nll_s, nll_d, torch.log(from_shallow[-1]), from_shallow, 2)
        # Halfway (in log) between the ordinary position's growth and the runaway's.
        assert g["gate"]["threshold"] == pytest.approx(math.log(9.0) / 2, abs=1e-4)
        assert g["first_seen"] == {"hot_share": 1.0, "hot_median_step": 3.0,
                                   "hot_min_step": 3.0, "ordinary_share": 0.0}


class TestGateReport:
    def _run(self, monkeypatch, device):
        # State norms are 1 + step everywhere, except column 3 of each window,
        # which doubles every step once past the shallow band (step 8) and
        # runs away at the deep band (step 16).
        def fake_norms(model, x, steps):
            out = (1.0 + torch.arange(steps + 1).float().view(-1, 1, 1)).expand(
                steps + 1, *x.shape).clone()
            for k in range(10, steps + 1):
                out[k, :, 3] = 1.0 + k * 2.0 ** (k - 8)
            return out

        def norms_on(model, x, steps):
            return fake_norms(model, x, steps).to(device)
        monkeypatch.setattr(da, "state_norms", norms_on)
        bands = [8, 16]
        ids = torch.arange(4 * 12 + 1)         # four windows of 12 tokens
        nll = torch.full((2, 4 * 12), 2.0)     # on the CPU, wherever the norms are
        nll[1, 3::12] = 1e6
        g = da.gate_report(None, nll, bands, ids, 12, batch_size=2)["8->16"]
        assert g["hot"] == 4
        assert g["gate"]["missed"] == 0 and g["gate"]["false_alarms"] == 0
        # Halfway in log between 17/9 (an ordinary cell, step 8 -> 16) and
        # 4097/9 (a runaway): measured from the shallow band, not from step 0.
        assert g["gate"]["threshold"] == pytest.approx(
            (math.log(17 / 9) + math.log(4097 / 9)) / 2, abs=1e-3)
        assert g["first_seen"]["hot_median_step"] == 13.0
        assert g["first_seen"]["ordinary_share"] == 0.0
        return g

    def test_growth_is_measured_from_the_shallow_bands_step(self, monkeypatch):
        self._run(monkeypatch, "cpu")

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_norms_on_a_gpu_with_the_losses_on_the_cpu(self, monkeypatch):
        gpu = self._run(monkeypatch, "cuda")
        monkeypatch.undo()
        assert gpu["gate"] == self._run(monkeypatch, "cpu")["gate"]


class TestStateNorms:
    def test_matches_the_trajectory(self):
        torch.manual_seed(0)
        m = NCA2D_LM(vocab_size=32, d_model=8, hidden=8, grid_width=8, n_steps=4).eval()
        x = torch.randint(0, 32, (2, 16))
        norms = da.state_norms(m, x, 5)
        assert norms.shape == (6, 2, 16) and norms.dtype == torch.float64
        assert torch.allclose(norms, da.state_trajectory(m, x, 5).norm(dim=-1))

    def test_a_hop_model_steps_through_its_own_step(self):
        from nca_lm.model_2d_attn import NCA2DAttn_LM
        torch.manual_seed(0)
        m = NCA2DAttn_LM(vocab_size=32, d_model=8, hidden=8, grid_width=8, n_steps=4).eval()
        x = torch.randint(0, 32, (2, 16))
        norms = da.state_norms(m, x, 3)
        assert norms.shape == (4, 2, 16)
        with torch.no_grad():
            states = m.emb(x)
            assert torch.allclose(norms[0], states.norm(dim=-1))
            for k in range(1, 4):
                states = m._step(states, None)
                assert torch.allclose(norms[k], states.norm(dim=-1))

    def test_rejects_things_that_are_not_fields(self):
        with pytest.raises(ValueError):
            da.state_norms(torch.nn.Identity(), torch.zeros(1, 1, dtype=torch.long), 1)


class TestNllByContext:
    def test_buckets_by_rows_of_context(self):
        width, L = 4, 16
        nll = (torch.arange(L).float() // width).repeat(2, 1)  # nll = row index
        out = da.nll_by_context(nll, width, edges=(0, 1, 2, 4))
        got = [(b["rows"], b["n"], b["nll"]) for b in out]
        assert got == [([0, 1], 8, 0.0), ([1, 2], 8, 1.0), ([2, 4], 16, 2.5)]

    def test_skips_empty_buckets(self):
        out = da.nll_by_context(torch.zeros(1, 8), 4, edges=(0, 2, 4))
        assert out == [{"rows": [0, 2], "n": 8, "nll": 0.0}]


class TestField2dHelpers:
    def _model(self):
        torch.manual_seed(3)
        m = NCA2D_LM(vocab_size=32, d_model=8, hidden=8, grid_width=8, n_steps=4)
        return m.eval()

    def test_trajectory_matches_settle_at_every_step(self):
        m = self._model()
        x = torch.randint(0, 32, (2, 16))
        traj = da.state_trajectory(m, x, 5)
        assert traj.shape == (6, 2, 16, 8) and traj.dtype == torch.float64
        params = tuple(p.double() for p in m.rule_params())
        s = m.emb(x).double()
        for k in range(1, 6):
            s = core_2d.step_field_2d(s, m.grid_width, params)
            assert torch.equal(traj[k], s)

    def test_trajectory_rejects_other_archs(self):
        x = torch.zeros(1, 1, dtype=torch.long)
        with pytest.raises(ValueError):
            da.state_trajectory(torch.nn.Identity(), x, 1)

    def test_chunked_nll_matches_forward(self):
        m = self._model()
        x = torch.randint(0, 32, (2, 16))
        y = torch.randint(0, 32, (2, 16))
        nll = da.chunked_nll(m, x, y, steps=3, chunk=5)  # ragged tail chunk
        ref = F.cross_entropy(m(x, steps=3).transpose(1, 2), y, reduction="none")
        assert torch.allclose(nll, ref, atol=1e-5)


class TestAnalyseDepths:
    def test_smoke_reports_every_section(self):
        torch.manual_seed(0)
        m = NCA2D_LM(vocab_size=32, d_model=8, hidden=8, grid_width=8, n_steps=4)
        ids = torch.randint(0, 32, (600,))
        r = da.analyse_depths(m, ids, bands=[2, 4], seq_len=32, long_seq_len=64,
                              long_windows=4, settle_steps=16, batch_size=4)
        assert r["bands"] == [2, 4]
        assert len(r["settling"]["norm"]) == 17
        assert set(r["settling"]["growth"]) == {"1-8", "8-16"}
        assert r["native"]["n_positions"] == 18 * 32
        assert len(r["native"]["bands"]["ppl"]) == 2
        assert set(r["native"]["by_context"]) == {"2", "4"}
        gate = r["native"]["gate"]["2->4"]            # the one octave; its own span
        assert gate["n"] == 18 * 32 and gate["hot"] <= gate["n"]
        lc = r["long_context"]
        assert lc["seq_len"] == 64 and lc["n_windows"] == 4
        assert lc["deep"]["from_col"] == 16
        assert len(lc["deep"]["ppl"]) == 2
        assert lc["gate"]["2->4"]["n"] == 4 * 64


class TestClean:
    def test_non_finite_becomes_none_and_structure_survives(self):
        out = da._clean({"a": float("nan"), "b": [1.0, float("inf")],
                         "c": "x", "d": 3, "e": True, "f": None})
        assert out == {"a": None, "b": [1.0, None], "c": "x", "d": 3,
                       "e": True, "f": None}


class TestValSlice:
    def test_reads_exact_tail(self, tmp_path):
        p = tmp_path / "c.txt"
        p.write_text("abcdefghij", encoding="utf-8")
        assert load_val_slice(str(p), 4) == "ghij"
        assert load_val_slice(str(p), 100) == "abcdefghij"
