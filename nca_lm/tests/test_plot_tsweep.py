import json

import plot_tsweep


def test_curve_sorts_and_separates_diverged():
    ts = {"32": {"ppl": None, "diverged": True}, "8": {"ppl": 16.17},
          "16": {"ppl": 15.83}, "30": {"ppl": None, "diverged": True}}
    xs, ys, div = plot_tsweep.curve(ts)
    assert xs == [8, 16]
    assert ys == [16.17, 15.83]
    assert div == [30, 32]


def test_curve_skips_nothing_but_marks_missing_ppl_unusable():
    xs, ys, div = plot_tsweep.curve({"4": {"ppl": 565.0}, "6": {"ppl": None}})
    assert (xs, ys, div) == ([4], [565.0], [6])


def test_runaway_perplexity_becomes_a_cliff_marker():
    ts = {"88": {"ppl": 84.08}, "96": {"ppl": 4.2e9}, "104": {"ppl": 2e52}}
    xs, ys, div = plot_tsweep.curve(ts)
    assert (xs, ys, div) == ([88], [84.08], [96, 104])
    # The ceiling is a parameter: raise it and the cliff is a curve again.
    assert plot_tsweep.curve(ts, runaway=1e10) == ([88, 96], [84.08, 4.2e9], [104])


def test_load_rows_merges_files_in_order(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"m": {"8": {"ppl": 2.0}, "16": {"ppl": 1.0}}}))
    (tmp_path / "b.json").write_text(json.dumps({"m": {"16": {"ppl": 1.5}, "32": {"ppl": 1.2}}}))
    (tmp_path / "c.json").write_text(json.dumps({"other": {"8": {"ppl": 9.0}}}))
    rows = plot_tsweep.load_rows(["a.json", "b.json", "missing.json"], base=str(tmp_path))
    assert rows == {"m": {"8": {"ppl": 2.0}, "16": {"ppl": 1.5}, "32": {"ppl": 1.2}}}
    assert "other" not in rows
