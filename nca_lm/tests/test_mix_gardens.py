"""Several gardens under one directory of shard links (tiny arrays stand in)."""

import json
import os

import numpy as np
import pytest

from nca_lm import mix_gardens as mg


def garden(root, name, train_tokens, holdout_tokens=()):
    g = root / name
    g.mkdir()
    for i, n in enumerate(train_tokens):
        np.save(g / f"shard_{i:05d}.npy", np.arange(n, dtype=np.int32))
    if holdout_tokens:
        (g / "holdout").mkdir()
        for i, n in enumerate(holdout_tokens):
            np.save(g / "holdout" / f"shard_{i:05d}.npy", np.arange(n, dtype=np.int32))
    return str(g)


def test_parse_garden():
    assert mg.parse_garden("/a/b:60") == ("/a/b", 60)
    assert mg.parse_garden("/a/b") == ("/a/b", None)


def test_links_every_garden_under_one_running_index(tmp_path):
    a = garden(tmp_path, "a", [10, 20], [7])
    b = garden(tmp_path, "b", [30, 40, 50], [3, 4])
    out = tmp_path / "mix"
    mix = mg.link_garden(str(out), [(a, None), (b, 2)], log=lambda *_: None)

    links = sorted(n for n in os.listdir(out) if n.endswith(".npy"))
    assert links == [f"shard_{i:05d}.npy" for i in range(4)]
    assert os.readlink(out / "shard_00002.npy") == os.path.join(b, "shard_00000.npy")
    assert os.readlink(out / "shard_00003.npy") == os.path.join(b, "shard_00001.npy")
    assert sorted(os.listdir(out / "holdout")) == [f"shard_{i:05d}.npy" for i in range(3)]
    assert mix["train"] == {"shards": 4, "tokens": 100}        # b capped at two shards
    assert mix["holdout"] == {"shards": 3, "tokens": 14}
    assert mix["gardens"][1]["train_shards"] == [2, 4]
    assert json.loads((out / "mix.json").read_text()) == mix
    # A reader sees the data through the links.
    assert np.load(out / "shard_00002.npy").shape == (30,)


def test_a_rerun_replaces_its_own_links_and_nothing_else(tmp_path):
    a = garden(tmp_path, "a", [10])
    b = garden(tmp_path, "b", [30])
    out = tmp_path / "mix"
    mg.link_garden(str(out), [(a, None)], log=lambda *_: None)
    mg.link_garden(str(out), [(b, None)], log=lambda *_: None)
    assert [n for n in os.listdir(out) if n.endswith(".npy")] == ["shard_00000.npy"]
    assert os.readlink(out / "shard_00000.npy") == os.path.join(b, "shard_00000.npy")

    (out / "shard_00001.npy").write_bytes(b"not a link")
    with pytest.raises(SystemExit):
        mg.link_garden(str(out), [(a, None)], log=lambda *_: None)


def test_a_garden_without_shards_stops(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        mg.link_garden(str(tmp_path / "mix"), [(str(tmp_path / "empty"), None)],
                       log=lambda *_: None)
