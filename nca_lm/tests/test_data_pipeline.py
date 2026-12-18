"""Tests for the data pipeline: streaming tokenizer, shards, datasets."""

import numpy as np
import pytest

from nca_lm.data_pipeline import ShardDataset, tokenize_books_to_shards


class DummyTok:
    """1 token per whitespace-separated word — deterministic and simple."""

    def encode(self, text):
        class R:
            pass
        r = R()
        r.ids = list(range(1000, 1000 + len(text.split())))
        return r


@pytest.fixture
def garden(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    out = tmp_path / "garden"
    (cache / "1.txt").write_text("alpha beta\ngamma delta epsilon")   # 5 words
    (cache / "2.txt").write_text("one two three")                     # 3 words
    (cache / "3.txt").write_text("tiny")                              # 1 word
    return cache, out


class TestTokenizeBooksToShards:
    def test_tokens_written_and_counted(self, garden):
        cache, out = garden
        total, books = tokenize_books_to_shards(str(cache), DummyTok(), 4,
                                                str(out), min_chars=0)
        assert books == 3
        assert total == 9  # 5 + 3 + 1
        shards = sorted(out.glob("shard_*.npy"))
        assert sum(len(np.load(s)) for s in shards) == 9

    def test_restart_safe_done_list(self, garden):
        cache, out = garden
        # First pass consumes all three books.
        tokenize_books_to_shards(str(cache), DummyTok(), 4, str(out),
                                 min_chars=0)
        shards_before = sorted(p.name for p in out.glob("shard_*.npy"))
        # Second pass must skip everything (done.txt) and add no shards.
        total, books = tokenize_books_to_shards(str(cache), DummyTok(), 4,
                                                str(out), min_chars=0)
        assert total == 0 and books == 0
        assert sorted(p.name for p in out.glob("shard_*.npy")) == shards_before

    def test_min_chars_filters_stubs_by_default(self, garden):
        cache, out = garden
        total, books = tokenize_books_to_shards(str(cache), DummyTok(), 100,
                                                str(out))  # default min 1000
        assert total == 0 and books == 0  # all fixture books are stubs

    def test_dedup_with_shared_seen(self, garden):
        cache, out = garden
        seen = set()
        tokenize_books_to_shards(str(cache), DummyTok(), 100, str(out),
                                 seen=seen, min_chars=0)
        # A new book whose words were all seen already contributes nothing.
        (cache / "4.txt").write_text("alpha beta")
        total, _ = tokenize_books_to_shards(str(cache), DummyTok(), 100,
                                            str(out), seen=seen, min_chars=0)
        assert total == 0


class TestShardDataset:
    def _make(self, out, shard_contents):
        for i, tokens in enumerate(shard_contents):
            np.save(out / f"shard_{i:05d}.npy", np.array(tokens, dtype=np.int32))

    def test_windows_within_shard(self, tmp_path):
        # 10 tokens, seq 4: windows at offsets 0 and 4 (each needs 5 tokens).
        self._make(tmp_path, [list(range(10))])
        ds = ShardDataset([str(tmp_path / "shard_00000.npy")], seq_len=4)
        assert len(ds) == 2
        x, y = ds[0]
        assert x.tolist() == [0, 1, 2, 3]
        assert y.tolist() == [1, 2, 3, 4]
        x, y = ds[1]
        assert x.tolist() == [4, 5, 6, 7]
        assert y.tolist() == [5, 6, 7, 8]

    def test_multiple_shards_indexed_globally(self, tmp_path):
        self._make(tmp_path, [[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]])
        ds = ShardDataset([str(tmp_path / "shard_00000.npy"),
                           str(tmp_path / "shard_00001.npy")], seq_len=4)
        assert len(ds) == 2
        assert ds[1][0].tolist() == [10, 11, 12, 13]

    def test_shard_needs_seq_len_plus_one_tokens(self, tmp_path):
        # Exactly seq_len tokens = zero windows (no target token available).
        self._make(tmp_path, [[0, 1, 2, 3], [10, 11, 12, 13]])
        ds = ShardDataset([str(tmp_path / "shard_00000.npy"),
                           str(tmp_path / "shard_00001.npy")], seq_len=4)
        assert len(ds) == 0

    def test_short_tail_shard_yields_no_windows(self, tmp_path):
        self._make(tmp_path, [[0, 1, 2, 3, 4], [9, 9]])  # tail too short
        ds = ShardDataset([str(tmp_path / "shard_00000.npy"),
                           str(tmp_path / "shard_00001.npy")], seq_len=4)
        assert len(ds) == 1
