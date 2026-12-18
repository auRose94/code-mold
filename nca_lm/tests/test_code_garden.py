import json
import string

import numpy as np
import pytest

from nca_lm import code_garden as cg
from nca_lm.data import train_tokenizer

SRC_A = "import os\n\n\ndef load(path):\n    \"\"\"Load a config.\"\"\"\n    return open(path).read()\n\n\n# ---- helpers ----\ndef helper():\n    return 1\n"
SRC_B = "def add(a, b):\n    \"\"\"Return the sum.\"\"\"\n    return a + b\n"
SRC_DUP = "VENDORED = 1\n"


def make_src(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "00000_alpha.txt").write_text(
        f"# ---- alpha-1.0/alpha/core.py\n{SRC_A}\n\n# ---- alpha-1.0/alpha/util.py\n{SRC_B}\n\n"
        f"# ---- alpha-1.0/alpha/vendor.py\n{SRC_DUP}\n")
    (src / "00001_beta.txt").write_text(
        f"# ---- beta-2.0/beta/main.py\n{SRC_B.upper()}\n\n# ---- beta-2.0/beta/vendor.py\n{SRC_DUP}\n")
    rows = [{"rank": 0, "project": "alpha", "status": "accepted", "file": "00000_alpha.txt", "n_files": 3},
            {"rank": 1, "project": "beta", "status": "accepted", "file": "00001_beta.txt", "n_files": 2},
            {"rank": 2, "project": "gamma", "status": "rejected", "reason": "copyleft (LICENSE file)"},
            {"rank": 3, "project": "delta", "status": "accepted", "file": "00003_delta.txt", "n_files": 0}]
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def tokens_to_text(tok, out_dir, split):
    import glob
    # Train shards sit at the garden root; the holdout has its own folder,
    # so the trainer's glob of the root never sees a holdout shard.
    base = out_dir if split == "train" else out_dir / split
    shards = sorted(glob.glob(str(base / "shard_*.npy")))
    ids = np.concatenate([np.load(p) for p in shards]) if shards else np.array([], dtype=np.int32)
    eos = tok.token_to_id("<|eos|>")
    # The byte-level pre-tokenizer adds a prefix space, so a decoded
    # document starts with one artifact space.
    return [tok.decode([int(i) for i in doc]).lstrip(" ")
            for doc in split_docs(ids.tolist(), eos)]


def split_docs(ids, eos):
    docs, cur = [], []
    for i in ids:
        if i == eos:
            docs.append(cur)
            cur = []
        else:
            cur.append(i)
    assert not cur, "every document must be closed by <|eos|>"
    return docs


class TestSplitSources:
    def test_banner_comments_are_code_not_headers(self):
        sources = cg.split_sources("# ---- a/core.py\n" + SRC_A)
        assert len(sources) == 1 and sources[0][0] == "a/core.py"
        assert "# ---- helpers ----" in sources[0][1]          # kept as code
        assert sources[0][1].count("\n\n\n") >= 1              # blank lines intact

    def test_files_in_order_without_joining_blank_lines(self):
        text = f"# ---- a/core.py\n{SRC_A}\n\n# ---- a/util.py\n{SRC_B}"
        names = [n for n, _ in cg.split_sources(text)]
        assert names == ["a/core.py", "a/util.py"]


class TestTaskDocuments:
    def test_docstring_becomes_a_task_pair_in_the_prompt_format(self):
        docs = cg.task_documents(SRC_B)
        # The summariser drops the trailing period; the format is the
        # agent's prompt format, so a task pair reads exactly like a probe.
        assert docs == ["# Task: Return the sum\n# Solution:\n" + SRC_B.rstrip("\n")]

    def test_unparseable_source_yields_nothing(self):
        assert cg.task_documents("def broken(:\n  pass") == []


class TestShardWriter:
    def test_fixed_size_shards_and_a_tail(self, tmp_path):
        w = cg.ShardWriter(str(tmp_path), 5)
        w.add([1, 2, 3])
        w.add([4, 5, 6, 7])
        w.add([8])
        w.close()
        shards = sorted(p.name for p in tmp_path.glob("shard_*.npy"))
        assert shards == ["shard_00000.npy", "shard_00001.npy"]
        assert np.load(tmp_path / "shard_00000.npy").tolist() == [1, 2, 3, 4, 5]
        assert np.load(tmp_path / "shard_00001.npy").tolist() == [6, 7, 8]
        assert w.total == 8 and w.n_shards == 2


class TestBuildGarden:
    def test_documents_holdout_and_dedupe(self, tmp_path, monkeypatch):
        make_src(tmp_path)
        # Every character of the test text must occur in the training
        # sample, or a byte-level BPE maps it to <|unk|> and loses it.
        tok = train_tokenizer(string.printable + SRC_A + SRC_B + SRC_DUP, vocab_size=400)
        monkeypatch.setattr(cg, "holdout_set", lambda sizes, f=0.0, s=0, cap=0: {"beta"})
        out = tmp_path / "garden"
        stats = cg.build_garden(str(tmp_path), tok, str(out), shard_tokens=64)

        assert stats["packages"] == 2 and stats["files"] == 4
        assert stats["task_pairs"] == 2            # load() and add()
        assert stats["duplicate_docs"] == 1        # vendored file seen in both packages
        assert json.loads((out / "garden.json").read_text())["files"] == 4

        train = tokens_to_text(tok, out, "train")
        hold = tokens_to_text(tok, out, "holdout")
        assert len(train) == 5                      # 3 files + 2 task pairs
        assert len(hold) == 1 and hold[0].startswith("DEF ADD")   # beta only
        assert any(t.startswith("# Task: Load a config") for t in train)
        assert any(t.startswith("# Task: Return the sum") for t in train)
        # Code is intact inside the tokens: blank lines and repetition survive.
        assert any("import os" in t and "def helper():\n    return 1" in t for t in train)

    def test_requires_an_eos_token(self, tmp_path):
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        with pytest.raises(ValueError):
            cg.build_garden(str(make_src(tmp_path)), Tokenizer(BPE()), str(tmp_path / "g"))


class TestTrainBpe:
    def test_trains_on_a_capped_sample_and_saves_a_usable_tokenizer(self, tmp_path):
        from tokenizers import Tokenizer
        make_src(tmp_path)
        path = tmp_path / "tok.json"
        tok = cg.train_bpe(str(tmp_path), vocab_size=300, max_chars=300, path=str(path))
        assert tok.get_vocab_size() > 260                 # every byte covered
        assert tok.token_to_id("<|eos|>") is not None
        again = Tokenizer.from_file(str(path))
        assert again.encode("import os").ids == tok.encode("import os").ids
