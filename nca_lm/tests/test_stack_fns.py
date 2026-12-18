"""The Stack v1 function set -> harvest (offline: a tiny parquet stands in)."""

import json

import pytest

from nca_lm import stack_fns as sf
from nca_lm.code_garden import split_sources

FN = 'def add(a, b):\n    """Return the sum."""\n    return a + b\n'


def tiny_parquet(tmp_path, functions, name="train-00000-of-00001.parquet"):
    pyarrow = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    (tmp_path / "data").mkdir(exist_ok=True)
    path = tmp_path / "data" / name
    pq.write_table(pyarrow.table({"id": list(range(len(functions))),
                                  "content": functions}), path)
    return str(path)


class TestKeep:
    def test_a_top_level_function_of_reasonable_length(self):
        assert sf.keep(FN)
        assert sf.keep(FN.replace("def add", "async def add"))

    def test_methods_and_stubs_and_overlong_sources_are_dropped(self):
        assert not sf.keep("    " + FN)                  # a method
        assert not sf.keep("def f():\n    pass\n")       # under MIN_CHARS
        assert not sf.keep("def f():\n    return '" + "x" * sf.MAX_CHARS + "'\n")
        assert not sf.keep("class A:\n    pass\n")


class TestPackageText:
    def test_functions_become_files_the_garden_can_split(self):
        other = FN.replace("add", "mul").replace("sum", "product")
        text = sf.package_text([(7, FN), (8, other)])
        sources = split_sources(text)
        assert [name for name, _ in sources] == ["fn00000007.py", "fn00000008.py"]
        assert sources[0][1] == FN.rstrip("\n")


class TestWriteHarvest:
    def test_groups_functions_into_packages_and_writes_a_manifest(self, tmp_path):
        long = "def big():\n    return '" + "x" * sf.MAX_CHARS + "'\n"
        functions = [FN.replace("add", f"f{i}") for i in range(5)] + [long, "def t():\n    pass\n"]
        path = tiny_parquet(tmp_path, functions)
        out = tmp_path / "harvest"
        stats = sf.write_harvest([path], str(out), group=2)

        assert stats["seen"] == 7 and stats["kept"] == 5 and stats["written"] == 5
        assert stats["too_long"] == 1 and stats["skipped"] == 1
        assert stats["packages"] == 3
        assert stats["chars"] == sum(len(f) for f in functions[:5])
        rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
        assert [r["rank"] for r in rows] == [0, 1, 2]
        assert [r["n_files"] for r in rows] == [2, 2, 1]
        assert all(r["status"] == "accepted" and (out / "src" / r["file"]).exists() for r in rows)

    def test_a_rerun_continues_after_the_written_packages_without_repeating(self, tmp_path):
        first = tiny_parquet(tmp_path, [FN.replace("add", f"a{i}") for i in range(3)], "train-00000-of-00002.parquet")
        second = tiny_parquet(tmp_path, [FN.replace("add", f"b{i}") for i in range(3)], "train-00001-of-00002.parquet")
        out = tmp_path / "harvest"
        sf.write_harvest([first, second], str(out), group=2, max_packages=1)
        stats = sf.write_harvest([first, second], str(out), group=2)
        assert stats["packages_before"] == 1 and stats["packages"] == 2
        rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
        assert [r["rank"] for r in rows] == [0, 1, 2]
        assert [r["n_files"] for r in rows] == [2, 2, 2]   # an early stop leaves no stub
        # Every function on disk exactly once.
        names = [name for r in rows for name, _ in split_sources((out / "src" / r["file"]).read_text())]
        assert len(names) == len(set(names)) == 6


def test_download_reads_the_parquet_files_of_a_cached_snapshot(tmp_path, monkeypatch):
    (tmp_path / "snapshots" / "abc" / "data").mkdir(parents=True)
    (tmp_path / "snapshots" / "abc" / "data" / "train-00000-of-00001.parquet").write_bytes(b"")
    seen = {}

    def fake_snapshot(repo, repo_type, cache_dir, allow_patterns):
        seen.update(repo=repo, repo_type=repo_type, patterns=allow_patterns)
        return str(tmp_path / "snapshots" / "abc")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    paths = sf.download(str(tmp_path / "cache"))
    assert seen == {"repo": sf.REPO, "repo_type": "dataset", "patterns": ["data/*.parquet"]}
    assert len(paths) == 1 and paths[0].endswith("train-00000-of-00001.parquet")
