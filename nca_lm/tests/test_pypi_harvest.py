import io
import json
import tarfile
import zipfile

import pytest

from nca_lm import pypi_harvest as ph

MIT_TEXT = "MIT License\n\nCopyright (c) 2020 Someone\nAll rights reserved.\n\n" \
           "Permission is hereby granted, free of charge, to any person obtaining a copy"
GPL_TEXT = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007"


class TestLicenseVerdict:
    def test_classifier_and_expression_are_trusted(self):
        assert ph.license_verdict(None, None, ["License :: OSI Approved :: MIT License"]) == \
            ("MIT", "expression/classifier")
        assert ph.license_verdict(None, "Apache-2.0", [])[0] == "Apache-2.0"

    def test_license_field_spdx(self):
        assert ph.license_verdict("BSD-3-Clause", None, [])[0] == "BSD"
        assert ph.license_verdict("Python Software Foundation License", None, [])[0] == "PSF"

    def test_empty_metadata_falls_through_to_the_license_file(self):
        # 14 of the top 20 PyPI projects have an empty license field.
        assert ph.license_verdict("", None, [], license_file=MIT_TEXT) == ("MIT", "LICENSE file")

    def test_copyleft_is_vetoed_at_every_stage(self):
        assert ph.license_verdict(None, None, ["License :: OSI Approved :: "
                                               "GNU General Public License v3 (GPLv3)"])[0] is None
        assert ph.license_verdict("GPL-3.0-or-later", None, [])[0] is None
        assert ph.license_verdict("LGPLv3", None, [])[0] is None
        assert ph.license_verdict(None, None, [], license_file=GPL_TEXT)[0] is None

    def test_all_rights_reserved_alone_is_not_proprietary(self):
        label, _ = ph.license_verdict(None, None, [], license_file=MIT_TEXT)
        assert label == "MIT"

    def test_unknown_is_rejected(self):
        assert ph.license_verdict(None, None, []) == (None, "no licence information")
        assert ph.license_verdict("Proprietary. All rights reserved.", None, [])[0] is None


class TestKeepPath:
    @pytest.mark.parametrize("path,expected", [
        ("pkg/core.py", True), ("pkg/sub/model.py", True),
        ("pkg-1.0/tests/test_core.py", False), ("pkg/test_foo.py", False),
        ("pkg/foo_test.py", False), ("pkg/conftest.py", False), ("pkg/setup.py", False),
        ("pkg/docs/conf.py", False), ("pkg/benchmarks/run.py", False),
        ("pkg/__pycache__/x.py", False), ("pkg/types.pyi", False), ("pkg/README.md", False),
    ])
    def test_filter(self, path, expected):
        assert ph.keep_path(path) == expected


def zip_bytes(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


def tar_bytes(files: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


ARCHIVE = {"pkg-1.0/LICENSE": MIT_TEXT, "pkg-1.0/pkg/core.py": "import os\n\n\ndef f():\n    return os\n",
           "pkg-1.0/pkg/tests/test_core.py": "def test_f():\n    pass\n",
           "pkg-1.0/pkg/setup.py": "x = 1\n"}


class TestPythonSources:
    def test_reads_zip_and_tar_identically_and_skips_tests(self):
        for data, name in ((zip_bytes(ARCHIVE), "pkg-1.0-py3-none-any.whl"),
                           (tar_bytes(ARCHIVE), "pkg-1.0.tar.gz")):
            srcs = ph.python_sources(data, name)
            assert [n for n, _ in srcs] == ["pkg-1.0/pkg/core.py"]
            # Blank lines and repeated lines survive: no line dedup here.
            assert srcs[0][1] == ARCHIVE["pkg-1.0/pkg/core.py"]

    def test_corrupt_or_foreign_archive_is_a_skip_not_a_crash(self):
        assert ph.python_sources(b"not an archive", "pkg.tar.gz") == []
        assert ph.python_sources(b"MZ", "pkg.exe") == []

    def test_license_file_is_found_in_both_formats(self):
        assert ph.license_file_text(zip_bytes(ARCHIVE), "pkg.whl").startswith("MIT License")
        assert ph.license_file_text(tar_bytes(ARCHIVE), "pkg.tar.gz").startswith("MIT License")
        assert ph.license_file_text(zip_bytes({"a.py": "x=1\n"}), "pkg.whl") is None


class TestPickFile:
    def test_prefers_sdist_then_pure_wheel_then_smallest_wheel(self):
        urls = [
            {"packagetype": "bdist_wheel", "filename": "p-cp312.whl", "size": 50, "url": "w1"},
            {"packagetype": "bdist_wheel", "filename": "p-py3-none-any.whl", "size": 40, "url": "w2"},
            {"packagetype": "sdist", "filename": "p.tar.gz", "size": 30, "url": "s"},
        ]
        assert ph.pick_file(urls)[0]["url"] == "s"
        assert ph.pick_file(urls[:2])[0]["url"] == "w2"
        assert ph.pick_file([urls[0], {**urls[1], "filename": "p-cp39.whl"}])[0]["url"] == "w2"
        assert ph.pick_file([{**urls[2], "size": 10**9}]) == (None, "no usable release file")


class TestHoldout:
    def test_is_deterministic_and_package_level(self):
        a = ph.split_holdout("requests")
        assert a == ph.split_holdout("requests")
        rate = sum(ph.split_holdout(f"pkg{i}") for i in range(2000)) / 2000
        assert 0.01 < rate < 0.03
        assert ph.split_holdout("requests", fraction=1.0) and not ph.split_holdout("requests", fraction=0.0)


class TestHarvestOffline:
    def test_restart_skips_settled_projects_but_retries_errors(self, tmp_path, monkeypatch):
        cache = tmp_path / "cache"
        (cache / "src").mkdir(parents=True)
        with open(cache / "manifest.jsonl", "w") as f:
            f.write(json.dumps({"rank": 0, "project": "done-pkg", "status": "rejected",
                                "reason": "no licence information"}) + "\n")
            f.write(json.dumps({"rank": 1, "project": "err-pkg", "status": "error",
                                "reason": "download failed"}) + "\n")
        ranking = json.dumps({"rows": [{"project": "done-pkg"}, {"project": "err-pkg"},
                                       {"project": "new-pkg"}]}).encode()
        sdist = tar_bytes(ARCHIVE)

        def fake_get(url, throttle=0.6, timeout=60.0, max_retries=2):
            if url == ph.RANKING_URL:
                return ranking
            if url.endswith("err-pkg/json") or url.endswith("new-pkg/json"):
                return json.dumps({"info": {"version": "1.0", "license": "", "classifiers": []},
                                   "urls": [{"packagetype": "sdist", "filename": "p.tar.gz",
                                             "size": len(sdist), "url": "https://x/p.tar.gz"}]}).encode()
            if url == "https://x/p.tar.gz":
                return sdist
            return None

        monkeypatch.setattr(ph, "get", fake_get)
        stats = ph.harvest(3, str(cache), verbose=False)
        lines = [json.loads(l) for l in open(cache / "manifest.jsonl")]
        assert [l["project"] for l in lines] == ["done-pkg", "err-pkg", "err-pkg", "new-pkg"]
        assert lines[-1]["status"] == "accepted" and lines[-1]["license"] == "MIT"
        assert lines[-1]["n_files"] == 1
        assert (cache / "src" / "00002_new-pkg.txt").read_text().count("import os") == 1
        assert stats["accepted"] == 2 and stats["files"] == 2
