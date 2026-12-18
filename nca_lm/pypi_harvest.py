"""PyPI harvest: a code-dominant garden from real, permissively licensed packages.

Ranking: the top-pypi-packages 30-day download table (public, no account).
Per project: the PyPI JSON API names the newest release; prefer its sdist,
else a wheel; read the ``.py`` sources straight out of the archive IN
MEMORY (never written under an archive-chosen path, never executed); filter;
write one text file per package plus a manifest line.

Deliberately NOT line-deduplicated. Dropping every repeated line guts code:
each later file loses its imports, blank lines and closing brackets, and
prose loses its paragraph breaks (that is what happened to the first
garden). Documents are deduplicated whole, by content hash.

    python3 -m nca_lm.pypi_harvest --top 4000 --cache-dir ~/nca-pypi-src
"""

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

from nca_lm.code_data import MAX_FILE_LINES
from nca_lm.data_pipeline import backoff_delay

RANKING_URL = ("https://hugovk.dev/top-pypi-packages/"
               "top-pypi-packages-30-days.min.json")
PYPI_JSON = "https://pypi.org/pypi/{project}/json"
HEADERS = {"User-Agent": "code-mold-research/0.1 (github.com/auRose94/code-mold)"}

# (label, regex) — a copyleft match vetoes; otherwise the first match wins.
COPYLEFT = re.compile(r"gnu (?:affero |lesser |library )?general public license"
                      r"|\bAG?PL-?[23]\b|\bL?GPL\b|affero", re.I)
PERMISSIVE = (
    ("Apache-2.0", re.compile(r"apache (?:license|\(?r?\)?\s*)?(?:2\.0|version 2)"
                              r"|apache-2\.0|\bApache Software License\b", re.I)),
    ("MIT", re.compile(r"\bMIT\b|Permission is hereby granted, free of charge", re.I)),
    ("BSD", re.compile(r"\bBSD\b|Berkeley Software Design|Regents of the University", re.I)),
    ("PSF", re.compile(r"Python Software Foundation|PYTHON SOFTWARE FOUNDATION LICENSE", re.I)),
    ("MPL-2.0", re.compile(r"Mozilla Public License.{0,40}2\.0|MPL-2\.0", re.I)),
    ("ISC", re.compile(r"\bISC\b|ISC License", re.I)),
    ("Unlicense", re.compile(r"\bthe unlicense\b|\bunlicense\b|spdx-license-identifier: unlicense", re.I)),
    ("CC0", re.compile(r"\bCC0\b|Creative Commons Zero", re.I)),
    ("Zlib", re.compile(r"zlib license|spdx-license-identifier: zlib", re.I)),
)
UNKNOWN_MARKERS = re.compile(
    r"proprietary|\bunlicensed\b|commercial license|source[- ]available", re.I)
SKIP_DIRS = {"test", "tests", "testing", "selftest", "selftests", "benchmarks",
             "benchmark", "bench", "doc", "docs", "build", "dist", "__pycache__"}
SKIP_FILES = {"setup.py", "conftest.py", "versioneer.py", "noxfile.py"}


def license_verdict(license_text: str | None, license_expression: str | None,
                    classifiers: list[str] | None,
                    license_file: str | None = None) -> tuple[str | None, str]:
    """(label, reason). label is a permissive licence family, or None.

    Order of evidence: SPDX expression and trove classifiers, then the free
    license string, then the LICENSE file shipped in the archive. A copyleft
    match vetoes at every stage. "All rights reserved" alone is not a veto:
    it appears inside the MIT text itself.
    """
    declared = " ".join(filter(None, [license_expression or "",
                                     " ".join(c for c in classifiers or []
                                              if "license" in c.lower())]))
    for stage, text in (("expression/classifier", declared),
                        ("license field", license_text or ""),
                        ("LICENSE file", license_file or "")):
        if not text:
            continue
        if COPYLEFT.search(text):
            return None, f"copyleft ({stage})"
        if stage != "expression/classifier" and UNKNOWN_MARKERS.search(text):
            return None, f"proprietary or unclear ({stage})"
        for label, rx in PERMISSIVE:
            if rx.search(text):
                return label, stage
    return None, "no licence information"


def keep_path(path: str) -> bool:
    """A .py source worth learning from: not tests, docs, stubs or packaging."""
    parts = re.split(r"[\\/]+", path)
    base = parts[-1].lower()
    if not base.endswith(".py") or base in SKIP_FILES:
        return False
    if any(p.lower() in SKIP_DIRS for p in parts[:-1]):
        return False
    return not (base.startswith("test_") or base.endswith("_test.py"))


def pick_file(urls: list[dict], max_mb: float = 80.0) -> tuple[dict | None, str]:
    """(release file, kind). Sdist is the true source; else the smallest wheel."""
    ok = [u for u in urls if u.get("size", 0) <= max_mb * 1e6 and u.get("url")]
    for kind in ("sdist", "bdist_wheel"):
        for tag in ("py3-none-any", "py2.py3-none-any", None):
            cands = [u for u in ok if u.get("packagetype") == kind
                     and (tag is None or tag in u.get("filename", ""))]
            if cands:
                return min(cands, key=lambda u: u["size"]), kind
    return None, "no usable release file"


def python_sources(data: bytes, filename: str,
                   max_total_chars: int = 60_000_000) -> list[tuple[str, str]]:
    """(archive path, text) for every kept .py member, read in memory."""
    def open_archive():
        if filename.endswith((".whl", ".zip", ".egg")):
            z = zipfile.ZipFile(io.BytesIO(data))
            return [(i.filename, i.file_size) for i in z.infolist()
                    if not i.is_dir()], z.read
        if ".tar" in filename.lower() or filename.endswith(".tgz"):
            t = tarfile.open(fileobj=io.BytesIO(data), mode="r:*")
            return [(m.name, m.size) for m in t.getmembers() if m.isreg()], \
                lambda name: t.extractfile(name).read()
        return [], None

    try:
        members, read = open_archive()
    except Exception:  # noqa: BLE001 — a corrupt archive is a skip, not a crash
        return []
    if read is None:
        return []
    out, total = [], 0
    for name, size in members:
        if not keep_path(name) or total + size > max_total_chars:
            continue
        try:
            text = read(name).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            continue
        if len(text.splitlines()) > MAX_FILE_LINES:
            continue
        out.append((name, text))
        total += size
    return out


def license_file_text(data: bytes, filename: str) -> str | None:
    """First 4 KB of a top-level LICEN[CS]E/COPYING file, if the archive has one."""
    def open_archive():
        if filename.endswith((".whl", ".zip", ".egg")):
            z = zipfile.ZipFile(io.BytesIO(data))
            return [i.filename for i in z.infolist()], z.read
        t = tarfile.open(fileobj=io.BytesIO(data), mode="r:*")
        return [m.name for m in t.getmembers() if m.isreg()], \
            lambda name: t.extractfile(name).read()
    try:
        names, read = open_archive()
    except Exception:  # noqa: BLE001
        return None
    rx = re.compile(r"(?:^|/)(?:licen[cs]e|copying|copyright)[^/]*$", re.I)
    tops = [n for n in names if rx.search(n) and n.count("/") <= 1]
    if not tops:
        return None
    try:
        return read(sorted(tops, key=len)[0])[:4096].decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return None


def split_holdout(project: str, fraction: float = 0.02, seed: int = 0) -> bool:
    """Deterministic package-level holdout, so no package straddles the split."""
    h = hashlib.sha256(f"{seed}:{project}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < fraction


def _weighted_key(project: str, chars: int, seed: int) -> float:
    """Efraimidis-Spirakis: the k largest of u^(1/w) are a weighted sample.

    ``u`` comes from the project's hash, so the draw is deterministic. The
    key is returned as ``log(u) / w``, which ranks identically to ``u^(1/w)``
    and does not underflow for large weights.
    """
    h = hashlib.sha256(f"{seed}:{project}".encode()).digest()
    u = (int.from_bytes(h, "big") + 0.5) / 2**256
    return math.log(u) / chars


def holdout_set(sizes: dict[str, int], fraction: float = 0.02, seed: int = 0,
                cap: int = 1_500_000) -> set[str]:
    """Projects to hold out whole: about ``fraction`` of all characters.

    Package sizes are heavy-tailed, and a plain per-package hash draws by
    count: it put ``transformers`` (52M chars) into a "2%" holdout that it
    then made up 72% of. Packages above ``cap`` stay in training; among the
    rest each is drawn with probability proportional to its size, so the
    holdout mirrors the candidates and no package can dominate it.
    """
    cands = {p: c for p, c in sizes.items() if 0 < c <= cap}
    if not cands or fraction <= 0:
        return set()
    s, squares = sum(cands.values()), sum(c * c for c in cands.values())
    # k weighted draws hold about k * squares / s characters in expectation.
    target = fraction * sum(sizes.values())
    k = min(len(cands), max(1, round(target * s / squares)))
    ranked = sorted(cands, key=lambda p: _weighted_key(p, cands[p], seed),
                    reverse=True)
    return set(ranked[:k])


def get(url: str, throttle: float = 0.6, timeout: float = 60.0,
        max_retries: int = 2) -> bytes | None:
    """Throttled GET with 429/503 backoff. None on any permanent failure."""
    for attempt in range(max_retries + 1):
        time.sleep(throttle)
        try:
            with urllib.request.urlopen(
                    urllib.request.Request(url, headers=HEADERS),
                    timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            wait = backoff_delay(e.code, attempt)
            if wait is None:
                return None
            time.sleep(wait)
        except Exception:  # noqa: BLE001 — timeouts, conn errors: skip
            time.sleep(2)
    return None


def harvest(top: int, cache_dir: str, throttle: float = 0.6,
            max_hours: float = 10.0, verbose: bool = True) -> dict:
    """Download and extract the top ``top`` projects. Restart safe.

    Each finished project has a line in ``manifest.jsonl``; rerunning skips
    projects already recorded (accepted or rejected alike).
    """
    os.makedirs(os.path.join(cache_dir, "src"), exist_ok=True)
    manifest_path = os.path.join(cache_dir, "manifest.jsonl")
    done = set()
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            # Only settled outcomes count as done; errors are retried.
            done = {json.loads(line)["project"] for line in f if line.strip()
                    and json.loads(line).get("status") != "error"}
    ranking = get(RANKING_URL, throttle)
    if ranking is None:
        raise RuntimeError("could not fetch the PyPI ranking")
    rows = json.loads(ranking)["rows"][:top]

    stats = {"accepted": 0, "chars": 0, "files": 0, "rejected": 0, "errors": 0}
    reasons: dict[str, int] = {}
    started, processed = time.time(), 0
    with open(manifest_path, "a", encoding="utf-8") as manifest:
        for rank, row in enumerate(rows):
            if time.time() - started > max_hours * 3600:
                break
            project = row["project"]
            if project in done:
                continue
            processed += 1
            record = {"rank": rank, "project": project}
            meta = get(PYPI_JSON.format(project=project), throttle)
            if meta is None:
                record.update(status="error", reason="pypi json unavailable")
            else:
                info = json.loads(meta)["info"]
                record["version"] = info.get("version")
                pack, kind = pick_file(json.loads(meta)["urls"])
                record["kind"] = kind
                if pack is None:
                    record.update(status="rejected", reason=kind)
                else:
                    data = get(pack["url"], throttle, timeout=180.0)
                    if data is None:
                        record.update(status="error", reason="download failed")
                    else:
                        label, reason = license_verdict(
                            info.get("license"), info.get("license_expression"),
                            info.get("classifiers"),
                            license_file_text(data, pack["filename"]))
                        record["license"] = label
                        if label is None:
                            record.update(status="rejected", reason=reason)
                        else:
                            srcs = python_sources(data, pack["filename"])
                            record.update(status="accepted", n_files=len(srcs),
                                          chars=sum(len(t) for _, t in srcs))
                            if srcs:
                                path = os.path.join(
                                    cache_dir, "src", f"{record['rank']:05d}_{project}.txt")
                                with open(path, "w", encoding="utf-8") as out:
                                    out.write("\n\n".join(
                                        f"# ---- {name}\n{text}" for name, text in srcs))
                                record["file"] = os.path.basename(path)
            manifest.write(json.dumps(record) + "\n")
            manifest.flush()
            key = record["status"]
            stats["errors" if key == "error" else key] += 1
            if key == "accepted":
                stats["chars"] += record.get("chars", 0)
                stats["files"] += record.get("n_files", 0)
            else:
                reasons[record.get("reason", "?")] = \
                    reasons.get(record.get("reason", "?"), 0) + 1
            if verbose and processed % 25 == 0:
                print(f"harvest: {stats}  top reasons: "
                      + str(sorted(reasons.items(), key=lambda kv: -kv[1])[:4]),
                      flush=True)
    if verbose:
        print(f"harvest done: {stats}  reasons: "
              + str(sorted(reasons.items(), key=lambda kv: -kv[1])), flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=4000)
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/nca-pypi-src"))
    ap.add_argument("--throttle", type=float, default=0.6)
    ap.add_argument("--max-hours", type=float, default=10.0)
    args = ap.parse_args()
    harvest(args.top, args.cache_dir, args.throttle, args.max_hours)


if __name__ == "__main__":
    sys.exit(main())
