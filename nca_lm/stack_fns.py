"""Documented Python functions from The Stack v1 -> a harvest the garden
builder can tokenize.

``bigcode/stack-dedup-python-fns`` is ungated, carries its content, and
holds 5.36M top-level Python functions, nearly all with a docstring (98%
of a 20,000 sample; 5.8 GB of text). ``GROUP`` consecutive functions make
one package: each function's source is a document, the garden builder
derives the docstring-to-function pair from it, and the holdout is by
package. Nothing in the set names a repository, so near-duplicates may
straddle that split; exact ones cannot (the garden drops later copies).

    python3 -m nca_lm.stack_fns --cache-dir ~/nca-stack-fns --out-dir ~/nca-stack-fns/harvest
    python3 -m nca_lm.code_garden --src ~/nca-stack-fns/harvest \\
        --out-dir ~/nca-gardens/stack-fns --tokenizer ~/nca-gardens/code-full/tokenizer.json
"""

import argparse
import glob
import json
import os
import sys

from nca_lm.code_garden import DOC_HEADER

REPO = "bigcode/stack-dedup-python-fns"
GROUP = 200          # functions per package, i.e. per holdout unit
MIN_CHARS = 20
MAX_CHARS = 8_000    # a longer function is not a document worth a window
TOP_DEF = ("def ", "async def ")   # at column 0, so not a method or a closure


def download(cache_dir: str, repo: str = REPO) -> list[str]:
    """The function set's parquet files, fetched once into ``cache_dir``."""
    from huggingface_hub import snapshot_download
    root = snapshot_download(repo, repo_type="dataset", cache_dir=cache_dir,
                             allow_patterns=["data/*.parquet"])
    return sorted(glob.glob(os.path.join(root, "data", "*.parquet")))


def keep(content: str) -> bool:
    """A top-level ``def`` of a length worth tokenizing."""
    return (MIN_CHARS <= len(content) <= MAX_CHARS
            and content.startswith(TOP_DEF))


def package_text(items: list) -> str:
    """One package: its functions under ``.py`` headers the garden can split."""
    return "\n\n".join(f"{DOC_HEADER}fn{ident:08d}.py\n{content.rstrip(chr(10))}"
                       for ident, content in items)


def iter_functions(path: str, row_groups: int = 8):
    """Function sources in file order, a few parquet row groups at a time."""
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    n = parquet.metadata.num_row_groups
    for start in range(0, n, row_groups):
        table = parquet.read_row_groups(range(start, min(start + row_groups, n)))
        yield from table.column("content").to_pylist()


def write_harvest(paths: list, out_dir: str, group: int = GROUP,
                  max_packages: int | None = None, log=print) -> dict:
    """Every kept function into ``out_dir/src``, plus ``manifest.jsonl``.

    Streams one package at a time; memory is flat in the size of the set.
    Functions come in a fixed file order, so a rerun skips the ones already
    on disk (``packages in the manifest x group``) and continues from there.
    Every package written before the end of the data is full: a partial one
    would misalign the next run. ``max_packages`` stops early, for a trial.
    """
    src = os.path.join(out_dir, "src")
    os.makedirs(src, exist_ok=True)
    manifest = os.path.join(out_dir, "manifest.jsonl")
    before = 0
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as f:
            before = sum(1 for _ in f)
    if before:
        log(f"resuming after {before} packages")
    stats = {"seen": 0, "kept": 0, "written": 0, "too_long": 0, "skipped": 0,
             "packages_before": before, "packages": 0, "chars": 0}
    buf: list = []
    new_rows: list = []
    stopped = False

    def flush() -> None:
        rank = before + stats["packages"]
        name = f"{rank:05d}_fns-{rank:05d}.txt"
        with open(os.path.join(src, name), "w", encoding="utf-8") as f:
            f.write(package_text(buf) + "\n")
        new_rows.append({"rank": rank, "project": f"fns-{rank:05d}",
                         "status": "accepted", "file": name, "n_files": len(buf)})
        stats["packages"] += 1
        buf.clear()
        if stats["packages"] % 200 == 0:
            with open(manifest, "a", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in new_rows)
            new_rows.clear()
            log(f"  {stats['packages']} packages, {stats['written']:,} functions")

    already = before * group
    for path in paths:
        for content in iter_functions(path):
            stats["seen"] += 1
            if not keep(content):
                stats["too_long" if len(content) > MAX_CHARS else "skipped"] += 1
                continue
            stats["kept"] += 1
            if stats["kept"] <= already:
                continue
            stats["written"] += 1
            stats["chars"] += len(content)
            # Named by our own running index: the set's ids need not be unique.
            buf.append((stats["kept"], content))
            if len(buf) >= group:
                flush()
                if max_packages and stats["packages"] >= max_packages:
                    stopped = True
                    break
        if stopped:
            break
    if not stopped and buf:      # the last package may be short; never empty
        flush()
    with open(manifest, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in new_rows)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--group", type=int, default=GROUP)
    ap.add_argument("--max-packages", type=int, default=None,
                    help="stop after this many new packages (a trial run)")
    args = ap.parse_args()
    paths = download(args.cache_dir, args.repo)
    print(f"{len(paths)} parquet files in {args.cache_dir}", flush=True)
    stats = write_harvest(paths, args.out_dir, args.group, args.max_packages)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    sys.exit(main())
