"""Code-corpus pipeline for NCA-Coder.

Two kinds of training text are produced from a Python distribution:

1. Task pairs — ``# Task: <docstring summary>`` followed by the function
   source. Every docstring in the standard library is a free
   instruction-following example, which is what the agent scaffold needs the
   model to react to.
2. Raw code — contiguous stdlib source (plus any extra files, e.g. this
   project), for general code fluency.
"""

import ast
import glob
import json
import os
import random
import warnings
import sysconfig

MAX_FILE_LINES = 3000
MAX_FUNC_LINES = 45
MIN_FUNC_LINES = 3
SKIP_DIRS = {"test", "tests", "idletest", "lib2to3", "__pycache__", "idlelib"}
TASK_PREFIX = "# Task: "
SOLUTION_HEADER = "# Solution:"


def stdlib_path() -> str:
    return sysconfig.get_paths()["stdlib"]


def site_packages_path() -> str:
    return sysconfig.get_paths()["purelib"]


def find_site_packages_files(root: str | None = None,
                             max_files: int | None = None) -> list[str]:
    """Collect installed-package .py files (BSD/MIT/Apache/PSF licensed).

    Excludes test suites, caches, docs and example dirs. Used to expand the
    code corpus beyond the stdlib for larger runs.
    """
    root = root or site_packages_path()
    skip = SKIP_DIRS | {"testing", "docs", "examples", "benchmarks"}
    paths = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        parts = set(os.path.relpath(path, root).split(os.sep)[:-1])
        if parts & skip:
            continue
        if any(seg.startswith((".", "_")) and seg not in ("__init__.py",)
               for seg in os.path.relpath(path, root).split(os.sep)[:-1]):
            continue
        paths.append(path)
    if max_files is not None:
        paths = paths[:max_files]
    return paths


def find_stdlib_files(root: str, max_files: int | None = None) -> list[str]:
    """Collect stdlib .py files, skipping test suites and fixture dirs."""
    paths = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        parts = set(os.path.relpath(path, root).split(os.sep)[:-1])
        if parts & SKIP_DIRS:
            continue
        name = os.path.basename(path)
        if name.startswith(("badsyntax", "badsyntax_")) or "lib2to3" in path:
            continue
        paths.append(path)
    if max_files is not None:
        paths = paths[:max_files]
    return paths


def _docstring_summary(doc: str) -> str | None:
    """First meaningful line of a docstring, or None if unusable."""
    for line in doc.strip().splitlines():
        line = line.strip()
        if line and not line.startswith((":param", ":return", ">>>", ">>> ")):
            return line.rstrip(".")
    return None


def extract_task_pairs(source: str) -> list[tuple[str, str]]:
    """Extract (task, code) pairs: docstring summary + function source.

    Covers top-level functions and one level of class methods. Functions with
    no usable docstring, dunder names, or extreme lengths are skipped.
    """
    try:
        # Old code is full of invalid escape sequences ("\d" in a non-raw
        # docstring). They still parse today, so keep the file and drop the
        # one-warning-per-literal noise.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        return []
    lines = source.splitlines()
    pairs: list[tuple[str, str]] = []

    def visit_function(node) -> None:
        if node.name.startswith("_"):
            return
        doc = ast.get_docstring(node)
        if doc is None:
            return
        summary = _docstring_summary(doc)
        if summary is None:
            return
        code = "\n".join(lines[node.lineno - 1 : node.end_lineno])
        n_lines = len(code.splitlines())
        if MIN_FUNC_LINES <= n_lines <= MAX_FUNC_LINES:
            pairs.append((summary, code))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit_function(node)
    return pairs


def build_code_corpus(target_chars: int = 12_000_000, seed: int = 0,
                      extra_files: list[str] | None = None,
                      task_weight: int = 4,
                      include_site_packages: bool = False,
                      sp_target_chars: int = 8_000_000) -> str:
    """Assemble the mixed task-pair + raw-code corpus, capped near target size.

    ``task_weight`` repeats each task pair that many times: raw stdlib files
    outweigh docstring pairs by mass, so without upweighting the model learns
    code *format* but not task→code semantics. ``include_site_packages``
    harvests installed-package sources (permissive licenses) as extra raw
    code, capped near ``sp_target_chars``.
    """
    rng = random.Random(seed)
    files = find_stdlib_files(stdlib_path())

    task_chunks: list[str] = []
    raw_chunks: list[str] = []
    total = 0
    for path in files:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                source = f.read()
        except OSError:
            continue
        if len(source.splitlines()) > MAX_FILE_LINES:
            continue
        for summary, code in extract_task_pairs(source):
            pair = f"{TASK_PREFIX}{summary}\n{SOLUTION_HEADER}\n{code}\n"
            task_chunks.extend([pair] * task_weight)
        raw_chunks.append(source)
        total += len(source)
        if total > target_chars:
            break

    if include_site_packages:
        sp_total = 0
        for path in find_site_packages_files():
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    source = f.read()
            except OSError:
                continue
            if len(source.splitlines()) > MAX_FILE_LINES:
                continue
            raw_chunks.append(source)
            sp_total += len(source)
            if sp_total > sp_target_chars:
                break
        print(f"  site-packages raw code: {sp_total:,} chars")

    # Extra files (e.g. this project) go in as raw code, twice for weight.
    for path in extra_files or []:
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                source = f.read()
            raw_chunks.append(source)
            raw_chunks.append(source)

    rng.shuffle(raw_chunks)
    corpus = "\n\n".join(task_chunks) + "\n\n" + "\n\n".join(raw_chunks)
    return corpus


def load_or_build_corpus(cache_path: str, target_chars: int = 12_000_000,
                         seed: int = 0, extra_files: list[str] | None = None,
                         task_weight: int = 4,
                         distilled_path: str | None = None,
                         include_site_packages: bool = False) -> str:
    """Return the cached corpus, building it on first use.

    ``distilled_path``: JSONL of {"task", "code"} pairs appended (with the
    same ``# Task:``/``# Solution:`` format) on top of the built corpus.
    """
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            corpus = f.read()
    else:
        corpus = build_code_corpus(target_chars=target_chars, seed=seed,
                                   extra_files=extra_files,
                                   task_weight=task_weight,
                                   include_site_packages=include_site_packages)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(corpus)
    if distilled_path and os.path.exists(distilled_path):
        pairs = []
        with open(distilled_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pairs.append(f"{TASK_PREFIX}{rec['task']}\n{SOLUTION_HEADER}\n"
                             f"{rec['code']}\n")
        corpus = corpus + "\n\n" + "\n\n".join(pairs) * 4  # same upweighting
        print(f"distilled pairs: {len(pairs):,} appended (x4)")
    return corpus