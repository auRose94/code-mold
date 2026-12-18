"""Data pipeline: build billion-token shard gardens for large code molds.

Three sources, all local or politely downloaded:
1. Project Gutenberg prose — throttled (1.2s between requests) batch
   download with 404-skip and header/footer stripping.
2. Code sources — stdlib + site-packages (+ optional extra venvs), per the
   code_data harvesters.
3. Distilled instruction pairs — passed through verbatim.

Corpus text is exact-line-deduplicated, tokenized once, and written as
memory-mappable int32 shards so training never holds the whole garden in
RAM. Boundary windows are dropped (<= seq_len tokens per shard lost).
"""

import argparse
import glob
import hashlib
import os
import sys
import time
import urllib.request

import numpy as np
import torch

from nca_lm.code_data import (MAX_FILE_LINES, extract_task_pairs,
                              find_site_packages_files, find_stdlib_files,
                              site_packages_path, stdlib_path)

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
HEADERS = {"User-Agent": "nca-lm-research/1.0 (research; contact set in repo)"}
THROTTLE_SECONDS = 1.2  # before EVERY request, hit or miss
BACKOFF_SECONDS = 45.0  # 429/503 backoff base; doubles per retry


def backoff_delay(status_code: int, attempt: int) -> float | None:
    """Seconds to wait before retrying a rate-limited request, or None.

    429/503 retry twice (45s, 90s); anything else is permanent.
    """
    if status_code in (429, 503) and attempt < 2:
        return BACKOFF_SECONDS * (attempt + 1)
    return None


def fetch_book(book_id: int, timeout: float = 30.0,
               max_retries: int = 2) -> str | None:
    """Download one Gutenberg book, stripped of boilerplate. None on miss.

    Throttles before every request (misses included) and backs off on
    rate-limit responses (429/503) instead of losing the book.
    """
    path = f"/tmp/nca-gutenberg/{book_id}.txt"
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = GUTENBERG_URL.format(id=book_id)
    text = None
    for attempt in range(max_retries + 1):
        time.sleep(THROTTLE_SECONDS)
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            break
        except urllib.error.HTTPError as e:
            wait = backoff_delay(e.code, attempt)
            if wait is not None:
                time.sleep(wait)
                continue
            return None
        except Exception:  # noqa: BLE001 — timeouts/conn errors: skip
            return None
    if text is None:
        return None
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start == -1 or end == -1:
        return None
    text = text[text.find("\n", start) + 1:end]
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def dedup_lines(text: str, seen: set | None = None) -> tuple[str, set]:
    """Exact-line dedup. Boilerplate licenses repeat across books; drops them."""
    seen = seen if seen is not None else set()
    out, kept = [], 0
    for line in text.splitlines():
        h = hashlib.md5(line.strip().encode("utf-8")).digest()
        if h in seen:
            continue
        seen.add(h)
        out.append(line)
        kept += 1
    return "\n".join(out), seen


def collect_code(max_chars: int, extra_dirs: list[str] | None = None,
                 with_pairs: bool = False) -> str:
    """Stdlib + site-packages (+ extra dirs) sources, line-deduped."""
    chunks, total = [], 0
    seen_files = set()
    roots = [find_stdlib_files(stdlib_path())]
    try:
        roots.append(find_site_packages_files(site_packages_path()))
    except Exception:  # noqa: BLE001 — server may lack the path
        pass
    for extra in extra_dirs or []:
        for base in extra:
            py_files = sorted(glob.glob(os.path.join(base, "**", "*.py"),
                                        recursive=True))
            roots.append(py_files)
    for file_list in roots:
        for path in file_list:
            if path in seen_files:
                continue
            seen_files.add(path)
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    source = f.read()
            except OSError:
                continue
            if len(source.splitlines()) > MAX_FILE_LINES:
                continue
            chunks.append(source)
            total += len(source)
            if total > max_chars:
                break
        if total > max_chars:
            break
    text = "\n\n".join(chunks)
    text, _ = dedup_lines(text)
    if with_pairs:
        pairs = []
        for chunk in chunks[:200]:  # docstring pairs from a slice of sources
            for summary, code in extract_task_pairs(chunk):
                pairs.append(f"# Task: {summary}\n# Solution:\n{code}\n")
        text = "\n\n".join(pairs) + "\n\n" + text
    return text


def build_gutenberg_text(book_range: tuple[int, int],
                         target_chars: int) -> tuple[str, int, int]:
    """Download books in [start, end) until target_chars or range exhausted."""
    chunks, chars, hits, misses = [], 0, 0, 0
    for book_id in range(*book_range):
        if chars > target_chars:
            break
        text = fetch_book(book_id)
        if text is None:
            misses += 1
            continue
        text, _ = dedup_lines(text)
        if len(text.strip()) < 2000:  # cover pages, empty stubs
            misses += 1
            continue
        chunks.append(text)
        chars += len(text)
        hits += 1
    return "\n\n".join(chunks), hits, misses


def tokenize_books_to_shards(book_dir: str, tokenizer, shard_tokens: int,
                             out_dir: str, seen: set | None = None,
                             code_text: str | None = None,
                             min_chars: int = 1000) -> tuple[int, int]:
    """Stream books from cache into shards, one book at a time.

    Restart-safe: books already recorded in ``<out_dir>/done.txt`` are
    skipped, so a crashed tokenize phase resumes instead of restarting.
    Never holds more than one book + one shard buffer in RAM (the old
    whole-corpus path OOM'd a 32GB box on 2.3GB of text).
    """
    os.makedirs(out_dir, exist_ok=True)
    done_path = os.path.join(out_dir, "done.txt")
    done = set()
    if os.path.exists(done_path):
        with open(done_path) as f:
            done = set(line.strip() for line in f if line.strip())

    shard_idx = 0
    while os.path.exists(os.path.join(out_dir,
                                      f"shard_{shard_idx:05d}.npy")):
        shard_idx += 1
    buf = np.array([], dtype=np.int32)
    shard_path = os.path.join(out_dir, f"shard_{shard_idx:05d}.npy")

    def flush_tokens(new_ids: np.ndarray) -> None:
        nonlocal buf, shard_idx, shard_path, total
        buf = np.concatenate([buf, new_ids])
        total += len(new_ids)
        while len(buf) >= shard_tokens:
            np.save(shard_path, buf[:shard_tokens])
            shard_idx += 1
            shard_path = os.path.join(out_dir, f"shard_{shard_idx:05d}.npy")
            buf = buf[shard_tokens:]

    total = 0
    books = 0
    files = sorted(glob.glob(os.path.join(book_dir, "*.txt")),
                   key=lambda p: int(os.path.basename(p).split(".")[0]))
    with open(done_path, "a") as done_f:
        for path in files:
            name = os.path.basename(path)
            if name in done:
                continue
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
            except OSError:
                continue
            text, seen = dedup_lines(text, seen)
            if len(text.strip()) < min_chars:
                done_f.write(name + "\n")
                done_f.flush()
                continue
            flush_tokens(np.asarray(tokenizer.encode(text).ids,
                                    dtype=np.int32))
            books += 1
            done_f.write(name + "\n")
            done_f.flush()
            print(f"  tokenized {name}: total {total:,} tokens",
                  flush=True)
        if code_text:
            flush_tokens(np.asarray(tokenizer.encode(code_text).ids,
                                    dtype=np.int32))
    # Save the remainder — a short tail shard is valid (ShardDataset
    # yields no windows from tails shorter than seq_len, so nothing breaks).
    if len(buf):
        np.save(shard_path, buf)
    return total, books


class ShardDataset(torch.utils.data.Dataset):
    """Sliding windows over memory-mapped token shards.

    Windows lie fully inside a single shard (<= seq_len tokens dropped per
    shard boundary — negligible). Each __getitem__ opens mmap views lazily,
    so RAM use stays flat no matter how big the garden grows.
    """

    def __init__(self, shard_paths: list[str], seq_len: int,
                 stride: int | None = None):
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.shards = [np.load(p, mmap_mode="r") for p in shard_paths]
        # A window consumes seq_len+1 tokens (seq_len inputs + 1 shifted
        # target), so a shard needs len >= seq_len+1 to yield windows.
        self.counts = [max(0, (len(s) - seq_len - 1) // self.stride + 1)
                       for s in self.shards]
        self.starts = np.concatenate([[0], np.cumsum(self.counts)])
        self.total = int(self.starts[-1])

    def __len__(self) -> int:
        return self.total

    def _locate(self, idx: int) -> tuple[int, int]:
        shard = int(np.searchsorted(self.starts[1:], idx, side="right"))
        return shard, (idx - int(self.starts[shard])) * self.stride

    def __getitem__(self, idx: int):
        shard, off = self._locate(idx)
        tokens = np.asarray(self.shards[shard][off:off + self.seq_len + 1],
                            dtype=np.int64)
        return (torch.from_numpy(tokens[:-1]),
                torch.from_numpy(tokens[1:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--gutenberg-start", type=int, default=1)
    ap.add_argument("--gutenberg-end", type=int, default=6000)
    ap.add_argument("--gutenberg-target-chars", type=int, default=4_000_000_000)
    ap.add_argument("--code-target-chars", type=int, default=100_000_000)
    ap.add_argument("--shard-tokens", type=int, default=8_000_000)
    ap.add_argument("--out-dir", default="data/garden")
    ap.add_argument("--max-hours", type=float, default=10.0,
                    help="wall-clock cap on the download phase")
    ap.add_argument("--from-cache", action="store_true",
                    help="skip downloading; tokenize existing cache")
    ap.add_argument("--cache-dir", default="/tmp/nca-gutenberg",
                    help="book cache (use disk, not tmpfs, for big gardens)")
    ap.add_argument("--topup-from", type=int, default=None,
                    help="resume the ID sweep above this book id (top-up)")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok_path = os.path.join("data", f"bpe-{args.vocab}.json")
    tok = Tokenizer.from_file(tok_path)

    t0 = time.time()
    hits, misses = 0, 0
    if not args.from_cache:
        start_id = args.topup_from if args.topup_from is not None \
            else args.gutenberg_start
        for book_id in range(start_id, args.gutenberg_end):
            if time.time() - t0 > args.max_hours * 3600:
                print(f"wall-clock cap reached at id {book_id}", flush=True)
                break
            text = fetch_book(book_id)
            if text is None:
                misses += 1
            else:
                hits += 1
            if hits and hits % 100 == 0:
                print(f"  {hits} books cached ({misses} misses)", flush=True)
    print(f"gutenberg: {hits} new books this run ({misses} misses), "
          f"{time.time() - t0:.0f}s", flush=True)

    # Stream-tokenize from the cache — never holds the whole corpus in RAM.
    seen = set()
    code_text = collect_code(args.code_target_chars)
    code_text, _ = dedup_lines(code_text, seen)
    print(f"code: {len(code_text):,} chars", flush=True)
    total, books = tokenize_books_to_shards(
        args.cache_dir, tok, args.shard_tokens, args.out_dir,
        seen=seen, code_text=code_text)
    print(f"garden: {total:,} tokens ({books} books + code) "
          f"-> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()