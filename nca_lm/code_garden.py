"""Code garden: harvested package sources -> trainable token shards.

Documents, not a line soup. Every source file — and every docstring task
pair drawn from it — is its own document closed by ``<|eos|>``, so a
``# Task:`` block always starts fresh. No line deduplication: that guts
code (see pypi_harvest). Exact duplicate documents are dropped whole. The
holdout is by package, so no package straddles the split.

    python3 -m nca_lm.code_garden --src ~/nca-pypi-src --out-dir data/garden-code
"""

import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

from nca_lm.code_data import SOLUTION_HEADER, TASK_PREFIX, extract_task_pairs
from nca_lm.pypi_harvest import holdout_set

DOC_HEADER = "# ---- "
# Packages larger than this are training-only: holding one out whole would
# make it most of the holdout.
HOLDOUT_CAP = 1_500_000


def split_sources(text: str) -> list[tuple[str, str]]:
    """Harvested package text -> [(archive path, source)], in file order.

    Only a header whose path ends in ``.py`` opens a new file: real code
    contains banner comments like ``# ---- helpers ----``, and the harvest
    has thousands of header-looking lines that are not headers.
    """
    out, name, buf = [], None, []
    for line in text.split("\n"):
        if line.startswith(DOC_HEADER) and line[len(DOC_HEADER):].strip().endswith(".py"):
            if name is not None:
                out.append((name, "\n".join(buf).rstrip("\n")))
            name, buf = line[len(DOC_HEADER):].strip(), []
        elif name is not None:
            buf.append(line)
    if name is not None:
        out.append((name, "\n".join(buf).rstrip("\n")))
    return out


def task_documents(source: str) -> list[str]:
    """``# Task: <docstring>`` / ``# Solution:`` documents for one source file."""
    try:
        pairs = extract_task_pairs(source)
    except Exception:  # noqa: BLE001 — a file that will not parse yields none
        return []
    return [f"{TASK_PREFIX}{summary}\n{SOLUTION_HEADER}\n{code}"
            for summary, code in pairs]


class ShardWriter:
    """Appends int32 tokens to fixed-size, memory-mappable shards."""

    def __init__(self, out_dir: str, shard_tokens: int):
        self.out_dir, self.shard_tokens = out_dir, shard_tokens
        os.makedirs(out_dir, exist_ok=True)
        self.buf = np.empty(0, dtype=np.int32)
        self.n_shards, self.total = 0, 0

    def add(self, ids) -> None:
        self.buf = np.concatenate([self.buf, np.asarray(ids, dtype=np.int32)])
        self.total += len(ids)
        while len(self.buf) >= self.shard_tokens:
            self._flush()

    def _flush(self) -> None:
        np.save(os.path.join(self.out_dir, f"shard_{self.n_shards:05d}.npy"),
                self.buf[:self.shard_tokens])
        self.n_shards += 1
        self.buf = self.buf[self.shard_tokens:]

    def close(self) -> None:
        if len(self.buf):
            self._flush()
            self.buf = np.empty(0, dtype=np.int32)


def build_garden(src_dir: str, tokenizer, out_dir: str,
                 shard_tokens: int = 8_000_000, holdout_fraction: float = 0.02,
                 seed: int = 0, with_tasks: bool = True,
                 holdout_cap: int = HOLDOUT_CAP) -> dict:
    """Tokenize every harvested package into train and holdout shards.

    Streams one package at a time: memory is flat in the size of the garden.
    Writes ``garden.json`` with the stats it returns. The holdout is whole
    packages, drawn so that no single package dominates it (pypi_harvest.
    holdout_set); packages above ``holdout_cap`` bytes are training-only.
    """
    eos = tokenizer.token_to_id("<|eos|>")
    if eos is None:
        raise ValueError("tokenizer has no <|eos|> document separator")
    manifest = os.path.join(src_dir, "manifest.jsonl")
    records = []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("status") == "accepted" and rec.get("file"):
                records.append(rec)
    records.sort(key=lambda r: r["rank"])
    sizes = {r["project"]: os.path.getsize(os.path.join(src_dir, "src", r["file"]))
             for r in records if os.path.exists(os.path.join(src_dir, "src", r["file"]))}
    held = holdout_set(sizes, holdout_fraction, seed, holdout_cap)

    writers = {"train": ShardWriter(out_dir, shard_tokens),
               "holdout": ShardWriter(os.path.join(out_dir, "holdout"), shard_tokens)}
    seen: set = set()
    stats = {"packages": 0, "files": 0, "task_pairs": 0, "duplicate_docs": 0}

    def keep(docs):
        fresh = []
        for doc in docs:
            h = hashlib.md5(doc.encode("utf-8", errors="replace")).digest()
            if h in seen:
                stats["duplicate_docs"] += 1
            else:
                seen.add(h)
                fresh.append(doc)
        return fresh

    for rec in records:
        path = os.path.join(src_dir, "src", rec["file"])
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            sources = split_sources(f.read())
        split = "holdout" if rec["project"] in held else "train"
        stats["packages"] += 1
        for _, source in sources:
            docs = [source] + (task_documents(source) if with_tasks else [])
            fresh = keep(docs)
            kept_source = bool(fresh) and fresh[0] == docs[0]
            stats["files"] += int(kept_source)
            stats["task_pairs"] += len(fresh) - int(kept_source)
            for enc in tokenizer.encode_batch(fresh):
                writers[split].add(enc.ids + [eos])
    for w in writers.values():
        w.close()
    stats["tokens"] = {k: w.total for k, w in writers.items()}
    stats["shards"] = {k: w.n_shards for k, w in writers.items()}
    stats["holdout_fraction"] = holdout_fraction
    stats["holdout_cap_bytes"] = holdout_cap
    stats["holdout_projects"] = sorted(held)
    stats["holdout_largest_share"] = round(
        max(sizes[p] for p in held) / max(1, sum(sizes[p] for p in held)), 4)
    with open(os.path.join(out_dir, "garden.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def train_bpe(src_dir: str, vocab_size: int, max_chars: int, path: str):
    """Train the garden's tokenizer on the first ``max_chars`` of harvested code.

    A vocabulary sized for the corpus packs code denser: fewer tokens for
    the same text means fewer steps per epoch and a longer effective context.
    """
    from nca_lm.data import train_tokenizer
    chunks, total = [], 0
    for src in sorted(glob.glob(os.path.join(src_dir, "src", "*.txt"))):
        if total >= max_chars:
            break
        with open(src, encoding="utf-8") as f:
            chunks.append(f.read(max_chars - total))
        total += len(chunks[-1])
    return train_tokenizer("\n\n".join(chunks), vocab_size=vocab_size, path=path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/nca-pypi-src"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokenizer", default="data/bpe-8192.json",
                    help="used as-is unless --bpe-vocab trains a new one")
    ap.add_argument("--bpe-vocab", type=int, default=None,
                    help="train a tokenizer of this size on the harvest")
    ap.add_argument("--bpe-chars", type=int, default=200_000_000)
    ap.add_argument("--shard-tokens", type=int, default=8_000_000)
    ap.add_argument("--holdout-fraction", type=float, default=0.02,
                    help="target share of all characters held out (whole packages)")
    ap.add_argument("--holdout-cap", type=int, default=HOLDOUT_CAP,
                    help="packages above this many bytes are training-only")
    ap.add_argument("--no-tasks", action="store_true")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    if args.bpe_vocab:
        path = os.path.join(args.out_dir, "tokenizer.json")
        os.makedirs(args.out_dir, exist_ok=True)
        tok = train_bpe(args.src, args.bpe_vocab, args.bpe_chars, path)
        print(f"tokenizer: trained vocab {tok.get_vocab_size():,} -> {path}", flush=True)
    else:
        tok = Tokenizer.from_file(args.tokenizer)
    stats = build_garden(args.src, tok, args.out_dir, args.shard_tokens,
                         args.holdout_fraction, holdout_cap=args.holdout_cap,
                         with_tasks=not args.no_tasks)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    sys.exit(main())
