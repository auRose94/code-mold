"""Several gardens' shards under one directory, so one run trains on all of
them. The trainer shuffles windows across every ``shard_*.npy`` in its
directory; this points such a directory at chosen gardens, as symlinks under
one running index, and records what it pointed at in ``mix.json``. The
gardens must share a tokenizer (the function garden is built with the PyPI
garden's).

    python3 -m nca_lm.mix_gardens --out ~/nca-gardens/mix-v1 \\
        --garden ~/nca-gardens/code-full --garden ~/nca-gardens/stack-fns:60

``:N`` takes only the first N shards of a garden.
"""

import argparse
import glob
import json
import os
import sys


def parse_garden(spec: str) -> tuple:
    """``dir`` or ``dir:N`` -> (dir, N or None)."""
    head, sep, tail = spec.rpartition(":")
    if sep and tail.isdigit():
        return head, int(tail)
    return spec, None


def shards_in(garden_dir: str, max_shards=None) -> list:
    paths = sorted(glob.glob(os.path.join(garden_dir, "shard_*.npy")))
    if not paths:
        raise SystemExit(f"no shard_*.npy in {garden_dir}")
    return paths if max_shards is None else paths[:max_shards]


def link_garden(out_dir: str, gardens: list, log=print) -> dict:
    """``gardens`` is [(dir, max_shards or None), ...]. Links each one's train
    shards into ``out_dir`` and its holdout shards into ``out_dir/holdout``,
    writes ``mix.json`` and returns what it wrote. A rerun replaces the
    symlinks it made before; anything else in the way stops it.
    """
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    for sub in (out_dir, os.path.join(out_dir, "holdout")):
        for old in glob.glob(os.path.join(sub, "shard_*.npy")):
            if not os.path.islink(old):
                raise SystemExit(f"{old} is a real file, not a mix link; refusing to replace it")
            os.remove(old)
    mix = {"gardens": [], "train": {"shards": 0, "tokens": 0},
           "holdout": {"shards": 0, "tokens": 0}}
    counts = {"train": 0, "holdout": 0}

    def link(paths, sub, key):
        for path in paths:
            target = os.path.join(out_dir, sub)
            os.makedirs(target, exist_ok=True)
            name = os.path.join(target, f"shard_{counts[key]:05d}.npy")
            os.symlink(os.path.abspath(path), name)
            counts[key] += 1
            mix[key]["tokens"] += int(np.load(path, mmap_mode="r").shape[0])
        mix[key]["shards"] = counts[key]

    for garden_dir, max_shards in gardens:
        train = shards_in(garden_dir, max_shards)
        start = counts["train"]
        link(train, "", "train")
        held = os.path.join(garden_dir, "holdout")
        hold_start = counts["holdout"]
        if os.path.isdir(held):
            link(shards_in(held), "holdout", "holdout")
        entry = {"dir": os.path.abspath(garden_dir), "max_shards": max_shards,
                 "train_shards": [start, counts["train"]],
                 "holdout_shards": [hold_start, counts["holdout"]]}
        mix["gardens"].append(entry)
        log(f"{garden_dir}: shards {start}..{counts['train'] - 1} of train"
            f" ({len(train)}), holdout {hold_start}..{counts['holdout'] - 1}")
    with open(os.path.join(out_dir, "mix.json"), "w") as f:
        json.dump(mix, f, indent=2)
    log(f"mix: {mix['train']['shards']} train shards, {mix['train']['tokens']:,} tokens;"
        f" holdout {mix['holdout']['shards']} shards, {mix['holdout']['tokens']:,} tokens")
    return mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--garden", action="append", required=True,
                    help="a garden directory, optionally :N for its first N shards")
    args = ap.parse_args()
    link_garden(args.out, [parse_garden(g) for g in args.garden])
    return 0


if __name__ == "__main__":
    sys.exit(main())
