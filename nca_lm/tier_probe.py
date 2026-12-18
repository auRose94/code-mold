"""Does the depth alone choose how much the field says?

For each prompt of the tier corpus, an answer is generated greedily at
every band, and its sentence count is read as a tier. Nothing in the prompt
names the tier, so a field that learned the dial says one sentence at the
band taught on tier 1, two at the band taught on tier 2, and four at the
band taught on tier 4. The prompts are held out by default (``--split
train`` asks the ones the field was taught: what it memorised, as against
what it generalised). Also reports each band's capped perplexity on every
tier's holdout: whether a band reads its own tier best.

    python3 -m nca_lm.tier_probe data/tiers/model-clock.pt --garden data/tiers
    python3 -m nca_lm.tier_probe data/tiers/model-clock.pt --garden data/tiers \\
        --split train --json data/tiers/probe-clock-train.json
"""

import argparse
import glob
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

CAP = 20.0  # nats; the trainer's capped score


def count_sentences(answer: str) -> int:
    """Sentences in a generated answer: one per full stop."""
    return answer.count(".")


def tier_for_count(n: int, tiers=(1, 2, 4)) -> int:
    """The tier a sentence count reads as: the nearest on a log scale, so
    three sentences is nearer four than two. Nothing said reads as no tier."""
    if n <= 0:
        return 0
    return min(tiers, key=lambda t: abs(math.log(n) - math.log(t)))


def parse_map(spec: str) -> dict:
    """``"8=1,16=2,32=4"`` -> ``{8: 1, 16: 2, 32: 4}``."""
    out = {}
    for part in spec.split(","):
        band, _, tier = part.strip().partition("=")
        if not tier:
            raise SystemExit(f"--map expects BAND=TIER, got {spec!r}")
        out[int(band)] = int(tier)
    return out


def confusion(pairs, rows, cols) -> list:
    """``pairs`` of (row, col) -> a rows-by-cols count matrix."""
    matrix = [[0] * len(cols) for _ in rows]
    index = {c: i for i, c in enumerate(cols)}
    for r, c in pairs:
        matrix[rows.index(r)][index[c]] += 1
    return matrix


def dial_accuracy(matrix: list, expected: list) -> float:
    """Share of answers on the tier each band was taught. ``expected[i]`` is
    the column band ``i`` should land in; a random dial scores 1/tiers."""
    hit = sum(matrix[i][expected[i]] for i in range(len(matrix)))
    return hit / max(1, sum(sum(row) for row in matrix))


@torch.no_grad()
def answer_at(model, tokenizer, prompt: str, depth: int, max_new: int) -> str:
    """The field's greedy answer at ``depth`` settling steps (the
    generator's ``steps`` dial), ended at the end token and cut there."""
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    eos = tokenizer.token_to_id("<|eos|>")
    out = model.generate(torch.tensor([ids]), max_new_tokens=max_new,
                         temperature=0.0, top_k=None, repetition_penalty=1.0,
                         seed=0, steps=depth, stop_ids=[eos])[0, len(ids):].tolist()
    return tokenizer.decode(out[:out.index(eos)] if eos in out else out)


@torch.no_grad()
def capped_ppl(model, windows, depth: int, cap: float = CAP) -> float:
    """Capped perplexity of ``windows`` (a list of (x, y) token lists) at one
    depth, on whatever device the model is on."""
    device = next(model.parameters()).device
    total, n = 0.0, 0
    for x, y in windows:
        logits = model(torch.tensor([x], device=device), steps=depth)[0]
        nll = F.cross_entropy(logits, torch.tensor(y, device=device),
                              reduction="none")
        total += nll.clamp(max=cap).sum().item()
        n += nll.numel()
    return math.exp(total / max(n, 1))


def holdout_windows(garden: str, tier: int, seq_len: int, n: int) -> list:
    from nca_lm.data_pipeline import ShardDataset
    directory = os.path.join(garden, f"tier{tier}", "holdout")
    ds = ShardDataset(sorted(glob.glob(os.path.join(directory, "shard_*.npy"))),
                      seq_len=seq_len)
    step = max(1, len(ds) // n)
    return [(ds[i][0].tolist(), ds[i][1].tolist()) for i in range(0, len(ds), step)][:n]


def training_prompts(garden: str) -> list:
    """The corpus's training prompts, told back from its manifest: what
    the field was taught, where the holdout shows what it generalised."""
    from nca_lm import tiers as corpus
    with open(os.path.join(garden, "tiers.json")) as f:
        manifest = json.load(f)
    counts = manifest["prompts"]
    total = counts["train"] + counts["holdout"]
    return corpus.split_prompts(total, manifest["seed"],
                                counts["holdout"] / total)[1]


def table(title: str, matrix: list, rows, cols, cell=str) -> None:
    print(f"{title}")
    print(f"{'band':>6} | " + " ".join(f"{c:>8}" for c in cols))
    for r, row in zip(rows, matrix):
        print(f"{r:>6} | " + " ".join(f"{cell(v):>8}" for v in row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--garden", required=True, help="the tier corpus directory")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--bands", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--map", default="8=1,16=2,32=4", help="BAND=TIER per band")
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--windows", type=int, default=48)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", choices=("holdout", "train"), default="holdout",
                    help="held-out prompts (default), or the training prompts "
                         "told back from the corpus's seed: what the field "
                         "was taught, as against what it generalised")
    ap.add_argument("--json", default=None, help="write the report to this file")
    args = ap.parse_args()

    from generate import load_model
    from nca_lm import tiers as corpus
    tokenizer_path = args.tokenizer or os.path.join(args.garden, "tokenizer.json")
    model, tokenizer = load_model(args.model, device=args.device,
                                  tokenizer_path=tokenizer_path)
    mapping = parse_map(args.map)
    tiers = sorted(mapping.values())
    if args.split == "train":
        prompts, which = training_prompts(args.garden), "training prompts"
    else:
        prompts = corpus.load_prompts(os.path.join(args.garden, "holdout_prompts.jsonl"))
        which = "held-out prompts"
    step = max(1, len(prompts) // args.prompts)
    prompts = prompts[::step][:args.prompts]
    print(f"{model.arch}, clock {'yes' if getattr(model, 'clock', None) is not None else 'no'},"
          f" {len(prompts)} {which}, {args.device}")

    pairs, counts, exact = [], {b: [] for b in args.bands}, {b: 0 for b in args.bands}
    for p in prompts:
        for band in args.bands:
            text = answer_at(model, tokenizer, p["prompt"], band, args.max_new)
            said = count_sentences(text)
            counts[band].append(said)
            pairs.append((band, tier_for_count(said, tiers)))
            # the tier's own answer, word for word, is the strictest reading
            if text.strip() == p["answers"][mapping[band]].strip():
                exact[band] += 1

    matrix = confusion(pairs, args.bands, tiers)
    taught = [tiers.index(mapping[b]) for b in args.bands]
    print()
    print("Sentences said at each band (the prompt never names a tier):")
    for b in args.bands:
        said = counts[b]
        own = sum(1 for n in said if n == mapping[b]) / len(said)
        print(f"  T{b:<3} taught tier {mapping[b]}: {sum(said) / len(said):5.2f} on average,"
              f" range {min(said)}-{max(said)}, {own:5.1%} said exactly {mapping[b]}")
    print()
    table(f"Tier read from the answer (rows: band, taught tier "
          f"{[mapping[b] for b in args.bands]})", matrix, args.bands, tiers,
          cell=lambda v: f"{v}")
    print(f"dial accuracy {dial_accuracy(matrix, taught):.1%} (chance "
          f"{1 / len(tiers):.0%}); "
          + "exact-answer " + ", ".join(f"T{b} {exact[b] / len(prompts):.1%}"
                                        for b in args.bands))
    print()
    for prompt, answer in ((prompts[0]["prompt"], prompts[0]["answers"]),
                           (prompts[len(prompts) // 2]["prompt"],
                            prompts[len(prompts) // 2]["answers"])):
        print(f"{prompt!r}")
        for band in args.bands:
            print(f"  T{band:<3} [{answer[mapping[band]]}]  said: "
                  f"{answer_at(model, tokenizer, prompt, band, args.max_new)!r}")

    print()
    cross = [[capped_ppl(model, holdout_windows(args.garden, t, args.seq_len,
                                                args.windows), band)
              for t in tiers] for band in args.bands]
    table("Capped perplexity: each band on each tier's holdout (lower is better)",
          cross, args.bands, tiers, cell=lambda v: f"{v:8.2f}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"model": args.model, "map": mapping, "prompts": len(prompts),
                       "split": args.split,
                       "sentences": {str(b): counts[b] for b in args.bands},
                       "confusion": matrix, "tiers": tiers,
                       "dial_accuracy": dial_accuracy(matrix, taught),
                       "exact": {str(b): exact[b] for b in args.bands},
                       "cross_ppl": cross}, f, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
