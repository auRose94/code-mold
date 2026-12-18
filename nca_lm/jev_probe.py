"""Are the cells' answers about themselves worth leaning on?

On each tier's holdout windows the headed field is settled shallow and
deep, and every cell is asked whether its next-token prediction will be
right. Three readings. The head's calibration: accuracy, expected
calibration error and Brier score, beside the token accuracy it is judging.
Its selective risk: over the positions it claims at each threshold, how
many there are and how often it is wrong there. The gated readout
(``nca_lm.jev.gated_logits``: the shallow field where it claims its
prediction, the deep one everywhere else) against either field alone and
against a gate that knows the answer. The stop and tier heads are read
alongside, for calibration only. ``--dial`` reads the dial itself: the
sentences each band says when the turn ends at the end token, and when it
ends where the stop head says it does.

    python3 -m nca_lm.jev_probe data/tiers/model-jev.pt --garden data/tiers
    python3 -m nca_lm.jev_probe data/tiers/model-jev.pt --garden data/tiers \\
        --tiers --dial
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from nca_lm import jev  # noqa: E402
from nca_lm.tier_probe import holdout_windows  # noqa: E402

CAP = 20.0  # nats; the trainer's capped score
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def token_nll(logits: torch.Tensor, y: torch.Tensor, cap: float = CAP) -> torch.Tensor:
    """Each position's next-token loss, capped where the trainer caps it."""
    flat = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                           reduction="none")
    return flat.clamp(max=cap).reshape(y.shape)


def selective(p_true: torch.Tensor, correct: torch.Tensor,
              thresholds=THRESHOLDS) -> list:
    """``(threshold, coverage, risk)`` per threshold: the share of positions
    the head claims, and how often it is wrong among them."""
    out = []
    for threshold in thresholds:
        claimed = p_true >= threshold
        risk = (1 - correct[claimed].float().mean().item()) if claimed.any() else 1.0
        out.append((threshold, claimed.float().mean().item(), risk))
    return out


def gate_table(shallow_logits, shallow_right, deep_logits, y, ok_shallow,
               thresholds=THRESHOLDS, cap: float = CAP) -> dict:
    """Capped mean loss of each readout: the shallow field alone, the deep
    field alone, the gated one at each threshold, and a gate that knows
    where the shallow field is right (no honest gate can beat it).
    ``shallow_right`` is the shallow field's ``right`` distribution."""
    nll_shallow, nll_deep = token_nll(shallow_logits, y, cap), token_nll(deep_logits, y, cap)
    gated = {t: token_nll(jev.gated_logits(shallow_logits, shallow_right, deep_logits, t),
                          y, cap).mean().item() for t in thresholds}
    return {"shallow": nll_shallow.mean().item(), "deep": nll_deep.mean().item(),
            "gated": gated,
            "oracle": torch.where(ok_shallow, nll_shallow, nll_deep).mean().item()}


def stop_at(p_stop: list, threshold: float) -> int:
    """How many generated tokens the stop head lets through: up to and
    including the first position where it says the turn ends next."""
    for i, p in enumerate(p_stop):
        if p >= threshold:
            return i + 1
    return len(p_stop)


@torch.no_grad()
def trace(model, tokenizer, prompt: str, depth: int, max_new: int) -> list:
    """The field's greedy answer at ``depth`` as it forms, each generated
    token with what its cell's heads said at the time. Nothing stops the
    answer, so what follows an end token is seen too."""
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    device = next(model.parameters()).device
    rows = []
    for _ in range(max_new):
        logits, states = model.forward_states(torch.tensor([ids], device=device),
                                              steps=depth)
        heads = model.decisions(states[:, -1:])
        token = int(logits[0, -1].argmax())
        rows.append({"token": token,
                     "p_stop": heads["stop"].softmax(-1)[0, 0, jev.TRUE].item(),
                     "p_right": heads["right"].softmax(-1)[0, 0, jev.TRUE].item()})
        ids.append(token)
    return rows


def dial_report(traces: dict, tokenizer, eos: int, taught: dict,
                thresholds=(0.5, 0.7, 0.9)) -> dict:
    """Sentences each band says when the turn ends at the end token, and
    when it ends where the stop head says so. ``traces`` is
    ``{band: [rows per prompt]}``; ``taught`` maps a band to its tier.

    A turn that never ended before the trace ran out is not exact, whatever
    it had said by then: an answer cut off after its fourth sentence is not
    an answer of four."""
    from nca_lm.tier_probe import count_sentences

    def sentences(tokens):
        return count_sentences(tokenizer.decode(tokens))

    ways = {"end token": None, **{f"stop head {t:.1f}": t for t in thresholds}}
    out = {}
    for name, threshold in ways.items():
        out[name] = {}
        for band, per_prompt in traces.items():
            counts, ended = [], []
            for rows in per_prompt:
                tokens = [r["token"] for r in rows]
                if threshold is None:
                    ended.append(eos in tokens)
                    kept = tokens[:tokens.index(eos)] if ended[-1] else tokens
                else:
                    n = stop_at([r["p_stop"] for r in rows], threshold)
                    ended.append(n < len(tokens))
                    kept = tokens[:n]
                counts.append(sentences(kept))
            exact = [c == taught[band] and e for c, e in zip(counts, ended)]
            out[name][band] = {"sentences": counts, "ended": ended,
                               "mean": sum(counts) / len(counts),
                               "ended_share": sum(ended) / len(ended),
                               "exact": sum(exact) / len(exact)}
    return out


def band_gardens(path: str) -> dict:
    """The checkpoint's ``{tier: rank of its band}``: what its tier head
    was taught to answer for a window of that tier's garden."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    gardens = ckpt["config"].get("band_garden") or []
    bands = sorted(int(spec.partition("=")[0]) for spec in gardens)
    return {int(os.path.basename(spec.partition("=")[2]).replace("tier", "")):
            bands.index(int(spec.partition("=")[0])) for spec in gardens}


@torch.no_grad()
def read_tier(model, windows, shallow: int, deep: int, tier: int | None,
              stop_ids: list) -> dict:
    """Everything this probe reports, for one tier's windows."""
    device = next(model.parameters()).device
    x = torch.tensor([w[0] for w in windows], device=device)
    y = torch.tensor([w[1] for w in windows], device=device)
    out = {"n": y.numel()}
    for name, depth in (("shallow", shallow), ("deep", deep)):
        logits, states = model.forward_states(x, steps=depth)
        heads = model.decisions(states)
        out[name] = {
            "logits": logits, "heads": heads,
            "ok": logits.argmax(-1) == y,
            "right": heads["right"].softmax(-1),
            "p_true": heads["right"].softmax(-1)[..., jev.TRUE],
        }
    labels = {"right": jev.right_labels(out["shallow"]["logits"], y),
              "stop": jev.stop_labels(y, stop_ids),
              "tier": jev.tier_labels(y, tier)}
    for name in ("shallow", "deep"):
        judged = labels["right"] if name == "shallow" else \
            jev.right_labels(out["deep"]["logits"], y)
        out[name]["scores"] = jev.head_scores(
            out[name]["heads"], labels | {"right": judged})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--garden", required=True, help="the tier corpus directory")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tiers", nargs="*", type=int, default=[2, 4],
                    help="whose holdout windows to read the heads on (none: "
                         "only the dial)")
    ap.add_argument("--shallow", type=int, default=8)
    ap.add_argument("--deep", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--windows", type=int, default=48)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default=None, help="write the report to this file")
    ap.add_argument("--dial", action="store_true",
                    help="also read the dial: sentences each band says when the "
                         "turn ends at the end token, and where the stop head "
                         "says it ends")
    ap.add_argument("--bands", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--map", default="8=1,16=2,32=4", help="BAND=TIER per band")
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--max-new", type=int, default=48)
    args = ap.parse_args()

    from generate import load_model
    tokenizer_path = args.tokenizer or os.path.join(args.garden, "tokenizer.json")
    model, tokenizer = load_model(args.model, device=args.device,
                                  tokenizer_path=tokenizer_path)
    taught = band_gardens(args.model)
    stop_ids = [i for i in (tokenizer.token_to_id("<|im_end|>"),
                            tokenizer.token_to_id("<|eos|>")) if i is not None]
    shallow, deep = args.shallow, args.deep
    print(f"{model.arch}, clock {'yes' if getattr(model, 'clock', None) is not None else 'no'},"
          f" heads {list(model.head_names)}, shallow T{shallow}, deep T{deep}, {args.device}")

    report = {}
    for tier in args.tiers:
        windows = holdout_windows(args.garden, tier, args.seq_len, args.windows)
        r = read_tier(model, windows, shallow, deep, taught.get(tier), stop_ids)
        s, d = r["shallow"], r["deep"]
        print()
        print(f"tier {tier} holdout: {len(windows)} windows, {r['n']:,} cells"
              + (f", tier head taught {taught[tier]}" if tier in taught else ""))
        print(f"  token accuracy   T{shallow} {s['ok'].float().mean():.3f}   "
              f"T{deep} {d['ok'].float().mean():.3f}")
        for name in ("shallow", "deep"):
            print(f"  {name:<7} heads   {jev.scores_str(r[name]['scores'])}")
        print(f"  the shallow field by its own word: positions it claims, and how often it is wrong there")
        for threshold, coverage, risk in selective(s["p_true"], s["ok"]):
            print(f"    sure of {threshold:.2f}: covers {coverage:6.1%}, wrong {risk:6.2%}")
        gate = gate_table(s["logits"], s["right"], d["logits"],
                          torch.tensor([w[1] for w in windows],
                                       device=s["ok"].device), s["ok"])
        print(f"  capped mean loss: T{shallow} alone {gate['shallow']:.3f}, "
              f"T{deep} alone {gate['deep']:.3f}, "
              + "  ".join(f"gated {t:.2f} {v:.3f}" for t, v in gate["gated"].items())
              + f",  a gate that knows {gate['oracle']:.3f}")
        report[str(tier)] = {
            "windows": len(windows), "cells": r["n"],
            "token_accuracy": {"shallow": s["ok"].float().mean().item(),
                               "deep": d["ok"].float().mean().item()},
            "heads": {name: r[name]["scores"] for name in ("shallow", "deep")},
            "selective": selective(s["p_true"], s["ok"]),
            "gate": {**gate, "gated": {str(t): v for t, v in gate["gated"].items()}},
        }
    dial = None
    if args.dial:
        from nca_lm import tiers as corpus
        from nca_lm.tier_probe import parse_map
        mapping = parse_map(args.map)
        prompts = corpus.load_prompts(os.path.join(args.garden, "holdout_prompts.jsonl"))
        step = max(1, len(prompts) // args.prompts)
        prompts = prompts[::step][:args.prompts]
        traces = {band: [trace(model, tokenizer, p["prompt"], band, args.max_new)
                         for p in prompts] for band in args.bands}
        dial = dial_report(traces, tokenizer, tokenizer.token_to_id("<|eos|>"), mapping)
        print()
        print(f"The dial by {len(prompts)} held-out prompts, {args.max_new} tokens at most: "
              "sentences said, how often exactly the taught count with the turn "
              "ended, and how often the turn ended at all")
        print("  " + " " * 14 + "".join(f"| T{b}: taught {mapping[b]}              "
                                        for b in args.bands))
        for name, per_band in dial.items():
            cells = "".join(f"| {per_band[b]['mean']:5.2f}, {per_band[b]['exact']:6.1%} "
                            f"({per_band[b]['ended_share']:4.0%} ended)"
                            for b in args.bands)
            hit = sum(sum(c == mapping[b] and e for c, e in
                          zip(per_band[b]["sentences"], per_band[b]["ended"]))
                      for b in args.bands)
            said = sum(len(per_band[b]["sentences"]) for b in args.bands)
            print(f"  {name:<14}{cells}| on the taught tier {hit / said:.1%}")
    if args.json:
        dial = dial and {name: {str(b): v for b, v in per_band.items()}
                         for name, per_band in dial.items()}
        with open(args.json, "w") as f:
            json.dump({"model": args.model, "shallow": shallow, "deep": deep,
                       "tiers": report, "dial": dial}, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
