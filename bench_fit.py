"""Fit benchmark: can a given field shape train on this GPU at all?

Mirrors the trainer's step exactly — bf16 autocast, cross-entropy, backward,
gradient clipping, 8-bit AdamW, optional activation checkpointing — on
random tokens for N steps, then reports peak memory and steady-state step
time. Random tokens measure memory and speed, not learning.

A step that stalls far past its running median is reported and the process
exits hard: a wedged GPU context never returns, and a benchmark that hangs is
worse than no benchmark.

Usage: python3 bench_fit.py --arch field3d-attn --d-model 2048 --hidden 30720 \\
           --seq-len 1024 --batch 4 --iters 300 --grad-checkpoint
"""

import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F


def stall_limit(times: list, factor: float = 12.0, floor: float = 20.0) -> float:
    """Seconds after which the current step counts as stalled.

    Until three steps are timed there is no median to compare with, and a
    deep-band step legitimately takes a minute: only a quarter of an hour
    counts as wedged.
    """
    if len(times) < 3:
        return 900.0
    return max(floor, factor * statistics.median(times[-30:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="field3d-attn")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--d-model", type=int, required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--grid-width", type=int, default=32)
    ap.add_argument("--grid-height", type=int, default=8)
    ap.add_argument("--grid-depth", type=int, default=4,
                    help="4D only: cells per column of a layer")
    ap.add_argument("--grid-layers", type=int, default=2, help="4D only")
    ap.add_argument("--experts", type=int, default=8,
                    help="field2d-attn-moe only: experts in the rule mixture")
    ap.add_argument("--top-k", type=int, default=1,
                    help="field2d-attn-moe only: experts routed per cell")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--ckpt-segment", type=int, default=1,
                    help="with --grad-checkpoint: steps recomputed per segment")
    args = ap.parse_args()

    import bitsandbytes as bnb
    import tsweep

    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = {"vocab": args.vocab, "d_model": args.d_model, "hidden": args.hidden,
           "grid_width": args.grid_width, "grid_height": args.grid_height,
           "grid_depth": args.grid_depth, "grid_layers": args.grid_layers,
           "experts": args.experts, "top_k": args.top_k,
           "dropout": 0.05, "seed": 0}
    model = tsweep.build_model(args.arch, cfg, args.steps).to(device)
    model.grad_checkpoint = args.grad_checkpoint
    model.ckpt_segment = args.ckpt_segment
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    grid = (f"{args.grid_width}x{args.grid_height}x{args.grid_depth}x{args.grid_layers}"
            if args.arch == "field4d-attn" else f"{args.grid_width}x{args.grid_height}")
    print(f"arch={args.arch} D={args.d_model} H={args.hidden} params={n_params:,} "
          f"grid={grid} seq={args.seq_len} batch={args.batch} T={args.steps} "
          f"grad_checkpoint={args.grad_checkpoint} segment={args.ckpt_segment}",
          flush=True)

    opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for i in range(args.iters):
        x = torch.randint(0, args.vocab, (args.batch, args.seq_len), device=device)
        y = torch.randint(0, args.vocab, (args.batch, args.seq_len), device=device)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        limit = stall_limit(times[-30:])
        if dt > limit:
            print(f"STALL: step {i} took {dt:.0f}s (limit {limit:.0f}s) — "
                  f"GPU context appears wedged; exiting hard", flush=True)
            os._exit(3)
        times.append(dt)
        losses.append(loss.item())
        if i % 50 == 0 or i == args.iters - 1:
            print(f"  step {i:>4}  loss {losses[-1]:9.3f}  {dt:6.2f}s  "
                  f"peak {torch.cuda.max_memory_reserved() / 2**30:5.2f} GB",
                  flush=True)

    steady = times[args.warmup:]
    tok_s = args.batch * args.seq_len / statistics.median(steady)
    result = {
        "arch": args.arch, "d_model": args.d_model, "hidden": args.hidden,
        "params": n_params, "seq_len": args.seq_len, "batch": args.batch,
        "steps": args.steps, "grad_checkpoint": args.grad_checkpoint,
        "ckpt_segment": args.ckpt_segment, "grid": grid,
        "iters": args.iters,
        "median_s_per_step": round(statistics.median(steady), 4),
        "tokens_per_s": round(tok_s),
        "days_per_805M": round(805.37e6 / tok_s / 86400, 2),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "device": torch.cuda.get_device_name(),
        "loss_first": round(losses[0], 3), "loss_last": round(losses[-1], 3),
        "loss_finite": all(l == l for l in losses),
    }
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    sys.exit(main())
