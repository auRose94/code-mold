"""Train an NCA-LM on a corpus.

Usage:
    python train.py [--vocab 4096] [--d-model 128] [--hidden 128]
                    [--radius 8] [--steps 12] [--seq-len 256]
                    [--epochs 5] [--lr 3e-4] [--batch 16]
"""

import argparse
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from nca_lm.data import (DATA_DIR, SlidingWindowDataset, download_corpus,
                         train_tokenizer)
from nca_lm.model import NCA_LM

CHECKPOINT_PATH = os.path.join(DATA_DIR, "checkpoint.pt")
COMPLETE_MARKER = os.path.join(DATA_DIR, "TRAINING_COMPLETE")


def atomic_save(obj, path: str) -> None:
    """Crash-safe save: write to a temp file, then atomically replace.

    A reboot mid-save can never corrupt the previous checkpoint.
    """
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_params(m: NCA_LM) -> int:
    return sum(p.numel() for p in m.parameters())


def train(args):
    device = get_device()
    torch.manual_seed(args.seed)

    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    # --- data ---
    if args.only_distilled:
        # SFT mode: train only on distilled pairs, packed into one stream.
        import json as _json
        from nca_lm.code_data import TASK_PREFIX, SOLUTION_HEADER
        chunks = []
        with open(args.only_distilled, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = _json.loads(line)
                chunks.append(f"{TASK_PREFIX}{rec['task']}\n"
                              f"{SOLUTION_HEADER}\n{rec['code']}\n")
        text = "\n\n".join(chunks)
        print(f"SFT mode: {len(chunks):,} distilled pairs, "
              f"{len(text):,} chars")
    elif args.corpus == "code":
        from nca_lm.code_data import load_or_build_corpus
        project_root = os.path.dirname(os.path.abspath(__file__))
        extra = [os.path.join(project_root, p) for p in
                 ("train.py", "generate.py", "agent.py", "viz.py",
                  "nca_lm/core.py", "nca_lm/model.py", "nca_lm/data.py",
                  "nca_lm/code_data.py")]
        cache = ("code_corpus-w4-sp.txt" if args.expand_code
                 else "code_corpus-w4.txt")
        text = load_or_build_corpus(
            os.path.join(DATA_DIR, cache),
            extra_files=extra,
            distilled_path=args.distilled,
            include_site_packages=args.expand_code)
        print(f"code corpus: {len(text):,} chars")
    else:
        text = download_corpus()
        print(f"corpus: {len(text):,} chars")

    tok_path = os.path.join(DATA_DIR, f"bpe-{args.vocab}.json")
    if os.path.exists(tok_path):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)
        print(f"tokenizer: loaded {tok_path}")
    else:
        tok = train_tokenizer(text, vocab_size=args.vocab, path=tok_path)
        print(f"tokenizer: trained, vocab={tok.get_vocab_size():,}")

    ids = torch.tensor(tok.encode(text).ids, dtype=torch.long)
    print(f"tokens: {len(ids):,}")

    # Hold out the tail 5% as validation.
    split = int(len(ids) * 0.95)
    train_ids, val_ids = ids[:split], ids[split:]

    ds = SlidingWindowDataset(train_ids, seq_len=args.seq_len, stride=args.seq_len)
    vds = SlidingWindowDataset(val_ids, seq_len=args.seq_len, stride=args.seq_len)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=args.batch, shuffle=True,
        num_workers=2, pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    vdl = torch.utils.data.DataLoader(
        vds, batch_size=args.batch, shuffle=False,
        num_workers=2, pin_memory=(device.type == "cuda"), drop_last=False,
    )
    print(f"train windows: {len(ds):,}  val windows: {len(vds):,}  batch: {args.batch}")

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        total, n = 0.0, 0
        for x, y in vdl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            total += loss.item() * len(x)
            n += len(x)
        model.train()
        return total / max(n, 1)

    # --- model ---
    if args.arch == "attn":
        from nca_lm.looped_model import LoopedLM
        model = LoopedLM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            n_heads=4, n_loops=max(1, args.steps), dropout=args.dropout,
            seed=args.seed,
        )
    elif args.arch == "field2d-attn":
        from nca_lm.model_2d_attn import NCA2DAttn_LM
        model = NCA2DAttn_LM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            grid_width=args.grid_width, n_steps=max(1, args.steps),
            dropout=args.dropout, seed=args.seed,
        )
    elif args.arch == "field3d":
        from nca_lm.model_3d import NCA3D_LM
        model = NCA3D_LM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            grid_width=args.grid_width, grid_height=args.grid_height,
            n_steps=max(1, args.steps), dropout=args.dropout,
            seed=args.seed,
        )
    elif args.arch == "field3d-attn":
        from nca_lm.model_3d_attn import NCA3DAttn_LM
        model = NCA3DAttn_LM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            grid_width=args.grid_width, grid_height=args.grid_height,
            n_steps=max(1, args.steps), dropout=args.dropout,
            seed=args.seed,
        )
    elif args.arch == "field2d":
        from nca_lm.model_2d import NCA2D_LM
        model = NCA2D_LM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            grid_width=args.grid_width, n_steps=max(1, args.steps),
            dropout=args.dropout, seed=args.seed,
        )
    else:
        model = NCA_LM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            radius=args.radius, n_steps=args.steps, dropout=args.dropout,
            seed=args.seed,
        )
    model.to(device)
    arch_desc = {
        "attn": f"arch=attn loops={args.steps} heads=4",
        "field2d-attn": (f"arch=field2d-attn grid_width={args.grid_width} "
                         f"steps={args.steps} +attention-hop"),
        "field3d": (f"arch=field3d grid={args.grid_width}x{args.grid_height} "
                    f"steps={args.steps} (reach ~{args.steps * args.grid_width * args.grid_height} tokens)"),
        "field3d-attn": (f"arch=field3d-attn grid={args.grid_width}x{args.grid_height} "
                         f"steps={args.steps} +attention-hop "
                         f"(reach ~{args.steps * args.grid_width * args.grid_height} tokens)"),
        "field2d": (f"arch=field2d grid_width={args.grid_width} "
                    f"steps={args.steps} "
                    f"(reach ~{args.steps * args.grid_width} tokens)"),
    }.get(args.arch, f"arch=field radius={args.radius} steps={args.steps}")
    print(f"model params: {count_params(model):,}")
    print(f"architecture: d_model={args.d_model} hidden={args.hidden} {arch_desc}")

    # --- resume/fresh handling (before anything expensive) ---
    if args.fresh:
        for p in (CHECKPOINT_PATH, COMPLETE_MARKER):
            if os.path.exists(p):
                os.remove(p)
        print("fresh start: removed checkpoint + completion marker")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    if args.optim8bit:
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr,
                                      weight_decay=0.01)
            print("optimizer: AdamW8bit (bitsandbytes)")
        except ImportError:
            print("bitsandbytes not installed; falling back to fp32 AdamW")
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(dl),
        pct_start=0.1, anneal_strategy="cos",
    )
    bf16_enabled = args.bf16 and device.type == "cuda"
    if bf16_enabled:
        print("precision: bf16 autocast")

    # --- resume: continue from the crash-safe checkpoint if present ---
    start_epoch, steps_into_epoch = 0, 0
    step, best_val, patience_count = 0, float("inf"), 0
    best_state = None
    if args.resume and os.path.exists(CHECKPOINT_PATH):
        ck = torch.load(CHECKPOINT_PATH, map_location=device,
                        weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"]
        steps_into_epoch = ck["steps_into_epoch"]
        step = ck["global_step"]
        best_val = ck["best_val"]
        best_state = ck["best_state"]
        patience_count = ck["patience_count"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        print(f"resumed: epoch {start_epoch + 1}, {steps_into_epoch} batches "
              f"in, global step {step}, best val {best_val:.4f}")
    elif args.init_from and os.path.exists(args.init_from):
        ckpt = torch.load(args.init_from, map_location=device,
                          weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"initialized from {args.init_from} "
              f"(teacher val {ckpt.get('best_val', '?')})")

    # --- train ---
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        # Deterministic shuffle per epoch: identical order across restarts,
        # which is what makes mid-epoch batch skipping exact.
        g = torch.Generator()
        g.manual_seed(args.seed + epoch)
        dl.generator = g
        dl_iter = iter(dl)
        if epoch == start_epoch and steps_into_epoch:
            for _ in range(steps_into_epoch):
                next(dl_iter, None)
            print(f"  skipped {steps_into_epoch} batches (resume)",
                  flush=True)
        total_loss = 0.0
        epoch_batches = 0
        for x, y in dl_iter:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=bf16_enabled):
                logits = model(x)                       # (B, L, V)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += loss.item()
            step += 1
            epoch_batches += 1
            steps_into_epoch += 1
            if step % 50 == 0:
                ppl = math.exp(min(loss.item(), 20))
                print(f"  step {step:>6}  loss {loss.item():.4f}  ppl {ppl:.1f}  "
                      f"lr {sched.get_last_lr()[0]:.2e}  "
                      f"({time.time()-t0:.0f}s)", flush=True)
            if args.save_every and step % args.save_every == 0:
                atomic_save({
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "epoch": epoch, "steps_into_epoch": steps_into_epoch,
                    "global_step": step, "best_val": best_val,
                    "best_state": best_state,
                    "patience_count": patience_count,
                    "torch_rng": torch.get_rng_state(),
                }, CHECKPOINT_PATH)

        epoch_loss = total_loss / max(len(dl), 1)
        steps_into_epoch = 0
        val_loss = evaluate()
        print(f"epoch {epoch+1}/{args.epochs}  train loss {epoch_loss:.4f}  "
              f"val loss {val_loss:.4f}  "
              f"ppl {math.exp(min(val_loss, 20)):.1f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

        # Early stopping + best-checkpoint tracking (best_state on CPU).
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"early stop at epoch {epoch+1} "
                      f"(best val {best_val:.4f})")
                break

        # Epoch-boundary checkpoint: resume point for the NEXT epoch.
        atomic_save({
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "epoch": epoch + 1, "steps_into_epoch": 0,
            "global_step": step, "best_val": best_val,
            "best_state": best_state,
            "patience_count": patience_count,
            "torch_rng": torch.get_rng_state(),
        }, CHECKPOINT_PATH)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"restored best checkpoint (val {best_val:.4f})")

    # --- save ---
    out = args.out or os.path.join(DATA_DIR, "model.pt")
    atomic_save({
        "state_dict": model.state_dict(),
        "config": vars(args),
        "vocab_size": tok.get_vocab_size(),
        "best_val": best_val,
    }, out)
    tok.save(os.path.join(DATA_DIR, "final-tokenizer.json"))
    with open(COMPLETE_MARKER, "w") as f:
        f.write(f"best val {best_val:.4f}\n")
    print(f"saved model -> {out}  (best val loss {best_val:.4f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", choices=["books", "code"], default="books")
    p.add_argument("--arch", choices=["field", "attn", "field2d", "field2d-attn",
                                      "field3d", "field3d-attn"], default="field")
    p.add_argument("--grid-width", type=int, default=64,
                   help="2D/3D wrapped-grid width")
    p.add_argument("--grid-height", type=int, default=8,
                   help="3D wrapped-grid height (arch=field3d)")
    p.add_argument("--distilled", type=str, default=None,
                   help="JSONL of distilled task/code pairs to append")
    p.add_argument("--expand-code", action="store_true",
                   help="harvest installed-package sources into the code corpus")
    p.add_argument("--only-distilled", type=str, default=None,
                   help="SFT mode: train only on these pairs")
    p.add_argument("--init-from", type=str, default=None,
                   help="checkpoint to initialize weights from (SFT)")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--radius", type=int, default=8)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--out", type=str, default=None,
                   help="checkpoint path (default data/model.pt)")
    p.add_argument("--resume", action="store_true",
                   help="continue from data/checkpoint.pt if present")
    p.add_argument("--fresh", action="store_true",
                   help="delete checkpoint + completion marker at start")
    p.add_argument("--save-every", type=int, default=500,
                   help="mid-epoch checkpoint interval in steps (0=off)")
    p.add_argument("--bf16", action="store_true",
                   help="bf16 autocast (NVIDIA tensor cores)")
    p.add_argument("--optim8bit", action="store_true",
                   help="bitsandbytes AdamW8bit (smaller optimizer states)")
    p.add_argument("--seed", type=int, default=0)
    train(p.parse_args())