"""T-sweep: does settling depth starve or feed the code mold?

For each checkpoint, rebuild the same architecture with different settling
depths T (all weights identical), then measure held-out perplexity and
generation repetition at each T. Three outcomes, all informative:
  - ppl improves past trained T  -> the mold is time-starved (Rose's thesis)
  - ppl degrades past trained T  -> states over-amplify (mismatch)
  - flat                          -> settling depth isn't the constraint

Usage: python3 tsweep.py [--models m1.pt m2.pt ...] [--out data/tsweep.json]
"""

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

from nca_lm.data import SlidingWindowDataset

DEFAULT_MODELS = [
    "data/model-code-v2.pt",     # 1D field
    "data/model-2d-ab.pt",       # 2D field
    "data/model-3d-ab.pt",       # 3D field
    "data/model-2d-attn-ab.pt",  # 2D + attention hop
    "data/model-8m-pretrain.pt",  # 3D + attention hop, 8M
]
T_VALUES = [4, 8, 16, 32, 64, 128]


def build_model(arch: str, cfg: dict, n_steps: int):
    """Rebuild any arch with an overridden settling depth."""
    vocab = cfg["vocab"]
    kw = dict(d_model=cfg["d_model"], hidden=cfg["hidden"],
              dropout=cfg.get("dropout", 0.0), seed=cfg.get("seed", 0))

    if arch == "field":
        from nca_lm.model import NCA_LM
        return NCA_LM(vocab_size=vocab, n_steps=n_steps,
                      radius=cfg.get("radius", 8), **kw)
    if arch == "attn":
        from nca_lm.looped_model import LoopedLM
        return LoopedLM(vocab_size=vocab, n_loops=n_steps,
                        n_heads=cfg.get("n_heads", 4), **kw)
    if arch == "field2d":
        from nca_lm.model_2d import NCA2D_LM
        return NCA2D_LM(vocab_size=vocab, n_steps=n_steps,
                        grid_width=cfg.get("grid_width", 64), **kw)
    if arch == "field2d-attn":
        from nca_lm.model_2d_attn import NCA2DAttn_LM, bands_from_config
        return NCA2DAttn_LM(vocab_size=vocab, n_steps=n_steps,
                            grid_width=cfg.get("grid_width", 64),
                            clock=cfg.get("clock", 0),
                            clock_read=cfg.get("clock_read", False),
                            band_depths=bands_from_config(cfg), **kw)
    if arch == "field2d-attn-moe":
        from nca_lm.model_2d_attn_moe import NCA2DAttnMoE_LM
        return NCA2DAttnMoE_LM(vocab_size=vocab, n_steps=n_steps,
                               grid_width=cfg.get("grid_width", 64),
                               experts=cfg.get("experts", 8),
                               top_k=cfg.get("top_k", 1), **kw)
    if arch == "field2d-attn-jev":
        from nca_lm.model_2d_attn import bands_from_config
        from nca_lm.model_2d_attn_jev import DEFAULT_HEADS, NCA2DAttnJev_LM
        return NCA2DAttnJev_LM(
            vocab_size=vocab, n_steps=n_steps, grid_width=cfg.get("grid_width", 64),
            clock=cfg.get("clock", 0), clock_read=cfg.get("clock_read", False),
            band_depths=bands_from_config(cfg),
            heads=[h for h in cfg.get("heads", "").split(",") if h]
                or list(DEFAULT_HEADS),
            tiers=cfg.get("tiers", 0) or 2, head_kind=cfg.get("head_kind", "brier"), **kw)
    if arch == "field3d":
        from nca_lm.model_3d import NCA3D_LM
        return NCA3D_LM(vocab_size=vocab, n_steps=n_steps,
                        grid_width=cfg.get("grid_width", 32),
                        grid_height=cfg.get("grid_height", 8), **kw)
    if arch == "field3d-attn":
        from nca_lm.model_3d_attn import NCA3DAttn_LM
        return NCA3DAttn_LM(vocab_size=vocab, n_steps=n_steps,
                            grid_width=cfg.get("grid_width", 32),
                            grid_height=cfg.get("grid_height", 8), **kw)
    if arch == "field4d":
        from nca_lm.model_4d import NCA4D_LM
        return NCA4D_LM(vocab_size=vocab, n_steps=n_steps,
                        grid_width=cfg.get("grid_width", 8),
                        grid_height=cfg.get("grid_height", 4),
                        grid_depth=cfg.get("grid_depth", 4),
                        grid_layers=cfg.get("grid_layers", 2), **kw)
    if arch == "field4d-attn":
        from nca_lm.model_4d_attn import NCA4DAttn_LM
        return NCA4DAttn_LM(vocab_size=vocab, n_steps=n_steps,
                            grid_width=cfg.get("grid_width", 8),
                            grid_height=cfg.get("grid_height", 4),
                            grid_depth=cfg.get("grid_depth", 4),
                            grid_layers=cfg.get("grid_layers", 2), **kw)
    raise ValueError(f"unknown arch {arch}")


def load_for_sweep(path: str, n_steps: int, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    arch = cfg.get("arch", "field")
    model = build_model(arch, cfg, n_steps)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"],
                                                strict=False)
    model.to(device).eval()
    return model, cfg, arch, missing


def load_val_slice(corpus_path: str, val_chars: int) -> str:
    """Tail of the corpus: the held-out slice every sweep scores on."""
    with open(corpus_path, encoding="utf-8") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - val_chars))
        return f.read()


def distinct_n(text: str, n: int = 3) -> float:
    words = text.split()
    if len(words) < n:
        return 1.0
    grams = list(zip(*(words[i:] for i in range(n))))
    return len(set(grams)) / max(1, len(grams))


@torch.no_grad()
def eval_ppl(model, val_dl, device: str):
    """Returns (loss, ppl_or_None). ppl=None means diverged (loss > 709 or NaN)."""
    model.eval()
    total, count = 0.0, 0
    for x, y in val_dl:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               y.reshape(-1))
        total += loss.item() * x.numel()
        count += x.numel()
        if not math.isfinite(total) or total / count > 709:
            return float("nan"), None
    avg = total / max(1, count)
    if math.isnan(avg) or avg > 709:
        return avg, None
    return avg, math.exp(avg)


@torch.no_grad()
def gen_metrics(model, tok, prompt_ids, device: str, n_tokens: int = 300):
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=n_tokens, temperature=0.8,
                         top_k=50, repetition_penalty=1.2, seed=7)
    text = tok.decode(out[0].tolist()[len(prompt_ids):])
    return {"distinct3": round(distinct_n(text, 3), 4), "text": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--ts", nargs="*", type=int, default=T_VALUES)
    ap.add_argument("--val-chars", type=int, default=300_000)
    ap.add_argument("--gen-tokens", type=int, default=300)
    ap.add_argument("--out", default="data/tsweep.json")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = args.device

    from tokenizers import Tokenizer, decoders
    tok = Tokenizer.from_file("data/bpe-8192.json")
    if tok.decoder is None:
        tok.decoder = decoders.ByteLevel()

    # Shared validation slice: tail of the biggest code corpus.
    val_text = load_val_slice("data/code_corpus-w4-sp.txt", args.val_chars)
    val_ids = torch.tensor(tok.encode(val_text).ids, dtype=torch.long)

    results = {}
    for model_path in args.models:
        if not os.path.exists(model_path):
            print(f"skip missing {model_path}", flush=True)
            continue
        name = os.path.basename(model_path).replace("model-", "").replace(
            ".pt", "")
        results[name] = {}
        for T in args.ts:
            model, cfg, arch, missing = load_for_sweep(model_path, T, device)
            if missing:
                print(f"  note: {name} T={T} missing keys {missing}",
                      flush=True)
            ds = SlidingWindowDataset(val_ids, seq_len=cfg.get("seq_len", 320))
            vdl = torch.utils.data.DataLoader(ds, batch_size=8)
            ppl = eval_ppl(model, vdl, device)
            loss_val, ppl_val = ppl
            if ppl_val is None:
                # Diverged: logits are NaN/inf — generation here is both
                # meaningless and the historical GPU-hang trigger. Skip it.
                results[name][T] = {"loss": None, "ppl": None,
                                    "diverged": True, "distinct3": None}
                loss_str = f"{loss_val:.3f}" if loss_val == loss_val else "NaN"
                print(f"{name} T={T:>4}: loss {loss_str:>10}  ppl  DIVERGED  (gen skipped)", flush=True)
                del model
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                continue
            prompt_ids = tok.encode(
                "# Task: Return the sum of a and b.\n# Solution:").ids
            gen = gen_metrics(model, tok, prompt_ids, device,
                              args.gen_tokens)
            results[name][T] = {"loss": round(loss_val, 3),
                                "ppl": ppl_val,
                                "distinct3": gen["distinct3"]}
            print(f"{name} T={T:>4}: loss {loss_val:10.3f}  ppl {ppl_val:8.2f}  "
                  f"distinct3 {gen['distinct3']:.3f}", flush=True)
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()