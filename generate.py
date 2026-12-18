"""Generate text from a trained NCA-LM.

Usage:
    python generate.py --prompt "Alice was" --tokens 120
"""

import argparse
import os

import torch

from nca_lm.data import DATA_DIR
from nca_lm.model import NCA_LM


def load_model(path: str | None = None, device: str = "cuda",
               tokenizer_path: str | None = None):
    path = path or os.path.join(DATA_DIR, "model.pt")
    from tokenizers import Tokenizer, decoders
    tok = Tokenizer.from_file(tokenizer_path or
                              os.path.join(DATA_DIR, "final-tokenizer.json"))
    # Older tokenizer files were saved without a byte-level decoder.
    if tok.decoder is None:
        tok.decoder = decoders.ByteLevel()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    arch = cfg.get("arch", "field")
    if arch == "attn":
        from nca_lm.looped_model import LoopedLM
        model = LoopedLM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            n_heads=4, n_loops=max(1, cfg["steps"]),
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
        )
    elif arch == "field2d-attn":
        from nca_lm.model_2d_attn import NCA2DAttn_LM, bands_from_config
        model = NCA2DAttn_LM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            grid_width=cfg.get("grid_width", 64),
            n_steps=max(1, cfg["steps"]),
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
            clock=cfg.get("clock", 0), clock_read=cfg.get("clock_read", False),
            band_depths=bands_from_config(cfg),
        )
    elif arch == "field2d-attn-moe":
        from nca_lm.model_2d_attn_moe import NCA2DAttnMoE_LM
        model = NCA2DAttnMoE_LM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            grid_width=cfg.get("grid_width", 64),
            n_steps=max(1, cfg["steps"]),
            experts=cfg.get("experts", 8), top_k=cfg.get("top_k", 1),
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
        )
    elif arch == "field2d-attn-jev":
        from nca_lm.model_2d_attn import bands_from_config
        from nca_lm.model_2d_attn_jev import DEFAULT_HEADS, NCA2DAttnJev_LM
        model = NCA2DAttnJev_LM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            grid_width=cfg.get("grid_width", 64),
            n_steps=max(1, cfg["steps"]),
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
            clock=cfg.get("clock", 0), clock_read=cfg.get("clock_read", False),
            band_depths=bands_from_config(cfg),
            heads=[h for h in cfg.get("heads", "").split(",") if h]
            or list(DEFAULT_HEADS),
            tiers=cfg.get("tiers", 0) or 2,
            head_kind=cfg.get("head_kind", "brier"),
        )
    elif arch == "field3d":
        from nca_lm.model_3d import NCA3D_LM
        model = NCA3D_LM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            grid_width=cfg.get("grid_width", 32),
            grid_height=cfg.get("grid_height", 8),
            n_steps=max(1, cfg["steps"]),
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
        )
    elif arch == "field3d-attn":
        from nca_lm.model_3d_attn import NCA3DAttn_LM
        model = NCA3DAttn_LM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            grid_width=cfg.get("grid_width", 32),
            grid_height=cfg.get("grid_height", 8),
            n_steps=max(1, cfg["steps"]),
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
            use_signal=cfg.get("use_signal", False),
        )
    elif arch == "field4d-attn":
        from nca_lm.model_4d_attn import NCA4DAttn_LM
        model = NCA4DAttn_LM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            grid_width=cfg.get("grid_width", 8),
            grid_height=cfg.get("grid_height", 4),
            grid_depth=cfg.get("grid_depth", 4),
            grid_layers=cfg.get("grid_layers", 2),
            n_steps=max(1, cfg["steps"]),
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
            use_signal=cfg.get("use_signal", False),
        )
    elif arch == "field4d":
        from nca_lm.model_4d import NCA4D_LM
        model = NCA4D_LM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            grid_width=cfg.get("grid_width", 8),
            grid_height=cfg.get("grid_height", 4),
            grid_depth=cfg.get("grid_depth", 4),
            grid_layers=cfg.get("grid_layers", 2),
            n_steps=max(1, cfg["steps"]),
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
        )
    elif arch == "field2d":
        from nca_lm.model_2d import NCA2D_LM
        model = NCA2D_LM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            grid_width=cfg.get("grid_width", 64),
            n_steps=max(1, cfg["steps"]),
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
        )
    else:
        model = NCA_LM(
            vocab_size=ckpt["vocab_size"],
            d_model=cfg["d_model"], hidden=cfg["hidden"],
            radius=cfg["radius"], n_steps=cfg["steps"],
            dropout=cfg.get("dropout", 0.0), seed=cfg["seed"],
        )
    model.to(device)
    # strict=False tolerates cross-version drift (e.g. err_vec added later);
    # missing keys are reported so silent degradation stays visible.
    missing, unexpected = model.load_state_dict(ckpt["state_dict"],
                                                strict=False)
    if missing:
        print(f"warning: checkpoint missing keys {missing} (freshly init'd)")
    if unexpected:
        print(f"warning: checkpoint has unexpected keys {unexpected}")
    model.eval()
    return model, tok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", type=str, default="Alice was")
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--tokenizer", type=str, default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model(args.model, device, tokenizer_path=args.tokenizer)

    ids = tok.encode(args.prompt).ids
    prompt = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(
            prompt, max_new_tokens=args.tokens,
            temperature=args.temperature, top_k=args.top_k, seed=args.seed)
    text = tok.decode(out[0].tolist())
    print(text)


if __name__ == "__main__":
    main()