"""Visualize the NCA-LM field dynamics and generate samples.

Usage:
    python viz.py [--tokens 200] [--temperature 0.8]
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from generate import load_model


def field_snapshot(model, tok, prompt_ids, device):
    """Run the field evolution and record cell-state norms per timestep."""
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    states = model.encode(idx)
    norms = [states.norm(dim=-1).mean().item()]
    for _ in range(model.n_steps):
        from nca_lm import core
        states = core.step_field(states, model.radius, model.rule_params())
        norms.append(states.norm(dim=-1).mean().item())
    return norms, states


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", type=str, default="Alice was")
    p.add_argument("--out", type=str,
                   default=os.path.join(os.path.dirname(__file__), "data", "viz.png"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model(device=device)

    prompt_ids = tok.encode(args.prompt).ids

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: how the field settles over timesteps.
    norms, _ = field_snapshot(model, tok, prompt_ids, device)
    axes[0].plot(norms, marker="o")
    axes[0].set_title("Field settling: mean cell-state norm vs timestep")
    axes[0].set_xlabel("evolution timestep")
    axes[0].set_ylabel("mean ||state||")
    axes[0].grid(alpha=0.3)

    # Right: generate text.
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=args.tokens,
                             temperature=args.temperature, top_k=args.top_k,
                             seed=args.seed)
    text = tok.decode(out[0].tolist())
    axes[1].text(0.02, 0.98, text, family="monospace", fontsize=8,
                 verticalalignment="top", wrap=True)
    axes[1].set_title(f"Generated sample (temp={args.temperature}, top_k={args.top_k})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(args.out, dpi=120)
    print(f"saved figure -> {args.out}")
    print("\n--- generated text ---")
    print(text)


if __name__ == "__main__":
    main()