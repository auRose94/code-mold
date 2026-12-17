"""Plot the settling-depth resonance curves from tsweep.json."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("data/tsweep-fine.json") as f:
    results = json.load(f)

ORDER = [
    ("code-v2", "1D field (2.2M)", "tab:gray"),
    ("2d-ab", "2D field (2.2M)", "tab:blue"),
    ("3d-ab", "3D field (2.2M)", "tab:green"),
    ("2d-attn-ab", "2D + attention hop (2.2M)", "tab:orange"),
    ("8m-pretrain", "3D + attention hop (8M)", "tab:red"),
]

fig, ax = plt.subplots(figsize=(11, 6.5))
for key, label, color in ORDER:
    ts = results.get(key)
    if not ts:
        continue
    # Finite points plotted on log-y; NaN-diverged depths marked with ✕.
    xs_finite, ys_finite, xs_div = [], [], []
    for T in sorted(ts, key=int):
        d = ts[T]
        if d.get("ppl") is not None:
            xs_finite.append(int(T))
            ys_finite.append(d["ppl"])
        elif d.get("diverged"):
            xs_div.append(int(T))
    ax.plot(xs_finite, ys_finite, marker="o", label=label, color=color)
    ymax = max(ys_finite) if ys_finite else 1e6
    for x in xs_div:
        ax.annotate("✕", (x, ymax * 3), ha="center", color=color,
                    fontsize=13, fontweight="bold")

ax.set_yscale("log")
ax.set_xlabel("settling depth T (steps)")
ax.set_ylabel("held-out perplexity (log scale)")
ax.set_title("The resonance valley: every variant's functional band is\n"
             "centered on its trained settling depth (T=16), with runaway\n"
             "divergence above and incoherence below (✕ = NaN divergence)")
ax.axvline(16, color="black", linestyle="--", alpha=0.5)
ax.set_ylim(1, None)
ax.legend(loc="lower left", fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("data/tsweep-curves.png", dpi=130)
print("saved -> data/tsweep-curves.png")