"""Plot the settling-depth curves and the mechanism behind them.

Left: held-out perplexity vs settling depth for every swept checkpoint — the
single-band resonance valley and the multi-band plateau with its cliff. Right
(when data/depth-analysis.json exists): mean cell-state norm per step. A
feedback cascade grows geometrically and never settles; the multi-band field
stops.
"""

import json
import os

SWEEPS = ["tsweep-fine.json", "tsweep-multiband.json", "tsweep-multiband-deep.json"]
ORDER = [
    ("code-v2", "1D field (2.2M)", "tab:gray"),
    ("2d-ab", "2D field, single band (2.2M)", "tab:blue"),
    ("3d-ab", "3D field (2.2M)", "tab:green"),
    ("2d-attn-ab", "2D + attention hop (2.2M)", "tab:orange"),
    ("8m-pretrain", "3D + attention hop (8M)", "tab:red"),
    ("2d-multiband", "2D field, multi-band T=8/16/32 (2.2M)", "tab:purple"),
]
MECHANISM = [("2d-ab", "2D field, single band", "tab:blue"),
             ("2d-multiband", "2D field, multi-band T=8/16/32", "tab:purple")]
RUNAWAY = 1e5  # past this, perplexity is a cliff marker, not a curve point


def curve(ts: dict, runaway: float = RUNAWAY) -> tuple[list, list, list]:
    """Split a {T: {...}} sweep row into (xs, ys, unusable Ts).

    A depth is unusable when it diverged to NaN or when its perplexity exceeds
    ``runaway``: such points would flatten every other curve on a shared log
    axis, so they become cliff markers instead.
    """
    xs, ys, div = [], [], []
    for T in sorted(ts, key=int):
        d = ts[T]
        ppl = d.get("ppl")
        if ppl is not None and ppl <= runaway:
            xs.append(int(T))
            ys.append(ppl)
        elif ppl is None or ppl > runaway:
            div.append(int(T))
    return xs, ys, div


def load(name: str, base: str = "data") -> dict:
    with open(os.path.join(base, name)) as f:
        return json.load(f)


def load_rows(names: list, base: str = "data") -> dict:
    """Merge sweep files in order: later files extend or override by depth."""
    rows = {}
    for name in names:
        if os.path.exists(os.path.join(base, name)):
            for key, ts in load(name, base).items():
                rows.setdefault(key, {}).update(ts)
    return rows


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load_rows(SWEEPS)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))
    split = {k: curve(rows[k]) for k, _c, _l in ORDER if k in rows}
    x_lo = min((s[0] + s[2])[0] for s in split.values() if s[0] + s[2])
    x_hi = max((s[0] + s[2])[-1] for s in split.values() if s[0] + s[2])
    y_top = max(max(s[1]) for s in split.values() if s[1])
    # Cliff markers sit past the last plotted point, so they must count
    # toward both ranges or autoscaling crops them.
    ax.set_xlim(x_lo - 2, x_hi + 4)
    ax.set_ylim(1, y_top * 8)
    for (key, label, color), (xs, ys, xs_div) in zip(
            [o for o in ORDER if o[0] in split], split.values()):
        ax.plot(xs, ys, marker="o", label=label, color=color)
        for x in xs_div:
            ax.annotate("✕", (x, y_top * 2.5), ha="center", color=color,
                        fontsize=13, fontweight="bold")

    ax.set_yscale("log")
    ax.set_xlabel("settling depth T (steps)")
    ax.set_ylabel("held-out perplexity (log scale)")
    ax.set_title("Single-band models work only at their trained depth (T=16).\n"
                 "Anchoring one model at T=8/16/32 holds a plateau out to ~72 —\n"
                 "three times its shallow anchor — before the cascade resumes (✕)")
    ax.axvline(16, color="black", linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)

    if os.path.exists(os.path.join("data", "depth-analysis.json")):
        analysis = load("depth-analysis.json")
        for key, label, color in MECHANISM:
            norm = analysis.get(key, {}).get("settling", {}).get("norm")
            if norm:
                ax2.plot(range(len(norm)), norm, color=color, label=label)
        ax2.set_yscale("log")
        ax2.set_xlabel("settling step")
        ax2.set_ylabel("mean cell-state norm (log scale)")
        ax2.set_title("Mechanism: a feedback cascade grows every step;\n"
                      "the multi-band field stops growing by step ~12")
        ax2.legend(fontsize=9)
        ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig("data/tsweep-curves.png", dpi=130)
    print("saved -> data/tsweep-curves.png")


if __name__ == "__main__":
    main()
