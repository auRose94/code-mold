"""Depth-band analysis: *why* is a multi-band checkpoint flat across T?

tsweep.py shows the what — perplexity at each settling depth. This asks why,
and what the bands are actually worth, with pure, tested metric functions:

  settling_stats   state norm and relative change per step. A field that
                   reaches a fixed point has change -> 0: it settles. A
                   feedback cascade grows geometrically and never does.
  band_stats       per-position NLL across bands: who wins where, and what an
                   oracle that picks the best band per token would gain
                   (mixture-of-depths headroom).
  nll_by_context   NLL bucketed by rows of visible context. With row width W,
                   depth T reaches T rows back, so past T*W tokens the
                   shallow bands are context-starved and the deep band is not.
  gate_stats       a deep band's runaways against a shallower band: what they
                   cost there, and what reading out from the shallow band
                   wherever the deep state has grown would recover.

Usage (field2d checkpoints; the multi-band trainer is 2D-only). Defaults to
CPU: the 2.2M models are faster to load than the iGPU is to wake.
  python3 depth_analysis.py --models data/model-2d-multiband.pt \
      data/model-2d-ab.pt --bands 8 16 32 --out data/depth-analysis.json
"""

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

import tsweep
from nca_lm import core, core_2d
from nca_lm.data import SlidingWindowDataset
from tsweep import load_val_slice

CORPUS = "data/code_corpus-w4-sp.txt"
ROW_EDGES = (0, 1, 2, 4, 8, 16, 32)  # rows of visible context, bucket bounds
# A position loss above this (nats) is a cell running away, not a hard token.
RUNAWAY_NATS = 50.0
# What a non-finite position counts as in band comparisons (exp is finite).
DIVERGED_NLL = 700.0


def per_position_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """(B, L, V) logits, (B, L) targets -> (B, L) cross-entropy per position."""
    return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")


def settling_stats(traj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-step cell norms and relative change for a stacked trajectory.

    traj: (K+1, B, L, D) snapshots, traj[0] the embedding. Returns
    (norms, change): mean per-cell L2 norm at each step (K+1,), and
    mean ||s_t - s_{t-1}|| / ||s_{t-1}|| for t = 1..K (K,).
    """
    norms = traj.norm(dim=-1)  # (K+1, B, L)
    step = (traj[1:] - traj[:-1]).norm(dim=-1)
    rel = step / norms[:-1].clamp_min(1e-12)
    return norms.mean(dim=(1, 2)), rel.mean(dim=(1, 2))


def geometric_growth(norms: torch.Tensor, start: int = 1,
                     end: int | None = None) -> float:
    """Per-step norm growth factor between two steps (1.0 = static)."""
    end = norms.numel() - 1 if end is None else end
    if end <= start:
        return float("nan")
    lo = norms[start].clamp_min(1e-12).item()
    hi = norms[end].clamp_min(1e-12).item()
    return (hi / lo) ** (1.0 / (end - start))


def band_stats(nll: torch.Tensor) -> dict:
    """Compare K bands on the same N positions. nll: (K, N) -> plain dict.

    oracle_ppl is the perplexity of a selector that picks the best band for
    each token; oracle_gain is the fraction of perplexity it removes relative
    to the best single band. The edge_* fields say how much the shallowest
    and deepest bands disagree, whether or not either is better on average.
    """
    if nll.ndim != 2 or nll.shape[1] == 0:
        raise ValueError(f"need (K, N>0) per-position NLL, got {tuple(nll.shape)}")
    # A diverged band has non-finite positions. They must not poison the
    # oracle and the tie counts: there, that band is simply the worst.
    nll = torch.nan_to_num(nll, nan=DIVERGED_NLL, posinf=DIVERGED_NLL,
                           neginf=DIVERGED_NLL)
    mean = nll.mean(dim=1)
    ppl = mean.exp()
    best = nll.min(dim=0).values
    at_min = nll <= best + 1e-9
    n_min = at_min.sum(dim=0)
    gap = (nll[0] - nll[-1]).abs()
    oracle_ppl = best.mean().exp()
    return {
        "ppl": ppl.tolist(),
        "win_rate": (at_min & (n_min == 1)).double().mean(dim=1).tolist(),
        "tie_rate": (n_min > 1).double().mean().item(),
        "oracle_ppl": oracle_ppl.item(),
        "oracle_gain": (1.0 - oracle_ppl / ppl.min()).item(),
        "edge_mean_abs_nll_gap": gap.mean().item(),
        "edge_disagree_rate": (gap > 0.5).double().mean().item(),
    }


def robust_stats(nll: torch.Tensor, cap: float = RUNAWAY_NATS) -> dict:
    """One band per position, because its mean is only its failures.

    ``ppl`` is the mean over the finite positions. ``capped_ppl`` counts no
    position for more than ``cap`` nats, ``median_ppl`` ignores the tail
    altogether, and ``runaway`` is the share of positions beyond the cap
    (non-finite ones included). A settled field at depth keeps its median
    and loses its mean: 3.7 -> 114,709 nats at T=96 with 0.31% runaways.
    """
    flat = nll.reshape(-1).float()
    bad = ~torch.isfinite(flat)
    safe = torch.where(bad, torch.full_like(flat, cap), flat)
    finite = flat[~bad]
    return {
        "n": flat.numel(),
        "ppl": _exp(finite.mean()) if finite.numel() else None,
        "capped_ppl": _exp(safe.clamp(max=cap).mean()),
        "median_ppl": _exp(finite.median()) if finite.numel() else None,
        "max_nll": _finite(finite.max()) if finite.numel() else None,
        "runaway": ((flat > cap) | bad).double().mean().item(),
    }


def octave_pairs(bands: list) -> list:
    """The band pairs a readout gate is measured on: every octave among
    ``bands`` (s, 2s) and the span from the shallowest to the deepest."""
    bs = sorted(set(bands))
    pairs = [(s, d) for s in bs for d in bs if d == 2 * s]
    if len(bs) > 2 and (bs[0], bs[-1]) not in pairs:
        pairs.append((bs[0], bs[-1]))
    return pairs


def best_threshold(ordinary: torch.Tensor, hot: torch.Tensor,
                   probes: int = 201) -> tuple:
    """The log-growth threshold a readout gate fires above.

    Drawn from the ordinary positions' top percentile, and chosen for the
    fewest runaways at or below it plus ordinary positions above it: the
    smallest growth no ordinary position shows, where there is one — and
    then moved halfway to the smallest runaway, so that a clean split on
    this sample has room for the next one. Returns ``(threshold, missed,
    false_alarms)``.
    """
    if not hot.numel() or not ordinary.numel():
        return -math.inf, 0, 0
    q = torch.linspace(0.99, 1.0, probes, device=ordinary.device)
    grid = torch.unique(torch.quantile(ordinary.float(), q))
    misses = (hot[None, :] <= grid[:, None]).sum(1)
    alarms = (ordinary[None, :] > grid[:, None]).sum(1)
    i = int((misses + alarms).argmin())
    thr = float(grid[i])
    if misses[i] == alarms[i] == 0:
        thr = (thr + float(hot.min())) / 2
    return thr, int(misses[i]), int(alarms[i])


def gate_stats(nll_shallow: torch.Tensor, nll_deep: torch.Tensor,
               log_growth: torch.Tensor, growth_from_shallow: torch.Tensor | None = None,
               shallow_step: int | None = None) -> dict:
    """What a readout gate between two bands would buy.

    A cell that runs away at the deep band does so by growing, so wherever
    the settled state has grown past a threshold since the shallow band the
    readout can come from the shallow band instead — no knowledge of the
    loss needed. ``log_growth`` is per position log(norm_deep / norm_shallow);
    ``oracle`` is that gate told where the runaways are, ``gate`` what the
    threshold alone achieves, ``shallow_at_hot`` what the runaways cost at the
    shallow band. With ``growth_from_shallow`` ((steps+1, N): norm at each
    step over the norm at the shallow band) ``first_seen`` says at which step
    a runaway first shows, counting no step at or before ``shallow_step``.
    """
    nll_s = nll_shallow.reshape(-1).float()
    nll_d = nll_deep.reshape(-1).float()
    hot = ~(nll_d <= RUNAWAY_NATS)             # beyond the cap, or not finite
    n_hot = int(hot.sum())
    out = {"n": nll_d.numel(), "hot": n_hot, "hot_share": n_hot / nll_d.numel(),
           "deep": robust_stats(nll_d), "shallow": robust_stats(nll_s)}
    if not n_hot:
        return out
    s_hot = nll_s[hot]
    out["shallow_at_hot"] = {
        "median_nll": _finite(s_hot.median()),
        "mean_nll": _finite(s_hot.mean()),
        "share_hot": _finite((~(s_hot <= RUNAWAY_NATS)).double().mean(), 4)}
    out["oracle"] = robust_stats(torch.where(hot, nll_s, nll_d))

    lr = torch.nan_to_num(log_growth.reshape(-1), nan=math.inf, posinf=math.inf,
                          neginf=-math.inf)
    ordinary = lr[~hot]
    finite = torch.isfinite(ordinary)
    thr, missed, alarms = best_threshold(ordinary[finite], lr[hot])
    alarms += int((~finite).sum())
    out["gate"] = {
        "threshold": _finite(thr), "missed": missed, "false_alarms": alarms,
        "false_alarm_share": _finite(alarms / max(ordinary.numel(), 1), 6),
        "gated": robust_stats(torch.where(lr > thr, nll_s, nll_d))}
    if growth_from_shallow is not None:
        over = torch.log(growth_from_shallow.float().clamp(min=1e-300)) > thr
        over[:shallow_step + 1] = False                # not settled at S yet
        seen = over.any(0)
        first = torch.where(seen, over.float().argmax(0).float(),
                            torch.full_like(seen, float("nan"), dtype=torch.float))
        hot_seen = first[hot & seen]
        out["first_seen"] = {
            "hot_share": _finite(seen[hot].double().mean(), 4),
            "hot_median_step": _finite(hot_seen.median(), 1) if hot_seen.numel() else None,
            "hot_min_step": _finite(hot_seen.min(), 1) if hot_seen.numel() else None,
            "ordinary_share": _finite(seen[~hot].double().mean(), 6)}
    return out


def nll_by_context(nll: torch.Tensor, width: int,
                   edges: tuple = ROW_EDGES) -> list[dict]:
    """Mean NLL per bucket of rows of visible context (column // width).

    nll: (B, L) per-position NLL. Bucket [lo, hi) collects positions whose
    column c has lo <= c // width < hi — i.e. cells with lo..hi-1 whole rows
    of text above them inside the window.
    """
    rows = torch.arange(nll.shape[-1], device=nll.device) // width
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (rows >= lo) & (rows < hi)
        if mask.any():
            out.append({"rows": [lo, hi], "n": int(mask.sum()) * nll.shape[0],
                        "nll": nll[:, mask].mean().item()})
    return out


@torch.no_grad()
def state_trajectory(model, idx: torch.Tensor, steps: int) -> torch.Tensor:
    """(steps+1, B, L, D) snapshots of a field2d rule, in float64 so a
    runaway cascade stays measurable long after its logits overflow."""
    if getattr(model, "arch", None) != "field2d":
        raise ValueError("state_trajectory supports arch=field2d only")
    params = tuple(p.double() for p in model.rule_params())
    states = model.emb(idx).double()
    traj = [states]
    for _ in range(steps):
        states = core_2d.step_field_2d(states, model.grid_width, params)
        traj.append(states)
    return torch.stack(traj)


@torch.no_grad()
def state_norms(model, idx: torch.Tensor, steps: int) -> torch.Tensor:
    """(steps+1, B, L) state norms at each settling step.

    A field2d rule is stepped in float64, so a runaway cascade stays
    measurable long after its logits overflow. The other architectures step
    through their own ``_step``, in their own dtype, where a cascade shows
    up as an infinite norm — which is all a gate needs to see.
    """
    is_2d = getattr(model, "arch", None) == "field2d"
    if not is_2d and not (hasattr(model, "emb") and hasattr(model, "_step")):
        raise ValueError("state_norms needs a field model (emb and _step)")
    params = tuple(p.double() for p in model.rule_params()) if is_2d else None
    states = model.emb(idx).double() if is_2d else model.emb(idx)
    out = [states.norm(dim=-1)]
    for _ in range(steps):
        states = (core_2d.step_field_2d(states, model.grid_width, params) if is_2d
                  else model._step(states, None))       # no dropout module: as at readout
        out.append(states.norm(dim=-1))
    return torch.stack(out)


@torch.no_grad()
def chunked_nll(model, x: torch.Tensor, y: torch.Tensor, steps: int,
                chunk: int = 512) -> torch.Tensor:
    """(B, L) per-position NLL after settling ``steps`` deep, reading out in
    chunks so a long window never materialises its (L, V) logits."""
    states = core_2d.settle_2d(model.emb(x), model.grid_width,
                               model.rule_params(), steps)
    return torch.cat([
        per_position_nll(core.readout(states[:, a:a + chunk], model.w_out,
                                      model.b_out), y[:, a:a + chunk])
        for a in range(0, x.shape[1], chunk)], dim=1)


def battery_per_band(ckpt: dict, bands: list[int], tok, device: str = "cpu") -> dict:
    """Correctness battery with the model rebuilt at each settling depth.

    Generation reads ``n_steps`` off the module, so each band gets its own
    build. Always CPU: a diverged band samples from sanitized garbage logits,
    and the historical GPU-hang trigger was exactly that on a device queue.
    """
    from nca_lm.battery import run_battery
    cfg = ckpt["config"]
    out = {}
    for T in bands:
        model = tsweep.build_model(cfg.get("arch", "field"), cfg, T)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        model.to(device).eval()
        try:
            res = run_battery(model, tok, device)
        except Exception as exc:  # a diverged band must not sink the report
            out[str(T)] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        out[str(T)] = {
            "runnable": res["runnable"], "correct": res["correct"],
            "detail": [{"task": r["task"], "runnable": r["runnable"],
                        "correct": r["correct"], "why": r["detail"],
                        "code": r["code"]} for r in res["results"]]}
    return out


def _batches(ids: torch.Tensor, seq_len: int, batch_size: int):
    """Stacked (x, y) windows over a token tensor, no DataLoader needed."""
    ds = SlidingWindowDataset(ids, seq_len=seq_len)
    for i in range(0, len(ds), batch_size):
        items = [ds[j] for j in range(i, min(i + batch_size, len(ds)))]
        yield (torch.stack([x for x, _ in items]),
               torch.stack([y for _, y in items]))


@torch.no_grad()
def gate_report(model, nll: torch.Tensor, bands: list, ids: torch.Tensor,
                seq_len: int, batch_size: int = 8, pairs=None) -> dict:
    """``gate_stats`` for every octave among ``bands``, on the windows of
    ``ids``. ``nll`` is (len(bands), N) over those windows, in the order
    ``_batches`` yields them; the state norms are taken in that same order.
    """
    bands = list(bands)
    deepest, K = max(bands), len(bands)
    norms = torch.cat([state_norms(model, x, deepest).float().reshape(deepest + 1, -1)
                       for x, _ in _batches(ids, seq_len, batch_size)], dim=1)
    nll = nll.to(norms.device)
    out = {}
    for s, d in (octave_pairs(bands) if pairs is None else pairs):
        shallow = norms[s:s + 1].clamp(min=1e-300)       # rows are steps, as bands are
        out[f"{s}->{d}"] = gate_stats(
            nll[bands.index(s)], nll[bands.index(d)], torch.log(norms[d:d + 1] / shallow),
            norms / shallow, shallow_step=s)
    return out


def _finite(x: float, nd: int = 5):
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _exp(x: float, nd: int = 5):
    x = float(x)
    return round(math.exp(x), nd) if math.isfinite(x) and x < 709 else None


def _clean(obj):
    """JSON-safe copy: non-finite floats become null, structure preserved."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return _finite(obj)
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    return [_clean(v) for v in obj]


def _ppl_by_context(nll: torch.Tensor, width: int, edges: tuple = ROW_EDGES):
    return [{"rows": b["rows"], "n": b["n"], "ppl": _exp(b["nll"])}
            for b in nll_by_context(nll, width, edges)]


@torch.no_grad()
def analyse_depths(model, val_ids: torch.Tensor, bands: list[int], seq_len: int,
                   long_seq_len: int | None = None, long_windows: int = 12,
                   settle_steps: int = 64, batch_size: int = 8,
                   context_edges: tuple = ROW_EDGES) -> dict:
    """Every measurement this module makes for one field2d checkpoint."""
    model.eval()
    W = model.grid_width
    out = {"grid_width": W, "seq_len": seq_len, "bands": list(bands)}

    # 1. Does the field settle?  Trajectory of the first native window.
    x0, _ = next(_batches(val_ids, seq_len, batch_size))
    norms, change = settling_stats(state_trajectory(model, x0, settle_steps))
    windows = ((1, 8), (8, 16), (16, 32), (32, settle_steps))
    out["settling"] = {
        "norm": [_finite(n, 4) for n in norms.tolist()],
        "rel_change": [None] + [_finite(c, 6) for c in change.tolist()],
        "growth": {f"{a}-{b}": _finite(geometric_growth(norms, a, b), 4)
                   for a, b in windows if a < b <= settle_steps},
    }

    # 2. Native windows: do the bands carry different information?
    nll = torch.stack([
        torch.cat([chunked_nll(model, x, y, T).reshape(-1)
                   for x, y in _batches(val_ids, seq_len, batch_size)])
        for T in bands])
    out["native"] = {
        "n_positions": nll.shape[1],
        "bands": band_stats(nll),
        "robust": {str(T): robust_stats(nll[i]) for i, T in enumerate(bands)},
        "by_context": {str(T): _ppl_by_context(nll[i].view(-1, seq_len), W,
                                               context_edges)
                       for i, T in enumerate(bands)},
        # 2b. A readout gate: are the deep bands' runaways ordinary at a
        # shallower band, and visible in the state's growth since then?
        "gate": gate_report(model, nll, list(bands), val_ids, seq_len, batch_size),
    }

    # 3. Long windows: does depth buy reach past the shallow band's T*W?
    if long_seq_len:
        need = long_windows * long_seq_len + 1
        ids = val_ids[-need:]
        long_batch = max(1, batch_size * seq_len // long_seq_len)
        nll = torch.stack([
            torch.cat([chunked_nll(model, x, y, T)
                       for x, y in _batches(ids, long_seq_len, long_batch)])
            for T in bands])  # (K, n_windows, L)
        # From this column on, the deep bands can reach rows the shallowest
        # band cannot: past min(bands) whole rows of context.
        blind = min(bands) * W
        deep = nll[:, :, blind:]
        out["long_context"] = {
            "seq_len": long_seq_len, "n_windows": nll.shape[1],
            "all": band_stats(nll.reshape(len(bands), -1)),
            "deep": {"from_col": blind,
                     **band_stats(deep.reshape(len(bands), -1))},
            "by_context": {str(T): _ppl_by_context(nll[i], W, context_edges)
                           for i, T in enumerate(bands)},
            "gate": gate_report(model, nll.reshape(len(bands), -1), list(bands), ids,
                                long_seq_len, long_batch),
        }
    return out


def _fmt(v, nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _pct(v, nd: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{nd}f}%"


def _summary(name: str, r: dict) -> None:
    print(f"\n{name}  (bands {', '.join(map(str, r['bands']))})")
    s = r["settling"]
    print("  settling   growth/step "
          + "  ".join(f"{k}:{_fmt(v)}" for k, v in s["growth"].items()))
    ch = s["rel_change"]
    at = {t: ch[t] for t in (8, 16, 32, 64) if t < len(ch)}
    print("             rel-change  "
          + "  ".join(f"T{t}:{_fmt(v, 4)}" for t, v in at.items()))
    for label, key in (("native", "native"), ("long all", "long_context.all"),
                       ("long deep", "long_context.deep")):
        if key not in r:
            continue
        b = r[key]["bands"] if key == "native" else r[key]
        ppl = "  ".join(f"T{T}:{_fmt(p, 2)}"
                        for T, p in zip(r["bands"], b["ppl"]))
        print(f"  {label:<10} {ppl}  | oracle {_fmt(b['oracle_ppl'], 2)}"
              f" (gain {_pct(b['oracle_gain'])})"
              f"  ties {_pct(b['tie_rate'])}")
    # What the mean hides: capped perplexity and the share of runaways.
    robust = r["native"]["robust"]
    print("  capped     " + "  ".join(
        f"T{T}:{_fmt(robust[str(T)]['capped_ppl'], 2)}"
        f"/{100 * robust[str(T)]['runaway']:.3f}%" for T in r["bands"])
        + "   (perplexity / runaway positions)")
    # The readout gate: the deep band alone, then read from the shallow band
    # wherever the deep state has grown since it.
    for key, g in r["native"].get("gate", {}).items():
        if not g["hot"] or g["hot_share"] > 0.5:
            continue        # nothing to gate — or a band the model does not have
        gt = g["gate"]
        print(f"  gate {key:<9} deep {_fmt(g['deep']['capped_ppl'], 1)} -> "
              f"{_fmt(gt['gated']['capped_ppl'], 1)}  (told where: {_fmt(g['oracle']['capped_ppl'], 1)}; "
              f"shallow band alone: {_fmt(g['shallow']['capped_ppl'], 1)})  "
              f"growth > {_fmt(gt['threshold'], 2)}: missed {gt['missed']}, "
              f"false alarms {_pct(gt['false_alarm_share'], 3)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[
        "data/model-2d-multiband.pt", "data/model-2d-ab.pt"])
    ap.add_argument("--bands", nargs="*", type=int, default=[8, 16, 32])
    ap.add_argument("--val-chars", type=int, default=300_000)
    ap.add_argument("--long-seq-len", type=int, default=2048)
    ap.add_argument("--long-windows", type=int, default=12)
    ap.add_argument("--settle-steps", type=int, default=64)
    ap.add_argument("--tokenizer", default="data/bpe-8192.json")
    ap.add_argument("--battery", action="store_true",
                    help="also run the correctness battery at each band")
    ap.add_argument("--out", default="data/depth-analysis.json")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from tokenizers import Tokenizer, decoders
    tok = Tokenizer.from_file(args.tokenizer)
    if tok.decoder is None:
        tok.decoder = decoders.ByteLevel()
    val_ids = torch.tensor(
        tok.encode(load_val_slice(CORPUS, args.val_chars)).ids,
        dtype=torch.long)

    results = {}
    for path in args.models:
        if not os.path.exists(path):
            print(f"skip missing {path}", flush=True)
            continue
        name = os.path.basename(path).replace("model-", "").replace(".pt", "")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = tsweep.build_model(cfg.get("arch", "field"), cfg,
                                   cfg.get("steps", 16))
        model.load_state_dict(ckpt["state_dict"], strict=False)
        model.to(args.device).eval()
        r = analyse_depths(model, val_ids, args.bands, cfg.get("seq_len", 320),
                           long_seq_len=args.long_seq_len,
                           long_windows=args.long_windows,
                           settle_steps=args.settle_steps)
        if args.battery:
            r["battery"] = battery_per_band(ckpt, args.bands, tok)
        results[name] = _clean(r)
        _summary(name, results[name])
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nsaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
