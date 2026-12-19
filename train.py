"""Train an NCA-LM on a corpus.

Usage:
    python train.py [--vocab 4096] [--d-model 128] [--hidden 128]
                    [--radius 8] [--steps 12] [--seq-len 256]
                    [--epochs 5] [--lr 3e-4] [--batch 16]
"""

import argparse
import contextlib
import glob
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from nca_lm import core
from nca_lm.data import (DATA_DIR, SlidingWindowDataset, download_corpus,
                         train_tokenizer)
from nca_lm.model import NCA_LM

CHECKPOINT_PATH = os.path.join(DATA_DIR, "checkpoint.pt")
COMPLETE_MARKER = os.path.join(DATA_DIR, "TRAINING_COMPLETE")


def atomic_save(obj, path: str) -> None:
    """Crash-safe save: write to a temp file, then atomically replace.

    The temp file is PID-suffixed so concurrent trainers sharing a data
    directory can never collide on each other's temp files.
    """
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def checkpoint_path_for(arch: str, base: str | None = None) -> str:
    """Per-arch rolling checkpoint path — parallel runs must not share.

    ``base`` moves it, and the marker, out of ``data/``: a trial run of the
    trainer (a test, a probe) must not overwrite a paused run's resume point.
    """
    return os.path.join(base or DATA_DIR, f"checkpoint-{arch}.pt")


def marker_path_for(arch: str, base: str | None = None) -> str:
    return os.path.join(base or DATA_DIR, f"TRAINING_COMPLETE-{arch}")


# Arches whose forward accepts a ``steps`` override (multi-band capable).
DEPTH_CAPABLE = ("field2d", "field2d-attn", "field2d-attn-moe",
                 "field2d-attn-jev", "field3d-attn", "field4d-attn")

# A held-out position loss above this (nats) is a cell running away, not a
# hard token: settled fields fail at depth on a few of them, at 1e6 and up.
RUNAWAY_NATS = 50.0


def parse_depths(spec: str | None) -> list:
    """'8,16,32' -> [8, 16, 32]; None -> [None], the model's own depth."""
    return [int(d) for d in spec.split(",")] if spec else [None]


def parse_band_gardens(specs: list) -> dict:
    """``["8=/garden/a", "16=/garden/b"]`` -> ``{8: "/garden/a", 16: "/garden/b"}``.

    Each is a garden its band reads instead of the main one.
    """
    gardens = {}
    for spec in specs:
        depth, sep, path = spec.partition("=")
        depth, path = depth.strip(), path.strip()
        if not sep or not depth or not path:
            raise SystemExit(f"--band-garden expects DEPTH=DIR, got {spec!r}")
        if not depth.lstrip("-").isdigit():
            raise SystemExit(f"--band-garden depth is not an integer: {spec!r}")
        d = int(depth)
        if d in gardens:
            raise SystemExit(f"--band-garden names depth {d} twice")
        gardens[d] = path
    return gardens


def garden_dataset(garden_dir: str, seq_len: int):
    """A shard directory as a window dataset; stops if it holds no shards."""
    from nca_lm.data_pipeline import ShardDataset
    paths = sorted(glob.glob(os.path.join(garden_dir, "shard_*.npy")))
    if not paths:
        raise SystemExit(f"no shards in {garden_dir}")
    return ShardDataset(paths, seq_len=seq_len)


def holdout_dataset(garden_dir: str, seq_len: int, row: int = 64):
    """A holdout's windows. One shorter than a window is scored on as many
    whole rows as it has, not on nothing: a tier of one-sentence answers
    holds about a thousand held-out tokens, less than one long window."""
    dataset = garden_dataset(garden_dir, seq_len)
    if len(dataset):
        return dataset
    have = sum(len(shard) for shard in dataset.shards) - 1
    shorter = have // row * row
    if shorter < row:
        raise SystemExit(f"holdout {garden_dir} has {have + 1} tokens: too "
                         f"little to score (a row is {row})")
    print(f"  holdout {garden_dir} is shorter than a window: scored on "
          f"{shorter}-token ones", flush=True)
    return garden_dataset(garden_dir, shorter)


def band_weights(depths: list, mode: str, sizes=None) -> list:
    """Sampling probabilities over the bands.

    ``uniform``: every band equally likely. ``tokens``: proportional to the
    size of each band's garden (``sizes``), so one epoch is one pass over
    every garden and a small one is not gone round dozens of times while a
    large one is seen once (the distilled tiers differ about twentyfold
    in size). ``inv``: proportional to
    1/depth, so every band costs the same expected compute and the total
    grows with the number of bands, not with the deepest one (five octaves
    8..128 cost 2.6x a single band, not 31x).
    """
    if mode == "uniform":
        w = [1.0] * len(depths)
    elif mode == "tokens":
        if sizes is None or len(sizes) != len(depths):
            raise ValueError(f"band sampling {mode!r} needs a garden size per band")
        w = [float(n) for n in sizes]
        if min(w) <= 0:
            raise ValueError(f"band sampling {mode!r} over gardens of sizes {sizes}")
    elif mode == "inv":
        w = [1.0 / d for d in depths]
    else:
        raise ValueError(f"unknown band sampling {mode!r}")
    total = sum(w)
    return [x / total for x in w]


def band_ppl_str(depths: list, losses: list) -> str:
    """``'T8:50.1  T16:49.5'``: one perplexity per band, in band order."""
    return "  ".join(
        f"T{d if d is not None else '*'}:{math.exp(min(v, 20)):.1f}"
        for d, v in zip(depths, losses))


def model_score(results: list) -> float:
    """What early stopping and checkpoint selection minimise.

    The capped mean loss, averaged over bands. The raw mean of a deep
    band is its runaways — a handful of positions at 1e6 nats outvote
    every ordinary one — so minimising it picks the epoch where the tail
    happened to be smallest and stops while the model is still improving.
    """
    return sum(r["capped"] for r in results) / len(results)


def score_verdict(val_loss: float, best_val: float) -> str:
    """What an epoch's score means to early stopping: ``"best"`` (a new
    best), ``"waiting"`` (not finite, and no best yet: a deep band that
    overflows before the rule settles is a run still starting, not one out
    of patience), or ``"worse"``."""
    if val_loss < best_val - 1e-4:
        return "best"
    return "worse" if math.isfinite(val_loss) or math.isfinite(best_val) \
        else "waiting"


def grow_bands(state: dict, bands, old_bands=()) -> dict:
    """``state`` as the weights of a model with a readout per band in
    ``bands``, from a checkpoint that was read through ``old_bands`` (none:
    one shared readout). A band the checkpoint did not have starts from the
    readout of the nearest one it did, so a fine-tune onto deeper bands
    begins where the shallower ones ended. Everything else passes as it
    is; a model with exactly the checkpoint's bands gets ``state`` back."""
    bands = tuple(bands)
    if not bands:
        if "w_band" in state:
            raise SystemExit("that checkpoint was read through a readout per "
                             "band: fine-tune it with --band-readout too, or "
                             "its shared readout would be an untrained one")
        return state
    old = state.get("w_band")
    if old is None:
        if "w_out" not in state:
            return state
        reads = [state["w_out"]] * len(bands)
    else:
        old_bands = tuple(old_bands)
        if len(old_bands) != old.shape[0]:
            raise SystemExit(f"checkpoint has {old.shape[0]} band readouts "
                             f"and names bands {list(old_bands)}")
        if old_bands == bands:
            return state
        reads = [old[min(range(len(old_bands)), key=lambda k: abs(old_bands[k] - d))]
                 for d in bands]
    return {**state, "w_band": torch.stack([r.detach().clone() for r in reads])}


def token_loss(logits: torch.Tensor, y: torch.Tensor, clamp: float = 0.0,
               tail: float = 0.0) -> torch.Tensor:
    """Mean next-token loss; with ``clamp`` (nats) no position counts for more.

    A settled field fails at depth on a few hundredths of a percent of
    positions, and their losses run to 1e10. Unclamped, those few positions
    are the whole gradient of a deep band. Clamped with ``tail`` 0 they get
    no gradient at all, which keeps training stable but never heals them,
    and makes deep anchors self-delaying for a field that is still explosive
    there: they stay silent until the shallow bands have settled it. With
    ``tail`` > 0 a position beyond the clamp keeps a gradient shrunk to that
    fraction (``clamp + tail * (nll - clamp)``): bounded influence, so the
    runaway cells are still pulled back.
    """
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                          reduction="none")
    if clamp <= 0:
        return nll.mean()
    return torch.where(nll > clamp, clamp + tail * (nll - clamp), nll).mean()


def choose_bands(depths: list, weights, rng: "random.Random") -> list:
    """The bands one step anchors: all of them, or one drawn by ``weights``."""
    if not weights:
        return depths
    return [depths[rng.choices(range(len(depths)), weights)[0]]]


def with_auxiliary(loss: torch.Tensor, model, aux_weight: float) -> torch.Tensor:
    """``loss`` plus a routed rule's load-balancing term.

    The term is what the model's forward left on ``last_aux_loss``: the sum
    over the settled steps of the Switch loss, so it grows with the depth.
    It joins what is backpropagated and not the loss the log reports, which
    stays the token loss and so stays comparable across architectures.
    """
    aux = getattr(model, "last_aux_loss", None)
    return loss + aux_weight * aux if aux_weight and aux is not None else loss


def logits_and_states(model, x, steps):
    """The field's logits, and the states they were read from when the model
    keeps them for its decision heads (``None`` for a model without)."""
    if hasattr(model, "forward_states"):
        return model.forward_states(x, steps)
    return model(x, **({} if steps is None else {"steps": steps})), None


def band_step(model, x, y, depths: list, weights, rng: "random.Random",
              bf16: bool = False, clamp: float = 0.0, tail: float = 0.0,
              chosen: list | None = None, aux_weight: float = 0.0,
              extra_loss=None) -> float:
    """One optimizer step's forward and backward. Returns the loss value.

    Call ``optimizer.zero_grad()`` first and ``optimizer.step()`` after.
    ``depths == [None]`` trains at the model's own depth. With ``weights``
    None, every band is anchored every step and each band's graph is freed
    as soon as it has backpropagated (peak memory: one band, not all of
    them). With weights, one band is drawn per step, so the expected cost
    is sum_i p_i * T_i rather than sum_i T_i. ``clamp`` caps what one
    position may contribute to a band's loss and ``tail`` is the gradient
    a capped position keeps (see ``token_loss``).

    ``x`` and ``y`` are one batch, or ``{band: batch}`` when bands read
    different gardens. ``chosen`` is the bands already drawn by
    ``choose_bands``, for a caller that must know the band before it can
    fetch the batch. ``aux_weight`` adds a routed rule's load-balancing term
    (see ``with_auxiliary``). ``extra_loss(logits, states, y, depth)`` adds a
    term of its own, or None for none; it joins what is backpropagated and
    not the token loss the return value reports.
    """
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
           if bf16 else contextlib.nullcontext())
    if depths == [None]:
        with ctx:
            logits, states = logits_and_states(model, x, None)
            loss = token_loss(logits, y, clamp, tail)
            extra = (extra_loss(logits, states, y, None)
                     if extra_loss is not None else None)
            if extra is not None:
                loss = loss + extra
            with_auxiliary(loss, model, aux_weight).backward()
        return loss.item()
    if chosen is None:
        chosen = choose_bands(depths, weights, rng)
    if isinstance(x, dict) != isinstance(y, dict):
        raise TypeError("x and y are both one batch, or both a {band: batch} "
                        "dictionary")
    total = 0.0
    for d in chosen:
        xd, yd = (x[d], y[d]) if isinstance(x, dict) else (x, y)
        with ctx:
            logits, states = logits_and_states(model, xd, d)
            part = token_loss(logits, yd, clamp, tail)
            extra = (extra_loss(logits, states, yd, d)
                     if extra_loss is not None else None)
            backward = part + (0 if extra is None else extra)
            with_auxiliary(backward / len(chosen), model, aux_weight).backward()
        total += (part / len(chosen)).item()
    return total


def _squared_norm_f64(g: torch.Tensor, chunk: int = 1 << 20) -> float:
    """Sum of squares in float64, chunk by chunk (no copy of the whole tensor)."""
    flat = g.reshape(-1)
    return sum(flat[i:i + chunk].double().pow(2).sum().item()
               for i in range(0, flat.numel(), chunk))


def clip_grad_norm_safe(parameters, max_norm: float) -> tuple[float, bool]:
    """Clip gradients to ``max_norm``; returns ``(norm, finite)``.

    ``torch.nn.utils.clip_grad_norm_`` squares gradients in fp32. A deep
    band's can reach 1e21: the squared norm overflows to inf, the clip
    coefficient is 0, and the step is silently reduced to nothing. Here
    each parameter's norm is combined in float64, and one that overflows
    fp32 is measured in float64 chunk by chunk. A gradient that is itself
    non-finite is reported, never clipped: the caller skips the step.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0, True
    squares = 0.0
    for g in grads:
        norm = g.norm().item()
        if not math.isfinite(norm):
            if not bool(torch.isfinite(g).all()):
                return float("inf"), False
            norm = math.sqrt(_squared_norm_f64(g))
        squares += norm * norm
    total = math.sqrt(squares)
    if total > max_norm:
        scale = max_norm / (total + 1e-6)
        for g in grads:
            g.mul_(scale)
    return total, True


def get_device(requested: str = "auto") -> torch.device:
    """``auto`` takes CUDA where it is there and the CPU otherwise; ``cuda``
    refuses to run without it. A card that falls off the bus leaves CUDA
    unavailable to every process on the machine, and a long run that
    quietly carried on on the CPU would look alive for days.
    """
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "cuda":
        raise SystemExit("CUDA was asked for (--device cuda) and is not available;"
                         " not falling back to the CPU")
    return torch.device("cpu")


def count_params(m: NCA_LM) -> int:
    return sum(p.numel() for p in m.parameters())


def train(args):
    device = get_device(args.device)
    torch.manual_seed(args.seed)

    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    # --- data ---
    if args.shards_dir:
        # Memory-mapped token shards from the data pipeline (big gardens).
        from nca_lm.data_pipeline import ShardDataset
        shard_paths = sorted(glob.glob(os.path.join(args.shards_dir,
                                                    "shard_*.npy")))
        if not shard_paths:
            raise SystemExit(f"no shards in {args.shards_dir}")
        full_ds = ShardDataset(shard_paths, seq_len=args.seq_len)
        if getattr(args, "val_shards_dir", None):
            # A garden with a package-level holdout: validation is its own
            # shard directory, never the tail of the training stream.
            val_paths = sorted(glob.glob(os.path.join(args.val_shards_dir,
                                                      "shard_*.npy")))
            if not val_paths:
                raise SystemExit(f"no shards in {args.val_shards_dir}")
            ds, vds = full_ds, holdout_dataset(args.val_shards_dir, args.seq_len,
                                               args.grid_width)
            print(f"shards: {len(shard_paths)} train files ({len(ds):,} windows), "
                  f"{len(val_paths)} holdout files ({len(vds):,} val windows)")
        else:
            # Hold out the tail ~5% of windows as validation.
            n_val = max(1, int(full_ds.total * 0.05))
            split = full_ds.total - n_val
            train_ds = torch.utils.data.Subset(full_ds, range(0, split))
            val_ds = torch.utils.data.Subset(full_ds, range(split, full_ds.total))
            ds, vds = train_ds, val_ds
            print(f"shards: {len(shard_paths)} files, {full_ds.total:,} windows "
                  f"({len(val_ds):,} val)")
    elif args.only_distilled:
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

    # A garden ships its own tokenizer; never retrain one on other text.
    tok_path = (getattr(args, "tokenizer", None)
                or os.path.join(DATA_DIR, f"bpe-{args.vocab}.json"))
    if os.path.exists(tok_path):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)
        print(f"tokenizer: loaded {tok_path}")
    elif args.shards_dir:
        # Shard mode with no tokenizer file: train one on fresh code text
        # (the shard garden is already tokenized with the same vocab).
        from nca_lm.code_data import collect_code
        tok = train_tokenizer(collect_code(20_000_000),
                              vocab_size=args.vocab, path=tok_path)
        print(f"tokenizer: trained from code harvest, "
              f"vocab={tok.get_vocab_size():,}")
    else:
        tok = train_tokenizer(text, vocab_size=args.vocab, path=tok_path)
        print(f"tokenizer: trained, vocab={tok.get_vocab_size():,}")

    if not args.shards_dir:
        ids = torch.tensor(tok.encode(text).ids, dtype=torch.long)
        print(f"tokens: {len(ids):,}")

        # Hold out the tail 5% as validation.
        split = int(len(ids) * 0.95)
        train_ids, val_ids = ids[:split], ids[split:]

        ds = SlidingWindowDataset(train_ids, seq_len=args.seq_len,
                                  stride=args.seq_len)
        vds = SlidingWindowDataset(val_ids, seq_len=args.seq_len,
                                   stride=args.seq_len)

    dl = torch.utils.data.DataLoader(
        ds, batch_size=args.batch, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    vdl = torch.utils.data.DataLoader(
        vds, batch_size=args.batch, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    print(f"train windows: {len(ds):,}  val windows: {len(vds):,}  batch: {args.batch}")

    # Bands with their own gardens: a loader each, drawn from only when their
    # band is chosen, and their own holdout to be scored on.
    band_gardens = parse_band_gardens(args.band_garden)
    if band_gardens and not (args.shards_dir and args.val_shards_dir):
        raise SystemExit("--band-garden needs --shards-dir and --val-shards-dir")
    strangers = sorted(set(band_gardens) - set(parse_depths(args.multi_depth)))
    if strangers:
        raise SystemExit(f"--band-garden names depths {strangers} that are not "
                         f"bands; --multi-depth is {args.multi_depth!r}")
    band_loaders, band_vdls, band_vds = {}, {}, {}
    for d, gdir in band_gardens.items():
        train_set = garden_dataset(gdir, args.seq_len)
        band_vds[d] = holdout_dataset(os.path.join(gdir, "holdout"), args.seq_len,
                                      args.grid_width)
        band_loaders[d] = torch.utils.data.DataLoader(
            train_set, batch_size=args.batch, shuffle=True,
            num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
            drop_last=True)
        band_vdls[d] = torch.utils.data.DataLoader(
            band_vds[d], batch_size=args.batch, shuffle=False,
            num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
            drop_last=False)
        if len(train_set) < args.batch:
            raise SystemExit(f"band {d}: {len(train_set)} train windows in {gdir} "
                             f"is fewer than one batch of {args.batch}; a "
                             "shorter --seq-len or --batch")
        print(f"band {d}: own garden {gdir} ({len(train_set):,} train windows, "
              f"{len(band_vds[d]):,} holdout windows)")

    # Settling depths to anchor (multi-band training).
    depth_list = parse_depths(args.multi_depth)
    if len(depth_list) > 1 and args.arch not in DEPTH_CAPABLE:
        print(f"warning: multi-depth anchoring needs a depth-capable arch "
              f"{DEPTH_CAPABLE}; arch={args.arch} trains at a single depth")
        depth_list = [None]
    band_probs = None
    band_rng = random.Random(args.seed)
    if len(depth_list) > 1:
        sampling = getattr(args, "band_sampling", "all")
        if sampling != "all":
            band_probs = band_weights(
                depth_list, sampling,
                sizes=[len(band_loaders[d].dataset) if d in band_loaders else len(ds)
                       for d in depth_list] if sampling == "tokens" else None)
        print("multi-band training: depths "
              f"{depth_list}, "
              + (f"one band per step with probabilities "
                 f"{[round(p, 3) for p in band_probs]}" if band_probs
                 else "every band every step"))

    if args.clock and args.arch != "field2d-attn":
        print(f"warning: --clock is built for field2d-attn; arch={args.arch} "
              "trains without one")

    @torch.no_grad()
    def evaluate(steps=None, max_batches=None, loader=None) -> dict:
        """Held-out statistics at one depth.

        ``loss`` is the mean. ``capped`` is the mean with no position
        counting for more than ``RUNAWAY`` nats, and ``runaway`` is the
        share of positions beyond it: a settled field fails at depth on a
        few hundredths of a percent of positions whose losses reach 1e10,
        and the mean alone reports nothing else. ``max_batches`` stops
        after that many batches of ``loader`` (the cheap learning-curve
        points); the epoch-end score uses all of ``vdl``.
        """
        model.eval()
        total, capped, hot, n = 0.0, 0.0, 0, 0
        seen_logits, seen_labels = {}, {}
        for i, (x, y) in enumerate(vdl if loader is None else loader):
            if max_batches is not None and i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            logits, states = logits_and_states(model, x, steps)
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                  y.reshape(-1), reduction="none")
            total += nll.sum().item()
            capped += nll.clamp(max=RUNAWAY_NATS).sum().item()
            hot += int((nll > RUNAWAY_NATS).sum())
            n += nll.numel()
            if head_names:
                for name, head_logits in model.decisions(states).items():
                    seen_logits.setdefault(name, []).append(
                        head_logits.detach().reshape(-1, head_logits.size(-1)))
                    seen_labels.setdefault(name, []).append(
                        head_labels(name, logits, y, steps).reshape(-1))
        model.train()
        if n == 0:
            print(f"  warning: nothing held out to score at depth {steps}",
                  flush=True)
        n = max(n, 1)
        result = {"loss": total / n, "capped": capped / n, "runaway": hot / n}
        if seen_logits:
            from nca_lm import jev
            result["heads"] = jev.head_scores(
                {k: torch.cat(v) for k, v in seen_logits.items()},
                {k: torch.cat(v) for k, v in seen_labels.items()})
        return result

    def report(label: str, results: list, suffix: str = "") -> None:
        """The mean per band, then (for bands) the capped mean and the share
        of positions that ran away at each band."""
        print(f"{label}val {band_ppl_str(depth_list, [r['loss'] for r in results])}"
              f"{suffix}", flush=True)
        if len(depth_list) > 1:
            runaway = "  ".join(f"{r['runaway']:.3%}" for r in results)
            print(f"{' ' * len(label)}capped val "
                  f"{band_ppl_str(depth_list, [r['capped'] for r in results])}"
                  f"  runaway {runaway}", flush=True)
        scored = [(d, r["heads"]) for d, r in zip(depth_list, results)
                  if r.get("heads")]
        if scored:
            from nca_lm import jev
            print(f"{' ' * len(label)}heads     "
                  + "  ".join(f"T{d}: {jev.scores_str(h)}" for d, h in scored),
                  flush=True)

    def band_loader(d, every_window: bool):
        """What band ``d`` is scored on: its own garden's holdout when it has
        one, the main holdout otherwise. ``every_window`` takes all of it;
        otherwise the same shuffled head every time, because a head of the
        shard file is just whichever package was harvested first."""
        if every_window and d in band_vdls:
            return band_vdls[d]
        g = torch.Generator().manual_seed(args.seed + 1)
        return torch.utils.data.DataLoader(
            band_vds.get(d, vds), batch_size=args.batch, shuffle=True,
            drop_last=False, num_workers=0, generator=g)

    # Decision heads (field2d-attn-jev): what each is taught against. The
    # tier head learns the rank of a band's own garden among them all, and
    # nothing on a window from the main garden.
    from nca_lm.model_2d_attn_jev import DEFAULT_HEADS, HEADS
    head_names = ([h for h in args.heads.split(",") if h] if args.heads
                  else (list(DEFAULT_HEADS) if args.arch == "field2d-attn-jev" else []))
    unknown = [h for h in head_names if h not in HEADS]
    if unknown:
        raise SystemExit(f"--heads: unknown {unknown}; choose from {list(HEADS)}")
    if head_names and args.arch != "field2d-attn-jev":
        raise SystemExit("--heads needs --arch field2d-attn-jev")
    stop_ids = ([int(t) for t in args.stop_ids.split(",")] if args.stop_ids
                else [i for i in (tok.token_to_id("<|im_end|>"),
                                  tok.token_to_id("<|eos|>")) if i is not None])
    if "stop" in head_names and not stop_ids:
        raise SystemExit("a stop head needs --stop-ids: the tokenizer has "
                         "neither <|im_end|> nor <|eos|>")
    tier_index = {d: i for i, d in enumerate(sorted(band_gardens))}

    def head_labels(name, logits, y, depth):
        from nca_lm import jev
        if name == "right":
            return jev.right_labels(logits, y)
        if name == "stop":
            return jev.stop_labels(y, stop_ids)
        if name == "tier":
            return jev.tier_labels(y, tier_index.get(depth))
        raise ValueError(f"no head named {name!r}")

    def head_extra(logits, states, y, depth):
        """The heads' calibration losses, weighted, or None."""
        from nca_lm import jev
        head_logits = model.decisions(states)
        labels = {name: head_labels(name, logits, y, depth)
                  for name in head_logits}
        losses = jev.head_losses(head_logits, labels, kind=model.head_kind)
        return args.head_weight * sum(losses.values()) if losses else None

    # A readout per band (field2d-attn, field2d-attn-jev): depth
    # chooses the policy, where a shared readout blends the bands.
    if args.band_readout and (len(depth_list) < 2 or depth_list[0] is None):
        raise SystemExit("--band-readout needs --multi-depth with at least "
                         "two bands")
    band_depths = tuple(depth_list) if args.band_readout else ()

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
            grad_checkpoint=args.grad_checkpoint, clock=args.clock,
            clock_read=args.clock_read, band_depths=band_depths,
        )
    elif args.arch == "field2d-attn-moe":
        from nca_lm.model_2d_attn_moe import NCA2DAttnMoE_LM
        model = NCA2DAttnMoE_LM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            grid_width=args.grid_width, n_steps=max(1, args.steps),
            experts=args.experts, top_k=args.top_k, dropout=args.dropout,
            seed=args.seed, grad_checkpoint=args.grad_checkpoint,
        )
    elif args.arch == "field2d-attn-jev":
        from nca_lm.model_2d_attn_jev import NCA2DAttnJev_LM
        model = NCA2DAttnJev_LM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            grid_width=args.grid_width, n_steps=max(1, args.steps),
            dropout=args.dropout, seed=args.seed,
            grad_checkpoint=args.grad_checkpoint, clock=args.clock,
            clock_read=args.clock_read, band_depths=band_depths,
            heads=head_names,
            tiers=args.tiers or max(2, len(band_gardens)),
            head_kind=args.head_kind,
        )
        # the checkpoint records the count the heads were built with
        args.tiers = model.tiers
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
            seed=args.seed, grad_checkpoint=args.grad_checkpoint,
        )
    elif args.arch == "field4d-attn":
        from nca_lm.model_4d_attn import NCA4DAttn_LM
        model = NCA4DAttn_LM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            grid_width=args.grid_width, grid_height=args.grid_height,
            grid_depth=args.grid_depth, grid_layers=args.grid_layers,
            n_steps=max(1, args.steps), dropout=args.dropout,
            seed=args.seed, grad_checkpoint=args.grad_checkpoint,
        )
    elif args.arch == "field4d":
        from nca_lm.model_4d import NCA4D_LM
        model = NCA4D_LM(
            vocab_size=tok.get_vocab_size(),
            d_model=args.d_model, hidden=args.hidden,
            grid_width=args.grid_width, grid_height=args.grid_height,
            grid_depth=args.grid_depth, grid_layers=args.grid_layers,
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
    if hasattr(model, "ckpt_segment"):
        model.ckpt_segment = args.ckpt_segment
    if args.zero_init_rule:
        # Before any --init-from / --resume load, which bring their own weights.
        core.zero_init_rule(model)
        print("rule init: identity (last layer zero)")
    arch_desc = {
        "attn": f"arch=attn loops={args.steps} heads=4",
        "field2d-attn": (f"arch=field2d-attn grid_width={args.grid_width} "
                         f"steps={args.steps} +attention-hop"),
        "field2d-attn-moe": (f"arch=field2d-attn-moe grid_width={args.grid_width} "
                             f"steps={args.steps} +attention-hop "
                             f"experts={args.experts} top_k={args.top_k}"),
        "field2d-attn-jev": (f"arch=field2d-attn-jev grid_width={args.grid_width} "
                             f"steps={args.steps} +attention-hop "
                             f"heads={head_names} "
                             f"clock={args.clock}"),
        "field3d": (f"arch=field3d grid={args.grid_width}x{args.grid_height} "
                    f"steps={args.steps} (reach ~{args.steps * args.grid_width * args.grid_height} tokens)"),
        "field3d-attn": (f"arch=field3d-attn grid={args.grid_width}x{args.grid_height} "
                         f"steps={args.steps} +attention-hop "
                         f"(reach ~{args.steps * args.grid_width * args.grid_height} tokens)"),
        "field2d": (f"arch=field2d grid_width={args.grid_width} "
                    f"steps={args.steps} "
                    f"(reach ~{args.steps * args.grid_width} tokens)"),
        "field4d": (f"arch=field4d grid={args.grid_width}x{args.grid_height}x"
                    f"{args.grid_depth}x{args.grid_layers} steps={args.steps} "
                    f"(reach ~{args.steps * args.grid_width * args.grid_height * args.grid_depth} tokens)"),
        "field4d-attn": (f"arch=field4d-attn grid={args.grid_width}x"
                         f"{args.grid_height}x{args.grid_depth}x{args.grid_layers} "
                         f"steps={args.steps} +attention-hop"),
    }.get(args.arch, f"arch=field radius={args.radius} steps={args.steps}")
    print(f"model params: {count_params(model):,}")
    print(f"architecture: d_model={args.d_model} hidden={args.hidden} {arch_desc}")

    # --- resume/fresh handling (before anything expensive) ---
    if args.ckpt_dir:
        os.makedirs(args.ckpt_dir, exist_ok=True)
    ckpt_path = checkpoint_path_for(args.arch, args.ckpt_dir)
    marker_path = marker_path_for(args.arch, args.ckpt_dir)
    if args.fresh:
        for p in (ckpt_path, marker_path):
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
    skipped_steps = 0
    best_state = None
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device,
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
    elif args.init_from:
        if not os.path.exists(args.init_from):
            raise SystemExit(f"--init-from {args.init_from}: no such checkpoint "
                             "(a fine-tune asked for is not a run from scratch)")
        ckpt = torch.load(args.init_from, map_location=device,
                          weights_only=False)
        from nca_lm.model_2d_attn import bands_from_config
        old_bands = bands_from_config(ckpt.get("config", {}))
        model.load_state_dict(grow_bands(
            ckpt["state_dict"], getattr(model, "band_depths", ()), old_bands))
        grown = list(getattr(model, "band_depths", ()))
        print(f"initialized from {args.init_from} "
              f"(teacher val {ckpt.get('best_val', '?')})"
              + (f", readouts {list(old_bands) or 'shared'} -> {grown}"
                 if grown and tuple(old_bands) != tuple(grown) else ""))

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
        # A band's garden is shuffled per epoch under its own seed. A
        # mid-epoch resume restarts these from the top: which band each step
        # drew is not replayed either (the band RNG is not in the checkpoint).
        band_iters = {}
        for d, loader in band_loaders.items():
            g = torch.Generator()
            g.manual_seed(args.seed + epoch + d)
            loader.generator = g
            band_iters[d] = iter(loader)

        def band_next(d):
            """The band garden's next batch; a garden shorter than the epoch
            is reshuffled and gone round again."""
            try:
                return next(band_iters[d])
            except StopIteration:
                band_iters[d] = iter(band_loaders[d])
                return next(band_iters[d])

        if epoch == start_epoch and steps_into_epoch:
            for _ in range(steps_into_epoch):
                next(dl_iter, None)
            print(f"  skipped {steps_into_epoch} batches (resume)",
                  flush=True)
        total_loss = 0.0
        counted_steps = 0
        epoch_batches = 0
        for x, y in dl_iter:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            # Single band, every band each step, or one sampled band — the
            # same weights must stay coherent wherever they are anchored.
            chosen = choose_bands(depth_list, band_probs, band_rng)
            bx, by = x, y
            if band_iters and chosen != [None]:
                # A band with its own garden reads that garden's next batch,
                # so the band has to be drawn before the batch is fetched.
                own = {d: tuple(t.to(device, non_blocking=True) for t in band_next(d))
                       for d in set(chosen) if d in band_iters}
                if own:
                    bx = {d: own[d][0] if d in own else x for d in chosen}
                    by = {d: own[d][1] if d in own else y for d in chosen}
            loss = band_step(model, bx, by, depth_list, band_probs, band_rng,
                             bf16=bf16_enabled, clamp=args.band_loss_clamp,
                             tail=args.band_loss_tail, chosen=chosen,
                             aux_weight=args.aux_weight,
                             extra_loss=head_extra if head_names else None)
            grad_norm, finite = clip_grad_norm_safe(model.parameters(), 1.0)
            if finite:
                opt.step()
            else:
                # One poisoned update costs the run; a skipped step costs nothing.
                skipped_steps += 1
                print(f"  step {step}: non-finite gradient (norm {grad_norm}), "
                      f"step skipped ({skipped_steps} so far)", flush=True)
            sched.step()
            # A skipped step's loss is NaN by construction; it must not turn
            # the epoch average into NaN.
            if math.isfinite(loss):
                total_loss += loss
                counted_steps += 1
            step += 1
            epoch_batches += 1
            steps_into_epoch += 1
            if step % 50 == 0:
                ppl = math.exp(min(loss, 20))
                print(f"  step {step:>6}  loss {loss:.4f}  ppl {ppl:.1f}  "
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
                }, ckpt_path)
            if args.eval_every and step % args.eval_every == 0:
                # Learning-curve point on a fixed random subset of the
                # holdout, so single-pass runs can be compared mid-flight.
                n_batches = (math.ceil(args.eval_windows / args.batch)
                             if args.eval_windows else None)
                mid = [evaluate(d, n_batches,
                                band_loader(d, False) if n_batches else None)
                       for d in depth_list]
                report(f"  eval step {step:>6}  ", mid, f"  ({time.time()-t0:.0f}s)")

        epoch_loss = total_loss / max(counted_steps, 1)
        steps_into_epoch = 0
        # A large model's whole holdout takes hours; a fixed head of it scores
        # every epoch the same way, and the mid-flight points already use it.
        epoch_batches = (math.ceil(args.epoch_eval_windows / args.batch)
                         if args.epoch_eval_windows else None)
        if epoch_batches is None:
            # Said out loud, because the whole holdout can take half an hour
            # at three depths with nothing written: a log that has gone
            # quiet is not a run that has stalled.
            print(f"  epoch done: scoring the whole holdout at "
                  f"{len(depth_list)} depth(s) before the epoch line",
                  flush=True)
        vals = [evaluate(d, epoch_batches,
                        band_loader(d, True) if epoch_batches else band_vdls.get(d))
                for d in depth_list]
        val_loss = model_score(vals)
        report(f"epoch {epoch+1}/{args.epochs}  train loss {epoch_loss:.4f} ", vals,
               f"  ({time.time()-t0:.0f}s)")

        # Early stopping + best-checkpoint tracking (best_state on CPU), on
        # the capped score: a resumed run whose stored ``best_val`` is a raw
        # mean simply records a new best on its first epoch.
        if score_verdict(val_loss, best_val) == "best":
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_count = 0
        elif score_verdict(val_loss, best_val) == "waiting":
            if epoch == start_epoch or (epoch + 1) % 10 == 0:
                print(f"  no finite score yet at epoch {epoch+1}: a band "
                      "still overflows, patience not counted", flush=True)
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
        }, ckpt_path)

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
    with open(marker_path, "w") as f:
        f.write(f"best val {best_val:.4f}\n")
    print(f"saved model -> {out}  (best val loss {best_val:.4f}, "
          f"{skipped_steps} steps skipped for non-finite gradients)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", choices=["books", "code"], default="books")
    p.add_argument("--shards-dir", type=str, default=None,
                   help="token shard dir from data_pipeline (overrides corpus)")
    p.add_argument("--arch", choices=["field", "attn", "field2d", "field2d-attn",
                                      "field2d-attn-moe", "field2d-attn-jev",
                                      "field3d", "field3d-attn", "field4d",
                                      "field4d-attn"],
                   default="field")
    p.add_argument("--grid-width", type=int, default=64,
                   help="2D/3D/4D wrapped-grid width")
    p.add_argument("--grid-height", type=int, default=8,
                   help="3D/4D wrapped-grid height")
    p.add_argument("--grid-depth", type=int, default=4,
                   help="4D wrapped-grid depth (arch=field4d)")
    p.add_argument("--grid-layers", type=int, default=2,
                   help="4D wrapped-grid layers (arch=field4d)")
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
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                   help="cuda refuses to run without it instead of falling back to "
                        "the CPU")
    p.add_argument("--fresh", action="store_true",
                   help="delete checkpoint + completion marker at start")
    p.add_argument("--ckpt-dir", default=None,
                   help="where the rolling checkpoint and completion marker "
                        "live (default: data/)")
    p.add_argument("--epoch-eval-windows", type=int, default=0,
                   help="score each epoch on this many holdout windows instead "
                        "of all of them (0 = all)")
    p.add_argument("--save-every", type=int, default=500,
                   help="mid-epoch checkpoint interval in steps (0=off)")
    p.add_argument("--eval-every", type=int, default=0,
                   help="mid-epoch validation interval in steps (0=off)")
    p.add_argument("--eval-windows", type=int, default=256,
                   help="holdout windows per mid-epoch validation (0=all)")
    p.add_argument("--bf16", action="store_true",
                   help="bf16 autocast (NVIDIA tensor cores)")
    p.add_argument("--optim8bit", action="store_true",
                   help="bitsandbytes AdamW8bit (smaller optimizer states)")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="activation checkpointing (big models, small VRAM)")
    p.add_argument("--ckpt-segment", type=int, default=1,
                   help="with --grad-checkpoint: segments of this many settling "
                        "steps are recomputed together, so fewer states are kept "
                        "for a deep band")
    p.add_argument("--zero-init-rule", action="store_true",
                   help="start the rule as the identity map (last layer zero): "
                        "an untrained field grows 1.47x per step, which overflows "
                        "a 128-step band before the first epoch ends")
    p.add_argument("--band-loss-clamp", type=float, default=0.0,
                   help="cap on what one position may add to a band's loss, in "
                        "nats (0=off). Deep bands otherwise consist of a few "
                        "runaway positions whose losses reach 1e10.")
    p.add_argument("--band-loss-tail", type=float, default=0.0,
                   help="fraction of its gradient a capped position keeps "
                        "(0=silent). Small values pull runaway cells back "
                        "without letting them dominate the band.")
    p.add_argument("--multi-depth", type=str, default=None,
                   help="comma-separated settling depths to anchor, e.g. "
                        "8,16,32 (depth-capable arches only)")
    p.add_argument("--band-sampling",
                   choices=["all", "uniform", "tokens", "inv"], default="all",
                   help="all: every band every step (cost = sum of depths). "
                        "uniform: one random band per step. tokens: one band "
                        "per step with probability proportional to its "
                        "garden's size. inv: one band per step with "
                        "probability proportional to 1/depth, so cost grows "
                        "with the number of bands, not the deepest")
    p.add_argument("--band-garden", action="append", default=[],
                   metavar="DEPTH=DIR",
                   help="anchor band DEPTH on DIR's shards and score it on "
                        "DIR's holdout instead of the main garden "
                        "(repeatable). Bands then see different data, as "
                        "when each depth is taught its own answer tier")
    p.add_argument("--clock", type=int, default=0, metavar="STEPS",
                   help="field2d-attn: a learned per-step signal for the "
                        "first STEPS steps (0 = none). Without it the rule "
                        "is the same at every step, so depth can only mean "
                        "'more settled'")
    p.add_argument("--band-readout", action="store_true",
                   help="field2d-attn: a readout per band of --multi-depth, "
                        "so each depth says what it has to say in its own "
                        "voice (vocab x d_model per band)")
    p.add_argument("--clock-read", action="store_true",
                   help="field2d-attn: the readout reads the settled state "
                        "through the last step's clock vector too, so the "
                        "depth is legible where the answer is written")
    p.add_argument("--experts", type=int, default=8,
                   help="field2d-attn-moe: experts behind the rule's router")
    p.add_argument("--top-k", type=int, default=1,
                   help="field2d-attn-moe: experts each cell consults a step")
    p.add_argument("--aux-weight", type=float, default=0.01,
                   help="field2d-attn-moe: weight of the load-balancing term, "
                        "summed over the settled steps")
    p.add_argument("--heads", type=str, default="", metavar="NAMES",
                   help="field2d-attn-jev: decision heads on every cell, "
                        "comma-separated from right,stop,tier (default: "
                        "right,stop; tier only when named)")
    p.add_argument("--head-weight", type=float, default=1.0,
                   help="field2d-attn-jev: weight of the heads' calibration "
                        "losses against the token loss")
    p.add_argument("--head-kind", choices=["brier", "log"], default="brier",
                   help="field2d-attn-jev: the proper scoring rule the heads "
                        "are trained with")
    p.add_argument("--tiers", type=int, default=0,
                   help="field2d-attn-jev: choices of the tier head (default: "
                        "the number of band gardens)")
    p.add_argument("--stop-ids", type=str, default=None, metavar="IDS",
                   help="field2d-attn-jev: token ids that end a turn for the "
                        "stop head (default: <|im_end|> and <|eos|> if the "
                        "tokenizer has them)")
    p.add_argument("--val-shards-dir", type=str, default=None,
                   help="separate validation shard dir (a garden's package-"
                        "level holdout); default: the tail 5%% of --shards-dir")
    p.add_argument("--tokenizer", type=str, default=None,
                   help="tokenizer JSON (a garden's own); default: data/bpe-<vocab>.json")
    p.add_argument("--num-workers", type=int, default=2,
                   help="DataLoader workers; 0 avoids worker deadlocks "
                        "(mmap shard datasets barely need them)")
    p.add_argument("--seed", type=int, default=0)
    train(p.parse_args())