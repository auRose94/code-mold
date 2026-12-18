# NCA-LM — A Neural Cellular Automaton Language Model

An alien text generator built from unconventional means. No attention (bar
one optional hop, below). No recurrence. No backpropagation through layers in
the usual sense.

Instead: a **1D field of cells** evolves synchronously under a single shared
neural rule until it settles into an attractor, and the settled field is read
out as next-token logits. The model is trained with dense next-token
supervision at every position via backpropagation-through-time.

## Why it's unconventional

- **No attention, no RNN recurrence.** Context propagates through the field by
  repeated local rule application — like ink bleeding through paper, or a
  cellular automaton converging to a stable pattern.
- **One tiny shared rule** (~30K–300K params total) applied to every cell at
  every timestep, rather than millions of position-specific weights.
- **The field "settles."** Generation is an equilibrium process: add a cell,
  let the field relax, read the answer.
- **Incremental generation is exact and cheap.** Because cells only perceive
  leftward (strict causality), appending a token never changes existing cells'
  per-timestep trajectories. Generation caches the field trajectory and evolves
  only the new cell against those snapshots — verified per-step equivalent to
  full batch recomputation by unit test (with scaled weights, so the check is
  non-vacuous).
- **Not alone.** TextNCA (Mittal et al., Findings of EMNLP 2026;
  arXiv:2608.02050) is a concurrent 1D causal NCA language model, and it
  reports the same settling-depth behaviour measured here: an optimum at the
  trained iteration count with U-shaped degradation beyond, and — when
  trained with a randomised count — an inference-time iteration knob that
  costs perplexity. Two independent lines agreeing is worth more than either
  alone. What this repo adds: wrapped 2D/3D/4D fields, exact incremental
  generation, the norm-growth mechanism behind the valley and the plateau,
  and salt-and-food RLVR. (arXiv:2603.10055 uses NCAs to make *data* for
  language models, not as one.)

## Architecture

```
tokens ──> embedding ──> 1D cell field (B, L, D)
                           │
                           ▼  (shared rule, T timesteps, synchronous)
                     ┌─────────────────┐
                     │ perceive: self  │
                     │ + R left cells  │
                     │ MLP -> delta    │
                     │ state += delta  │
                     └─────────────────┘
                           │
                           ▼
                      readout MLP ──> logits (B, L, V)
```

- `radius`: causal left-neighborhood (cells see themselves + R to the left)
- `steps`: evolution timesteps (BPTT depth)
- `d_model`/`hidden`: cell state and rule widths

## NCA-2D — the code mold gets its medium back

`--arch field2d --grid-width 64`: the classic NCA promoted out of its 1D
prison. Token `i` lives on a wrapped fixed-width grid at `(i // W, i % W)`;
each cell perceives `[self, left, up-left, up, up-right]` — and in raster
order **all five are strictly behind `i`**, including the sneaky up-right
(token `i - W + 1`). The wrap *is* causality: a line-start cell reads the
previous line's end via its up-left neighbor being masked, and context
diffuses one **row** per step, so reach = `steps × width` (16 × 64 = 1,024
tokens vs 1D's 320) at ~4× cheaper per-step cost (5 neighbors, not 21).

A/B at matched 2.2M scale: val ppl 33.6 vs 1D's 34.1 (tie), battery tie,
**trains 2× faster** — which is why the scaled run (8M params) uses this
shape. Incremental generation stays exact via the same trajectory-caching
discipline, verified per-step across row boundaries.

## NCA-3D, the attention hop, and NCA-4D

`--arch field3d`: a layer above the paper. The grid gains a height `H`; a
cell perceives self, left, up-left, up, up-right **plus the full 3x3 slab
one plane behind it** (13 neighbors). All are strictly behind the cell in
reading order, so a z-neighbor is a direct, undiluted link ~`W*H` tokens
back — context no longer has to diffuse there hop by hop.

`--arch field2d-attn` / `field3d-attn` (`nca_lm/core_attn.py`): one more
percept slot — a causal single-head attention pool over the entire past.
The hypothesis under test: if task-binding failed because the task signal
*dilutes* across diffusion hops, direct access to the past should fix it at
matched scale. `field3d-attn` is the shape that scales; every large run
uses it.

`--arch field4d`: four dimensions, because the question had to be asked.
Tokens live at `(x, y, z, l)` in a hyper-prism and perceive 40 neighbors: a
27-cell slab from the layer behind, a 3x3 plane from the depth behind, a
row, and the left cell. Each axis is another scale of shortcut (~`W`,
~`W*H`, ~`W*H*Z` tokens). An A/B against the 3D field at matched 2.79M has
been running since December 2026.

## NCA-Coder — the agentic variant

The same architecture, retrained as a code model (`--corpus code`):

- **Corpus**: Python stdlib (PSF license, test suites excluded) + this repo's
  own source. Two text types: raw files for fluency, and **task pairs** —
  `# Task: <docstring summary>` + function source. Every stdlib docstring is a
  free instruction-following example.
- **Wider field**: radius 20 × 16 steps over seq_len 320 (receptive field
  covers the whole context).
- **Agent scaffold** (`agent.py`): task → prompt → generate → extract →
  execute in an isolated `python -I` subprocess with timeout → feed errors
  back → retry, bounded. The loop is real agentic harness code, model-agnostic
  by design.
- 2.47M params, vocab 8192. Expect code that is *plausible, occasionally
  runnable, and always surprising*. The point is the mechanism, not the SWE
  benchmark score.

```bash
python3 train.py --corpus code --vocab 8192 --radius 20 --seq-len 320 ...
python3 agent.py --task "print the squares 1 to 5" --attempts 3
python3 generate.py --model data/model-books.pt \
    --tokenizer data/final-tokenizer-books.json --prompt "Alice was"   # prose model
```

## LoopedLM — the attention sibling

`--arch attn`: a **Universal-Transformer-style looped model** — one shared
pre-LN block (4-head causal attention + MLP) applied K times. Same discipline
as the NCA (shared rule, iteration = computation), but context binds through
attention lookup instead of local field diffusion. ~2.2M params with vocab
8192; the shared block is under 200K of those.

Keeps the project's signature property: **exact incremental generation** via
a per-loop KV cache, verified per-step against batch recomputation (both
argmax and logits-level, with scaled weights).

Rationale: the NCA coder's measured deficit was *content binding across
distance* (context helps syntax, not task semantics — even one-shot).
Attention is the standard cure; the looped form keeps the alien spirit and
connects to Universal Transformer (1807.03819), PonderNet (2107.05407), and
Looped Transformers for Length Generalization (2409.15647). Phase-2 idea:
adaptive loop counts (learn to ponder) — the "dynamic and adaptable" ask.

## Distillation

`distill_pairs.py` turns a local teacher (e.g. Qwen via `llama-server`, an
OpenAI-compatible endpoint) into a task→solution pair generator: stdlib
docstring tasks in, executable-solution-filtered JSONL pairs out
(`--distilled` wires them into training). Honest filter limit documented in
code: it validates that solutions *run*, not that they *work*.

```bash
llama-server -m <your-model.gguf> --port 8080   # your local teacher
python3 distill_pairs.py --count 500            # generates data/distilled_pairs.jsonl
python3 train.py --corpus code --arch attn --distilled data/distilled_pairs.jsonl ...
```

## Salt and food: feedback for the mold

Three pieces, all unit-tested and model-agnostic:

- **Error-signal fields** (`nca_lm/signal_field.py`): when an attempt fails,
  the traceback names a line; that line maps to a contiguous run of cells in
  the field, flagged with a learned disturbance vector that the dynamics
  carry across the medium — "flag the section the stack trace mentioned".
- **Correctness battery** (`nca_lm/battery.py`): a solution only counts if
  it *behaves* correctly. Generated functions are probed in an isolated
  subprocess with real inputs and expected outputs. Probing is
  signature-based (positional, by arity), so exotic signatures score as
  incorrect — never falsely correct.
- **RLVR** (`nca_lm/reinforce.py`): reinforcement from verifiable rewards.
  Correct behavior is **food** (+1.0), code that merely runs is **bland**
  (-0.1), errors are **salt** (-0.5). Advantages are reward minus a running
  EMA baseline; per-group normalization gives zero gradient in the all-salt
  cold start this model begins in.

## Settling depth: a resonance valley, then a plateau

`tsweep.py` rebuilds a checkpoint at every settling depth T with identical
weights and measures held-out perplexity. Every single-band model has the
same shape — a valley whose floor is exactly its trained depth:

| model | T=8 | T=14 | **T=16** | T=18 | T=22 | T=30 |
|---|---|---|---|---|---|---|
| 1D field, 2.2M | 3839 | 20.9 | **10.9** | 30.9 | 3.7e9 | NaN |
| 2D field, 2.2M | 3730 | 24.2 | **12.2** | 28.7 | 1.7e6 | NaN |
| 3D + attention hop, 8M | 1542 | 6.3 | **5.7** | 9.3 | 672 | NaN |

Below the trained depth the field is frozen mid-computation; above it,
states over-amplify until the logits overflow. Depth is not a dial that can
be turned after training.

**Multi-band anchoring** (`train.py --multi-depth 8,16,32`) trains one set
of weights against all three depths every batch — the early-exit /
depth-adaptive trick. Same data, seed, budget and 2.2M size as the 2D row
above:

| T | 6 | 8 | 16 | 32 | 64 | 72 | 80 | 88 | 96 |
|---|---|---|---|---|---|---|---|---|---|
| single band | 5894 | 3730 | 12.2 | NaN | NaN | — | — | — | — |
| multi-band | 28.3 | 16.2 | 15.8 | 15.8 | 16.4 | 17.4 | 22.2 | 84 | 4e9 |

- **Stability: yes.** A valley usable from about T=14 to T=18 becomes a
  plateau from T=8 to ~T=72. The cost is 1.30x perplexity at the native
  depth (15.8 vs 12.2).
- **Mechanism: the field finally settles.** A single-band rule amplifies
  cell-state norms ~1.47x per step, forever. The multi-band rule grows to
  the same operating norm (~150) by step 12 and stops — growth 1.000x per
  step thereafter. It is a *near*-fixed point: the norm still creeps 0.26%
  per step, which is the seed of the cliff at T≈90.
- **"More time, better answer": no.** Depth sharpens; it does not add. T=16
  and T=32 put 18% of tokens below 0.01 nats versus 12.8% for T=8, while
  their hard-token tail is slightly *worse*. An oracle picking the best band
  per token gains only 8.4%. On 2048-token windows the deep band does not
  beat the shallow one where the shallow one is context-starved, and the
  correctness battery is 0/5 at every band.
- **Length extrapolates anyway.** The 320-token-trained model scores 3.5%
  *better* on 2048-token windows of the same text.

Why there is no staircase: with rows of 64 tokens and 320-token windows,
even T=8 sees the whole training window. Depth had nothing extra to reach
for, so the cheapest way to survive T=32 was a fixed point. For depth to buy
something, the bands need different jobs — sequences longer than the
shallow band can span, for a start.

Reproduce with `python3 tsweep.py`, `python3 depth_analysis.py --battery`
and `python3 plot_tsweep.py`; results live in `data/tsweep-fine.json`,
`data/tsweep-multiband*.json` and `data/depth-analysis.json`.

## Data pipeline

`python3 -m nca_lm.data_pipeline` grows a **shard garden**: Project
Gutenberg prose (throttled, 1.2 s between requests, with backoff on
429/503), stdlib + site-packages code, and distilled pairs;
exact-line deduplication; one streaming tokenization pass into
memory-mappable int32 shards. Training (`train.py --shards-dir data/garden`)
never holds the garden in RAM. The current garden is ~805M tokens in 101
shards.

## Training as a service

`run_service.sh` is a self-healing supervisor: it launches the trainer with
`--resume`, watches the log, hard-kills a trainer that goes silent for 15
minutes (a hung GPU context), and relaunches from the last checkpoint.
`train.py` saves atomically (temp file + rename, PID-suffixed) every
`--save-every` steps with full state — model, optimizer, scheduler, epoch,
position-in-epoch, RNG — and the per-epoch shuffle is seeded, so a resume is
exact. One supervisor per `--arch` may share a data directory: each watches
only its own trainer and its own completion marker. Under a systemd user
service with `Restart=on-failure`, training survives crashes, GPU hangs and
reboots.

## Files

- `nca_lm/core*.py` — pure functional dynamics: field steps in 1D, 2D, 3D,
  4D, and the attention hop
- `nca_lm/model*.py` — the models (1D–4D fields, with and without the hop)
  + shared sampling logic
- `nca_lm/looped_model.py` — LoopedLM (attention arch, KV-cached exact generation)
- `nca_lm/data.py` — prose corpus download, BPE tokenizer, sliding windows
- `nca_lm/code_data.py` — stdlib code corpus + docstring→task pairs
- `nca_lm/data_pipeline.py` — shard gardens: throttled fetch, dedup, int32 shards
- `nca_lm/signal_field.py`, `nca_lm/battery.py`, `nca_lm/reinforce.py` —
  error-signal fields, correctness battery, salt-and-food RLVR
- `train.py` — training loop (`--corpus books|code`, `--arch`, `--shards-dir`,
  `--multi-depth`, `--resume`, `--bf16`, `--optim8bit`, `--grad-checkpoint`)
- `run_service.sh` — self-healing supervisor
- `generate.py` — sampling from a checkpoint (arch auto-detected from config)
- `agent.py` — agentic loop: generate → execute → retry with error feedback
- `distill_pairs.py` — teacher→JSONL task/solution pairs via llama-server
- `tsweep.py`, `depth_analysis.py`, `plot_tsweep.py` — settling-depth
  sweeps, band analysis and the figures
- `viz.py` — field-dynamics plot + generated sample
- `nca_lm/tests/` — 172 unit tests across all of the above

## Usage

```bash
python -m pytest nca_lm/tests/ -v   # verify dynamics
python train.py                     # train on Alice in Wonderland (Gutenberg)
python generate.py --prompt "Alice was" --tokens 120
python viz.py                       # field dynamics plot + sample
```

## Honest status

**Scale.** Perplexity keeps falling with size on a fixed held-out slice
(2.2M: 12.2 → 8M: 5.7), and the 50M `field3d-attn` reached val ppl 6.8 on
the larger garden; a 190M run is baking. But the correctness battery is
**0 at every scale so far**: the mold writes plausible Python and does not
yet bind a task. Fluent, not useful.

The first result, for the record: trained for 40 epochs on 10 public-domain
novels (1.53M BPE tokens, vocab 4096), **best val loss 4.763 (perplexity ≈
117)** vs a unigram-entropy floor of 6.158 (ppl 473) — a 4x perplexity
improvement, so the field demonstrably learns and uses context. Train loss
4.41; the gap is mild overfitting.

What it clearly learned: English syntax (subject-verb agreement, function-word
placement), dialogue formatting (curly quotes, paragraph breaks), and corpus
content (e.g. "Pequod" from Moby Dick). It also invents words ("lrombling",
"exhured"). It does not produce coherent long-range narrative — 1.35M params,
no attention, and a receptive field of radius x steps is not going to track a
plot across paragraphs.

A note on the physics: a single-band field does **not** settle to an
attractor. Its rule amplifies cell-state norms exponentially (measured
~1.47x per timestep) — the model uses the iteration as computational depth,
not relaxation. "Settling" is the wrong metaphor; "feedback cascade" is the
right one. Multi-band anchoring is the first thing that made a field stop
growing — at a 1.3x perplexity cost, and only for ~70 steps.

## Possible next steps

- **Salt and food at scale.** The RLVR trainer, the error-signal field and
  the correctness battery exist and are tested; none has been run above toy
  scale on a model that can already bind a task.
- **Give the depth bands different jobs.** Train multi-band on sequences
  longer than the shallow band can span, so that more steps can buy reach.
- **Distill at scale.** 300 Qwen pairs is a demonstration, not a corpus;
  50–100K diverse pairs is the real test of instruction following.
- **A stable plateau.** Remove the slow drift that ends the multi-band
  plateau at T≈90 (norm penalty or bounded delta) without paying the 1.3x.
- **1B+** needs more than 16 GB of VRAM or a more mature Blackwell driver.
- **Chemistry-kernel rules** (multiple species, transport, decay,
  refractory gates) — speculative, and the most alien thing on this list.