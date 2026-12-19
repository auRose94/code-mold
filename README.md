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
- **Facts** (`nca_lm/truth.py`): the same three answers for statements. A
  `Fact` carries a true statement, the question it answers, and the
  paraphrases and negations that count for and against it
  (`nca_lm/facts/seed.jsonl` holds 23 to start). `verdict()` reads an
  answer against the facts relevant to its context, and `rlvr_step` mixes
  fact tasks with code tasks. The seed facts stand in for a set meant to be
  written with the teacher and approved by hand before a run leans on them;
  `python3 -m nca_lm.distill facts` is how the teacher proposes one, a
  domain at a time. Before a proposal is put to you an accepted form is
  dropped unless it is in its own statement (so "8 minutes" goes when the
  statement says "eight minutes") and does not merely repeat the question;
  a fact with no rejected form in its statement is kept, and one left with
  nothing accepted is refused. What was trimmed and what was refused are
  written beside the proposals.
- **Calibration as food** (`rlvr_step(calibration_weight=…)`, a model with
  decision heads): the verifier's verdict is also taught to the `right`
  head, as a Brier score on the confidence the field stated while answering
  — a confident wrong answer costs more than a diffident one. It is taught
  even for a group the policy gradient has nothing to say about (every
  reward already at the baseline).

## A routed rule

`--arch field2d-attn-moe` swaps the one shared MLP for a set of them. Every
cell routes its percept to the top `--top-k` of `--experts` experts at every
step (`nca_lm/moe.py`: routing, the gathered expert apply, and a
load-balancing term `E * sum(f_e * p_e`), joined to the loss at
`--aux-weight` so no expert is left unused). `nca_lm/shapes.py` matches the
rule-parameter budget against the dense field, so a dense and a routed rule
can be compared at equal size. Wired into `train.py`, `generate.py`,
`tsweep.py` and `bench_fit.py`; **not yet measured above toy scale** (the
matched A/B is queued).

## The dial: depth chooses how much to say

A settling depth is chosen when you generate, so let it mean something:
T=8 answers in one sentence, T=32 in four. The student never sees a tier
name; only its depth says how much to answer.

`nca_lm/tiers.py` builds a corpus to test the mechanism on its own: every
question ("name things that are salty") is answered at 1, 2 and 4 sentences,
the shorter answers being prefixes of the longer ones, and each tier becomes
its own garden. `train.py --band-garden 8=DIR` anchors a band on its own
garden. `nca_lm.tier_probe` asks held-out questions at every band, never
naming a tier, and counts the sentences:

```bash
python3 -m nca_lm.tiers --out-dir data/tiers --prompts 20000
python3 train.py --arch field2d-attn --band-garden 8=data/tiers/tier1 \
    --band-garden 16=data/tiers/tier2 --band-garden 32=data/tiers/tier4 \
    --multi-depth 8,16,32 --band-sampling uniform --band-readout ...
python3 -m nca_lm.tier_probe data/tiers/model.pt --garden data/tiers
```

At this size (D=96, H=256, 30 epochs, about seven minutes on an iGPU) the
field does not learn *which* things are salty, and that is not what is being
measured. The length is. 200 held-out prompts per arm; sentences said, and
how often exactly the taught count:

| arm | T=8 (taught 1) | T=16 (taught 2) | T=32 (taught 4) |
|---|---|---|---|
| plain | 1.00, 100% | 3.45, 13.5% | 3.60, 4.5% |
| `--clock 32` | 1.00, 100% | 1.74, 3.0% | 2.86, 20.5% |
| `--clock 32 --clock-read` | 1.00, 100% | 1.08, 5.0% | 1.41, 0% |
| `--band-readout` | 1.00, 100% | 2.73, 25.0% | 5.56, 0.5% |
| `--band-readout --band-sampling uniform` | 1.00, 100% | 2.69, 47.0% | 5.72, 9.0% |

What the arms say:

- **Depth alone is not a dial.** Without a clock the rule is the same at
  every step and depth can only mean "more settled". That buys one step —
  one sentence at T=8, 100% of the time — and then nothing: T=16 and T=32
  read alike to two decimals on every tier's holdout.
- **A clock read by the rule alone separates early from late, not 16 from
  32.** The learned vectors for steps 8 and 16 sit 0.40 apart; those for 16
  and 32 sit 0.17 apart and point the same way. Length moves monotonically
  with depth (1.00 → 1.74 → 2.86), and the bands blur.
- **Showing the clock to the readout does not help**, and it kept the deep
  band's rare runaways alive (uncapped validation perplexity 13–150 over the
  last ten epochs, where the other arms settle to 2.0). A constant per-depth
  bias cannot say "stop after the *k*-th sentence, where *k* is the band's".
- **A readout per band is the first thing that gives the bands different
  policies.** Each band then reads its own tier best on the cross perplexity
  matrix, which no shared readout did. The diagnosis behind it: states at two
  depths settle close to each other (the plateau below), so anything shared
  across bands becomes one blended policy — and under inverse-depth sampling
  the tier-1 behaviour dominates the blend.
- **Inverse-depth sampling starves the deep band** (one step in seven), which
  is the band with the most to learn. It was designed for "deeper is better
  at the same task"; a dial asks each band for a different behaviour. Sampled
  uniformly, with a readout per band, T=16 lands on exactly two sentences
  47% of the time (25%) and dial accuracy is 82.3% (73.0%), with every T=32
  answer reading as the long tier.

So at toy scale the dial is a direction, not a result. One sentence at T=8
is solid; the second step is now about half right; the fourth is not there —
T=32 ends on exactly four sentences 9% of the time and otherwise runs long.
Each arm is one run of a seven-minute recipe, so differences of a few points
between arms are not to be leaned on. With the decision heads on and the same
recipe, T=16 landed on exactly two sentences 26.5% of the time: the heads did
not help the dial in that run. On content: the corpus has 744 distinct
wordings and all of them appear in training (the holdout holds out
question-and-sampled-items pairs, not wordings), and the field still answers
"name things that are salty" with a sentence about something else.

## A teacher next door, and a way to talk to the mold

**The teacher** (`nca_lm/teacher.py`) is whatever OpenAI-compatible server is
on the machine — here Qwen4-35B-A3B through Lemonade Server, all of it in
unified memory. `chat()` carries the thinking switch and the effort dial;
`ask()` puts a journal in front of it, so a long distillation resumes after
a restart and never pays twice for the same exchange — and asks again when
the request behind a key has changed.

**Distilling tiers** (`nca_lm/distill.py`, three stages, each resumable):

```bash
python3 -m nca_lm.distill questions --out data/distill/questions.jsonl \
    --journal data/distill/questions.journal.jsonl
python3 -m nca_lm.distill answers --questions data/distill/questions.jsonl \
    --journal data/distill/answers.journal.jsonl --limit 400
python3 -m nca_lm.distill garden --questions data/distill/questions.jsonl \
    --journal data/distill/answers.journal.jsonl --vocab 32768 \
    --out-dir data/distill/garden
python3 train.py --tokenizer data/distill/garden/tokenizer.json --zero-init-rule \
    --band-readout --band-sampling uniform --multi-depth 8,16,32 --seq-len 1024 \
    --band-garden 8=data/distill/garden/tier8 --band-garden 16=data/distill/garden/tier16 \
    --band-garden 32=data/distill/garden/tier32 --shards-dir data/distill/garden/tier32 \
    --val-shards-dir data/distill/garden/tier32/holdout --out model.pt ...
python3 -m nca_lm.distill dial --model model.pt --garden data/distill/garden \
    --questions data/distill/questions.jsonl --journal data/distill/answers.journal.jsonl
python3 -m nca_lm.distill facts --out data/distill/facts.proposed.jsonl \
    --journal data/distill/facts.journal.jsonl
```

The teacher writes questions across 25 domains, answers each at five
lengths, and each tier becomes a garden for its band. The length
instruction reaches the teacher as a system message and is dropped from the
student's document, which is ChatML as the server renders it
(`nca_lm/chatml.py`; the server's own system line is left out because it
names the effort, which would name the tier). A tier's answer only serves
when it was asked for the tier as defined now, ended on its own, and passes
its grade; a question is kept when every tier passes and each says more
than the last.

The student then gets a vocabulary of its own (`--vocab`, 32K by default):
the garden stage trains a byte-level BPE on the documents it just built,
with the ChatML markers as single tokens, and saves it beside them. Not
the teacher's 248K: it reads prose at 4.47 bytes a token, but its embedding
and readout are 127M parameters at D=256, where 32K is 17M.

What the pilot on twelve questions taught, per tier:

| band | tier | ask | effort | words | tokens | finished |
|---|---|---|---|---|---|---|
| 8 | one sentence | at most 25 words | off | 15–33 | 21–41 | 13/13 |
| 16 | two or three sentences | at most 60 words | low | 37–62 | 61–157 | 14/14 |
| 32 | one paragraph | 80–150 words | high | 121–138 | 239–500 | 13/14 |
| 64 | thorough | 300–400 words | low | 370–421 | 636–1,083 | 12/12 |
| 128 | complete | 600–800 words | low | 693–826 | 1,555–3,182 | 12/12 |

"Finished" counts answers that ended on their own inside their budget. The
effort dial is not a length dial: at xhigh and max the teacher thought past
every budget that left room to answer (all 1,100 or 2,200 tokens spent
before the first word), and at high it finished 11 of 24 long answers. Low
was the more reliable setting *and* the cheaper one. About 3,500 completion
tokens and 45 seconds a question at 78 tokens/s.

**The dial on the teacher's tiers** is where the synthetic corpus meets
real text, and the first thing it met was the size of the garden. The
first ninety questions the teacher had answered (81 to learn from, 9 held
out) make gardens of 4.3K tokens at one sentence, 7.2K at two or three,
15K at a paragraph, 43K thorough and 94K complete; the synthetic corpus
the dial above was measured on holds 471K in its one-sentence tier alone.
At 1024-token windows (so that a whole answer fits, up to the thorough
tier) that is four training windows for the shortest band:

- **One band alone memorises in a hundred steps and generalises to
  nothing.** T=8 on the one-sentence garden fits it to a loss of 2.15 by
  step 98 while its holdout perplexity goes from 1,340 at step 71 to 1.5
  million at step 131 and off the cap by step 198: runaways on text it
  has not seen.
- **Three bands with the steps to spare fit the training set and hold out
  at the cap.** Train loss down to 1.49 by step 4,000; every band's holdout
  at 4.8×10^8, the display cap, from step 3,200 on.
- **Five octaves from scratch need the identity start.** Without
  `--zero-init-rule`, T=128 is NaN at init at this width, the score is
  NaN, and patience ran out at epoch 8 (it now waits for a finite score).
  With it every band is finite from step 0 and learns, and at batch 4 the
  two deepest bands still blow up and recover: epoch losses of 10^9–10^20
  at learning rates of 3e-4 and 1e-4, and NaNs with the gradient tail off.
- **The long tiers alone learn for six hundred steps and then run away for
  good.** Paragraph, thorough and complete from the identity start at
  batch 8: all three within 2,000–2,500 by step 480, T=128's first blow-up
  at step 660, and from about step 1,200 T=64 and T=128 sit at the cap
  while T=32 climbs from 20,000 to 150,000 by step 1,800.
- **Growing the bands in the measured order does not get past it here.**
  A rule trained at T=8 alone is not settled at 16 or 32 (on it T=16
  never reads below 3,000 and T=32 sits at the cap), and one trained at 8,
  16 and 32 is not settled at 64 or 128: read there, the three-band model
  runs away on every position at T=64 and is NaN at T=128. The fine-tune
  would meet the same wall from its first step.

`distill dial` is the probe: each held-out question at every depth,
greedily and until the block ends, an answer cut after twice its tier's
taught length and then counted as never having ended, and what it said
graded against every tier beside the teacher's own answers to the same
questions. On the three-band model at its best checkpoint (holdout
perplexity 1,800 at T=8) it says nothing at T=8 and strings of commas at
T=16 and T=32, which is what those numbers mean.

**Talking to it** (`chat.py`, `nca_lm/conversation.py`): a model-agnostic
driver over a rolling context window. Each turn renders the transcript,
keeps the system prefix and the newest whole turns under `--context`
tokens, and settles the field once for the whole turn (the generator caches
every cell's trajectory, so a token-by-token loop would only burn time).
`generate()` takes `steps=` (the depth dial) and `stop_ids=` on every arch,
with `generate_with_info()` reporting how many tokens were made and why it
stopped. Two renderings: plain role markers, or `--style chatml`.

```bash
python3 chat.py --model model.pt --style chatml --steps 32 --context 1024 \
    --message "why is the sky blue?" --message "and at sunset?"
```

## Cells that answer questions about themselves

Every cell already predicts its token. `--arch field2d-attn-jev` lets it
also answer typed questions about that prediction, read from the same
settled state by a small head per question (`nca_lm/jev.py`): every question
answered in parallel from one state, with a confidence attached
(`nca_lm/decisions.py`). The default heads are `right` ("will this cell's
next-token prediction be correct?") and `stop` ("does the turn end with the
next token?"). Each is trained with a proper scoring rule (Brier by default)
against a label the data already holds, so the confidence is something the
rest of the system can lean on. At zero a head is the uniform distribution —
confidence 0, an honest "I don't know yet" — and its loss gives the field no
gradient until the head has moved, so a fresh head cannot disturb the token
objective. `train.py` reports each head's accuracy, expected calibration
error and Brier score per band.

```bash
python3 train.py --arch field2d-attn-jev --heads right,stop --band-garden ...
python3 -m nca_lm.jev_probe data/tiers/model-jev.pt --garden data/tiers --dial
```

Measured on the tier corpus (the arms' recipe, heads on), held-out windows of
tier 2:

| | T=8 | T=32 |
|---|---|---|
| token accuracy | 0.81 | 0.81 |
| `right`: right about itself, expected calibration error | 0.92, 0.023 | 0.93, 0.006 |
| `stop`: accuracy, expected calibration error | 0.97, 0.026 | 0.98, 0.003 |

**The heads are calibrated, and the `right` head's confidence tracks its
correctness.** The shallow field is wrong 19% of the time overall; among the
positions where it says ≥ 0.99 it covers 52% of them and is wrong 0.44% of
the time, and at ≥ 0.95 it covers 67% and is wrong 2.1%. That is a usable
selective signal.

Two things it did not do here. Gating depth on that confidence did not pay:
T=32 alone reads 0.641 mean capped loss, the best gate 0.645, and a gate
that knows where the shallow field is right 0.620 — at this scale the
shallow field is wrong mostly where the deep one is unsure too. And ending
the turn where the `stop` head says so does not make the dial: exactly four
sentences at T=32 went 7.0% → 11.5% on one arm and 0% → 7.5% on another,
with T=16 never right. What it does do is end turns the end token never
would — on the per-band arm, T=32 turns that ended went from 1% to 98% — so
it is a stopping signal, not yet a count. (A turn that never ended before
the trace ran out counts as not exact; an earlier reading of this probe
counted cut-off answers and was withdrawn.)

A `tier` head ("which answer tier is this cell speaking in?") can be asked
for by name and is not a default: labelled with its band's own garden, the
label says which depth the cell runs at, and that is all it learns. It was
sure of T=8 and T=16 and called T=32 the same as T=16 at 0.96.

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

**Deeper anchors.** What does it take to push the plateau past T=90? All at
2.2M on 320-token windows. Perplexities below are the *capped* ones on the
standard validation slice — no position counts for more than 50 nats — with
the share of positions that run away. Each fine-tune is ten epochs at lr 1e-4
with one band per step sampled ∝ 1/depth:

| model | T=8 | T=32 | T=64 | T=96 | T=128 | T=192 | T=256 |
|---|---|---|---|---|---|---|---|
| single band, T=8 | 13.2 | | | | | | |
| 3-band baseline | 16.2 | 15.8 | 16.3 / 0.006% | 20.6 / 0.30% | 55.5 / 1.95% | | |
| → five octaves, clamped | 16.3 | 16.3 | 16.7 / 0.014% | 19.3 / 0.19% | 35.8 / 1.25% | 7057 / 11.5% | |
| → five octaves, clamped + tail | 15.3 | 15.3 | 15.5 / 0.011% | 16.7 / 0.11% | 18.8 / 0.27% | 52 / 2.1% | 3040 / 10% |
| five octaves from scratch, clamped | 16.3 | 16.3 | 16.2 / 0.000% | 16.3 / 0.000% | 16.3 / 0.000% | 16.6 / 0.001% | 17.9 / 0.067% |
| five octaves from scratch, clamped + tail | 16.0 | 16.0 | 16.1 / 0.005% | 16.2 / 0.010% | 16.4 / 0.033% | 16.7 / 0.033% | 17.1 / 0.033% |
| **T=8 alone → three bands → five octaves, tail** | **12.8** | **13.1** | **13.2 / 0.002%** | **13.6 / 0.004%** | **14.2 / 0.004%** | **16.2 / 0.007%** | **19.8 / 0.013%** |

- *Every octave from scratch, unguarded* (`--multi-depth 8,16,32,64,128
  --band-sampling inv`: one band per step with probability ∝ 1/depth, so
  five octaves cost 2.6x a single band instead of 31x): **diverges.** An
  untrained rule amplifies ~1.47x per step, so a 128-step band is 10^21
  and the backward pass overflows — mean train loss 2.9e28 in epoch 1,
  NaN in epoch 2. Starting from the identity map instead
  (`--zero-init-rule`, the rule's last layer at zero) does not save it:
  as soon as the rule learns to move states the compounding is back.
- *The cliff is a tail event, not a phase transition.* On the trainer's
  validation set the 3-band model's **median** loss is flat from T=8 to
  T=96 (3.08 → 3.09 nats) while the **mean** goes 3.7 → 114,709: 0.31% of
  positions run away, to losses of 1e10, and their number roughly doubles
  every 8 steps. Unclamped, those positions are the entire gradient of a
  deep band — and the mean is a poor thing to select a checkpoint on.
  Early stopping and checkpoint choice use the capped mean
  (`train.py.model_score`); on the raw mean a from-scratch run stopped at
  epoch 16 while every band was still improving, which is how it first
  came out reading 30.
- `--band-loss-clamp N` caps what one position may add to a band's loss,
  and a non-finite gradient now skips its optimizer step instead of being
  applied. With both, the from-scratch run survives. A clamped position
  gets no gradient, though, so nothing teaches the model to fix it:
  fine-tuning the settled 3-band model onto five octaves reads 22.7 at
  T=128 unclamped (it is stable too), 35.8 clamped. `--band-loss-tail F`
  lets a capped position keep a fraction F of its gradient; with clamp 20
  and tail 0.05 that fine-tune reads 18.8. From scratch the tail changes
  little: under the full schedule the clamp alone gives 16.3 flat from T=8
  to T=128, and clamp plus tail 16.0 rising to 16.4.
- **The recipe: one band, then bands, then octaves, each a fine-tune with
  the tail.** Bands from scratch cost 1.30x at the native depth, and so do
  octaves: a T=8 model reads 13.2, the same model band-aligned reads 13.5
  at T=8 and 14.2 at T=32, where three bands from scratch read 15.7 and
  15.8. Carried on to five octaves it is the best model at every band
  through T=192, reads *better* at T=8 than the one-band model it started
  from, and keeps runaways to 0.004% at T=128. From scratch the five
  octaves give the flattest fields of all — 16.0 to 17.1, or 16.3 to 17.9,
  across T=8 to T=256 — at a worse level than the staged route through
  T=192; only at T=256 do they hold better (17.1 against 19.8).
- Zero-initialising the rule is no help once the clamp is there: 41.3 at
  T=8 against 40.2 for standard init, three bands from scratch.

**A readout gate.** A runaway is late, and it is visible. The positions
that explode at T=128 are ordinary at T=32 — a median 2.95 nats, against
1.61 for all positions — and a cell gets there by growing: the settled
state's norm since a shallow band separates the two almost perfectly. So
read out from the shallow band wherever the deep state has grown past a
threshold. `depth_analysis.gate_stats` finds it on the sample and, when
the sample splits cleanly, sets it halfway to the smallest runaway. For
the clamped-plus-tail fine-tune of the 3-band model, read at T=128:

| read at T=128 | capped perplexity | runaways |
|---|---|---|
| the deep band alone | 18.8 | 0.27% |
| **gated on growth since T=8** | **16.7** | 0.01% |
| an oracle told where the runaways are | 16.6 | 0.00% |
| the shallow band alone, T=32 | 15.3 | 0.00% |

The gate misses 20 of 231 runaways and raises 9 false alarms in 84,000
positions; on the 3-band baseline reading at T=128 the same gate takes
55.5 to 23.2. Two limits. A runaway typically crosses the threshold only
around step 100 of 128, so this guards a readout rather than ending the
computation early. And it makes depth *safe*, not *useful*: even gated,
T=128 reads worse than T=32 on windows T=32 can already span. A model
taken through the whole recipe leaves the gate little to do — 0.004% of
positions at T=128.

## Data pipeline

`python3 -m nca_lm.data_pipeline` grows a **shard garden**: Project
Gutenberg prose (throttled, 1.2 s between requests, with backoff on
429/503), stdlib + site-packages code, and distilled pairs;
exact-line deduplication; one streaming tokenization pass into
memory-mappable int32 shards. Training (`train.py --shards-dir data/garden`)
never holds the garden in RAM. The current garden is ~805M tokens in 101
shards. Two defects in it, for the record: the books are written first
and the code last, so it is **97% prose**; and line-level deduplication
guts code — the server's copy has no blank lines and no repeated line,
in prose or code.

**A code garden** is built without either defect:

```bash
python3 -m nca_lm.pypi_harvest --top 4000 --cache-dir ~/nca-pypi-src
python3 -m nca_lm.code_garden --src ~/nca-pypi-src --out-dir data/garden-code --bpe-vocab 32768
python3 train.py --shards-dir data/garden-code --val-shards-dir data/garden-code/holdout \
    --tokenizer data/garden-code/tokenizer.json --vocab 32768
```

`pypi_harvest` downloads the most-downloaded packages, keeps those with a
permissive licence (expression or classifier, then the licence field, then
the LICENSE file; copyleft is vetoed at every stage) and writes their
`.py` sources. `code_garden` turns them into documents: every source file
and every docstring→task pair is its own document closed by `<|eos|>`, with
blank lines and repetition intact, and only exact duplicate documents are
dropped. The holdout is whole packages, drawn so that no package can
dominate it: a plain per-package hash put `transformers` (52M chars) into a
"2%" holdout that it then made up 72% of. Packages above 1.5 MB are
training-only and the rest are drawn weighted by size — 2% of characters
held over 400 draws, largest package 15% on average. A 32K tokenizer
trained on the harvest comes with the garden.

**A second garden, from documented functions.** The Stack v1's deduplicated
function set (`bigcode/stack-dedup-python-fns`, ungated) holds 5.36M
top-level Python functions; 98% of a 20,000 sample carry a docstring, so
nearly each is a docstring→task pair on its own. `stack_fns` streams it
into the same harvest format: `GROUP` consecutive functions make one
package — the holdout unit, since nothing in the set names a repository —
and the garden builder tokenizes it with the PyPI garden's tokenizer so one
model can read both.

```bash
python3 -m nca_lm.stack_fns --cache-dir ~/nca-stack-fns --out-dir ~/nca-stack-fns/harvest
python3 -m nca_lm.code_garden --src ~/nca-stack-fns/harvest \
    --out-dir data/garden-fns --tokenizer data/garden-code/tokenizer.json
```

The set carries no licence column, so a garden built from it cannot run
the harvest's per-file licence check; the dataset's terms leave that with
the user.

**A matched-parameter A/B.** `run_ab.sh` compares the three topologies
that have the attention hop on equal terms: same garden, seed, schedule
and band recipe, and the same *rule* parameter budget — which means a
different hidden width per topology, because more perception slots means a
narrower MLP (`nca_lm/shapes.py`). One pass over 56M tokens of the code
garden, 25M rule parameters each (42M with embeddings), three bands
sampled ∝ 1/depth; capped perplexity over the whole holdout at the end of
the pass:

| topology | hidden width | T=8 | T=16 | T=32 |
|---|---|---|---|---|
| **2D + hop** | 13,952 | **29.2** | **29.2** | **29.8** |
| 3D + hop | 6,080 | 37.2 | 37.2 | 41.2 |
| 4D + hop | 2,240 | 89.3 | 89.7 | 91.2 |

With the hop already giving every cell its whole past, a further
neighbourhood dimension buys no reach and pays for itself out of the MLP:
3D costs 27% and 4D costs 3x at T=8. It also costs robustness. Read at
T=64, twice past the deepest anchor, the 2D field has 0.28% runaways and
the growth gate above catches all 724 of them; the 3D field has 3.7%, and
even an oracle told where they are reads 44 against its own 36 at T=32.
`bash run_ab.sh <garden> <work-dir> --dry-run` prints the three commands.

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
- `nca_lm/pypi_harvest.py` — top-N PyPI harvest with a permissive-licence check
- `nca_lm/code_garden.py` — harvested sources → documents, task pairs,
  size-weighted package holdout, token shards
- `nca_lm/stack_fns.py` — The Stack v1 documented functions → harvest in
  the same format
- `nca_lm/mix_gardens.py` — several gardens' shards under one directory, as
  links, for a run that trains on all of them
- `nca_lm/shapes.py` — rule parameter budgets and matched hidden widths
- `nca_lm/signal_field.py`, `nca_lm/battery.py`, `nca_lm/reinforce.py` —
  error-signal fields, correctness battery, salt-and-food RLVR
- `nca_lm/decisions.py`, `nca_lm/truth.py`, `nca_lm/facts/seed.jsonl` —
  typed answers with a confidence; facts as food, bland or salt
- `nca_lm/moe.py`, `nca_lm/model_2d_attn_moe.py` — the routed rule
- `nca_lm/jev.py`, `nca_lm/model_2d_attn_jev.py`, `nca_lm/jev_probe.py` —
  a decision head on every cell, and the probe that reads them
- `nca_lm/tiers.py`, `nca_lm/tier_probe.py` — the synthetic tier corpus and
  the dial read back
- `nca_lm/teacher.py`, `nca_lm/distill.py`, `nca_lm/chatml.py` — a local
  teacher behind a journal; its questions, tiered answers, gardens with the
  student's own tokenizer, the dial read back and a proposed fact set; the
  block format they are written in
- `nca_lm/conversation.py`, `chat.py` — the rolling-window chat driver and
  its CLI
- `train.py` — training loop (`--corpus books|code`, `--arch`,
  `--shards-dir`, `--multi-depth`, `--band-sampling`, `--band-loss-clamp`,
  `--band-garden`, `--clock`, `--clock-read`, `--band-readout`,
  `--experts`, `--top-k`, `--aux-weight`, `--heads`, `--head-weight`,
  `--eval-every`, `--val-shards-dir`, `--tokenizer`, `--resume`, `--bf16`,
  `--optim8bit`, `--grad-checkpoint`, `--ckpt-segment`, `--ckpt-dir`,
  `--epoch-eval-windows`, `--device cuda`, `--zero-init-rule`)
- `run_service.sh` — self-healing supervisor
- `run_ab.sh` — the matched-parameter topology A/B
- `bench_fit.py` — does a shape fit this GPU? memory, tokens/s, per depth
- `generate.py` — sampling from a checkpoint (arch auto-detected from config)
- `agent.py` — agentic loop: generate → execute → retry with error feedback
- `distill_pairs.py` — teacher→JSONL task/solution pairs via llama-server
- `tsweep.py`, `depth_analysis.py`, `plot_tsweep.py` — settling-depth
  sweeps, band analysis and the figures
- `viz.py` — field-dynamics plot + generated sample
- `nca_lm/tests/` — 643 unit tests across all of the above, including an
  end-to-end run on CPU: toy harvest → tokenizer → garden → trainer →
  checkpoint

## Usage

```bash
python -m pytest nca_lm/tests/ -v   # verify dynamics
python train.py                     # train on Alice in Wonderland (Gutenberg)
python generate.py --prompt "Alice was" --tokens 120
python viz.py                       # field-dynamics plot + sample
python chat.py --model model.pt --steps 32 --message "hello"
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

**Length.** A field trained on windows of 1,024 tokens reads windows of
8,192 without falling off: the same 131,072 held-out tokens, chunked four
ways, read 26.27 / 25.10 / 25.32 / 26.69 (perplexity at T=8), with runaway
positions flat at 0.08–0.09%. Positions whose context is 2–8x longer than
anything seen in training read 24–31, the same range as the first thousand.
More context helps a little out to about 2K and stops helping after that.

**Conversation.** The mold can be talked to (`chat.py`), and a local teacher
can be distilled into length tiers. On the teacher's own tiers the dial has
not got past the size of the garden: the first ninety questions give the
one-sentence band four training windows, and a field that fits them holds
out at the cap. The dial is a direction rather than a result (see above),
and the field still does not bind a question to its answer. The
decision heads are the one piece that is measured and works: a cell knows
when it is likely to be wrong.

## Possible next steps

- **Salt and food at scale.** The RLVR trainer, the error-signal field and
  the correctness battery exist and are tested; none has been run above toy
  scale on a model that can already bind a task.
- **The dial on real answers.** A readout per band gives the bands different
  policies on the synthetic corpus, and on the teacher's tiers the first
  wall is data: the one-sentence tier needs to be about a hundred times
  larger than ninety questions make it (nine thousand questions would match
  the synthetic corpus's 471K tokens, and one-sentence answers are the
  cheapest tier to ask for). Past that the open parts are the same: a stop
  the deep band can hit after exactly its k-th sentence, and content.
- **Food for calibrated rightness, above toy scale.** `rlvr_step` can score
  the field's stated confidence against the verifier's verdict, and the
  `right` head is a measured, calibrated signal; the two have only met in a
  unit test.
- **Give the depth bands different jobs.** Train multi-band on sequences
  longer than the shallow band can span, so that more steps can buy reach.
- **Distill at scale.** 300 Qwen pairs is a demonstration, not a corpus;
  50–100K diverse pairs is the real test of instruction following.
- **A stable plateau.** Remove the slow drift that ends the multi-band
  plateau (see "Deeper anchors" above): a rule that cannot amplify.
- **Billion-tier.** Measured on a 16 GB RTX 5060 Ti: with the code
  garden's 32K vocabulary a 1.14B field leaves ~2 GB for everything beyond
  weights, gradients and optimizer state — batch 2 at T=8 with no margin,
  and no deeper band fits. The shape that fits and won the A/B is the 2D
  field with the hop at D=2048, H=38,912: 558M rule parameters, 705M with
  embeddings, 1,210 tokens/s at T=8 (622 at T=16, 310 at T=32) in 9.9 GB.
  A true 1B multi-band run wants a larger card.
- **Chemistry-kernel rules** (multiple species, transport, decay,
  refractory gates) — speculative, and the most alien thing on this list.