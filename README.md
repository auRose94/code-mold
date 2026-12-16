# NCA-LM — A Neural Cellular Automaton Language Model

An alien text generator built from unconventional means. No attention. No
recurrence. No backpropagation through layers in the usual sense.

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
- As of writing, no published work applies neural cellular automata to
  autoregressive language modeling. This is genuinely un-researched territory.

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

## Files

- `nca_lm/core.py` — pure functional dynamics: field steps + causal attention
- `nca_lm/model.py` — NCA_LM (field arch) + shared sampling logic
- `nca_lm/looped_model.py` — LoopedLM (attention arch, KV-cached exact generation)
- `nca_lm/data.py` — prose corpus download, BPE tokenizer, sliding windows
- `nca_lm/code_data.py` — stdlib code corpus + docstring→task pairs
- `train.py` — training loop (`--corpus books|code`, `--arch field|attn`)
- `generate.py` — sampling from a checkpoint (arch auto-detected from config)
- `agent.py` — agentic loop: generate → execute → retry with error feedback
- `distill_pairs.py` — teacher→JSONL task/solution pairs via llama-server
- `viz.py` — field-dynamics plot + generated sample
- `nca_lm/tests/` — 53 unit tests across all of the above

## Usage

```bash
python -m pytest nca_lm/tests/ -v   # verify dynamics
python train.py                     # train on Alice in Wonderland (Gutenberg)
python generate.py --prompt "Alice was" --tokens 120
python viz.py                       # field dynamics plot + sample
```

## Honest status

Trained for 40 epochs on 10 public-domain novels (1.53M BPE tokens, vocab
4096): **best val loss 4.763 (perplexity ≈ 117)**, vs a unigram-entropy floor
of 6.158 (ppl 473) — a 4x perplexity improvement, so the field demonstrably
learns and uses context. Train loss 4.41; the gap is mild overfitting.

What it clearly learned: English syntax (subject-verb agreement, function-word
placement), dialogue formatting (curly quotes, paragraph breaks), and corpus
content (e.g. "Pequod" from Moby Dick). It also invents words ("lrombling",
"exhured"). It does not produce coherent long-range narrative — 1.35M params,
no attention, and a receptive field of radius x steps is not going to track a
plot across paragraphs.

A note on the physics: the field does **not** settle to an attractor. Trained
rules amplify cell-state norms exponentially (~1.6x per timestep) — the model
uses the iteration as computational depth, not relaxation. "Settling" is the
wrong metaphor; "feedback cascade" is the right one.

## Possible next steps

- Constrain the field (norm penalty or bounded delta) to get true attractor
  dynamics, which may also stabilize long-sequence behavior.
- Scale radius/steps and depth (stack fields) to extend receptive field.
- Train on 10M+ tokens to see whether the architecture keeps improving or
  plateaus early — the key scaling question for this design.