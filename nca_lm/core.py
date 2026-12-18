"""Pure functional core of the NCA-LM cell dynamics.

Every function here is stateless: tensors in, tensors out. The model module
composes these into a trainable ``nn.Module``; the tests exercise them
directly so the dynamics can be verified independently of training.

Field layout convention
-----------------------
A cell at position ``i`` perceives ``[self, 1-left, 2-left, ..., R-left]``
concatenated along the feature axis. Positions left of the sequence start are
zero-padded. The field is strictly causal: cell ``i`` never observes cells
``j > i``, which is what makes next-token prediction well-defined and allows
incremental generation.
"""

import math
from typing import Sequence

import torch
import torch.nn.functional as F

# Rule parameters, in application order: (w1, b1, w2, b2)
RuleParams = Sequence[torch.Tensor]


def causal_mha(x: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor,
               wv: torch.Tensor, wo: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Causal multi-head self-attention over a full sequence. ``(B, L, D)``."""
    B, L, D = x.shape
    dh = D // n_heads
    q = F.linear(x, wq).view(B, L, n_heads, dh).transpose(1, 2)
    k = F.linear(x, wk).view(B, L, n_heads, dh).transpose(1, 2)
    v = F.linear(x, wv).view(B, L, n_heads, dh).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(dh)
    causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
    scores = scores.masked_fill(causal, float("-inf"))
    out = (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, L, D)
    return F.linear(out, wo)


def causal_mha_cached(q_new: torch.Tensor, k_cache: torch.Tensor,
                      v_cache: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    """Attend one query against a cached key/value history.

    ``q_new``: ``(B, H, 1, dh)``; caches: ``(B, H, L, dh)`` including the
    token's own k/v (caller appends before calling). Returns ``(B, 1, D)``.
    """
    H, dh = q_new.shape[1], q_new.shape[3]
    scores = q_new @ k_cache.transpose(-2, -1) / math.sqrt(dh)  # (B, H, 1, L)
    out = (scores.softmax(-1) @ v_cache)  # (B, H, 1, dh)
    B = out.shape[0]
    return F.linear(out.transpose(1, 2).reshape(B, 1, H * dh), wo)


def build_causal_percept(states: torch.Tensor, radius: int) -> torch.Tensor:
    """Assemble each cell's perception vector from a causal left window.

    Args:
        states: ``(B, L, D)`` cell states.
        radius: number of left neighbours each cell perceives.

    Returns:
        ``(B, L, (radius + 1) * D)`` perception vectors.
    """
    B, L, D = states.shape
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    # Pad `radius` zero rows at the start of the sequence axis, so that
    # neighbour lookups before position 0 fall onto zeros.
    padded = F.pad(states, (0, 0, radius, 0))  # (B, L + radius, D)
    parts = []
    for k in range(radius + 1):  # k=0 self, k=1..radius left neighbours
        start = radius - k
        parts.append(padded[:, start : start + L, :])
    return torch.cat(parts, dim=-1)


def mlp(percept: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor,
        w2: torch.Tensor, b2: torch.Tensor,
        dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """Two-layer GELU MLP applied to perception vectors.

    Optional dropout between the layers (NCA-style stochastic masking) —
    only active in training mode.
    """
    hidden = F.gelu(F.linear(percept, w1, b1))
    if dropout is not None:
        hidden = dropout(hidden)
    return F.linear(hidden, w2, b2)


def step_field(states: torch.Tensor, radius: int, params: RuleParams,
               dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """One synchronous update of the whole field (residual form).

    ``s_i <- s_i + rule(percept_i)``
    """
    percept = build_causal_percept(states, radius)
    delta = mlp(percept, *params, dropout=dropout)
    return states + delta


def settle(states: torch.Tensor, radius: int, params: RuleParams,
           steps: int, dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """Evolve the field for `steps` timesteps."""
    for _ in range(steps):
        states = step_field(states, radius, params, dropout=dropout)
    return states


def gather_dtype(states: torch.Tensor) -> torch.dtype:
    """Precision to gather a neighbourhood in.

    Under autocast the rule's first matmul reads the perception in low
    precision anyway; gathering in it halves the transient memory of a
    wide neighbourhood. (42 slots at D=2048 are about 2.5 GB in fp32,
    which is what kept a billion-tier 4D+hop off a 16 GB card.)
    """
    if torch.is_autocast_enabled(states.device.type):
        return torch.get_autocast_dtype(states.device.type)
    return states.dtype


def zero_init_rule(model) -> None:
    """Start the rule as the identity map: its last layer is zeroed.

    A cell's state then does not move until the rule has learnt to move it.
    An untrained field grows ~1.47x per step; over a 128-step band that is
    10^21, the backward pass overflows the gradient norm, and the weights
    are NaN before the first epoch ends. Starting at the fixed point makes
    every depth safe to anchor from step 0.
    """
    w1, b1, w2, b2 = model.rule_params()
    with torch.no_grad():
        w2.zero_()
        b2.zero_()


def _indexed_steps(step, states: torch.Tensor, n: int, start: int,
                   dropout) -> torch.Tensor:
    for t in range(start, start + n):
        states = step(states, dropout, t)
    return states


def settle_indexed(step, states: torch.Tensor, steps: int, dropout,
                   segment: int) -> torch.Tensor:
    """``settle_checkpointed`` for a step that also takes its index, as
    ``step(states, dropout, t)``.

    The index is an argument, never a counter the step keeps for itself: a
    segment recomputed in backward has to see the same numbers it saw in
    forward.
    """
    if segment <= 0:
        return _indexed_steps(step, states, steps, 0, dropout)
    done = 0
    while done < steps:
        n = min(segment, steps - done)
        states = torch.utils.checkpoint.checkpoint(
            _indexed_steps, step, states, n, done, dropout, use_reentrant=False)
        done += n
    return states


def settle_checkpointed(step, states: torch.Tensor, steps: int, dropout,
                        segment: int) -> torch.Tensor:
    """Evolve ``step(states)`` for ``steps`` timesteps under backprop.

    ``segment`` 0 runs plain: backpropagation keeps every step's activations.
    ``segment`` k >= 1 recomputes them instead. Autograd then keeps one state
    per segment (the field entering it) and, during backward, one segment's
    activations. k=1 is a checkpoint per step; for a deep band the kept
    states then grow with the depth (T x B x L x D floats). k=4 keeps a
    quarter of them for the same recomputation. The maths is unchanged.
    """
    return settle_indexed(lambda s, d, _t: step(s, d), states, steps, dropout,
                          segment)


def readout(states: torch.Tensor, w_out: torch.Tensor,
            b_out: torch.Tensor) -> torch.Tensor:
    """Map settled cell states to next-token logits. ``(B, L, D) -> (B, L, V)``"""
    return F.linear(states, w_out, b_out)


def apply_repetition_penalty(logits: torch.Tensor, ids: torch.Tensor,
                             penalty: float) -> torch.Tensor:
    """Discourage tokens already present in ``ids`` (batch-aware).

    Positive logits are divided by ``penalty`` and negative logits multiplied,
    matching the standard (CTRL/HF) convention: both operations push the seen
    token's probability down.
    ``ids``: ``(B, L)`` history; ``logits``: ``(B, V)`` next-token logits.
    """
    if penalty == 1.0 or ids.numel() == 0:
        return logits
    B, V = logits.shape
    mask = torch.zeros(B, V, dtype=torch.bool, device=logits.device)
    mask.scatter_(1, ids, True)
    seen = logits[mask]
    logits[mask] = torch.where(seen > 0, seen / penalty, seen * penalty)
    return logits