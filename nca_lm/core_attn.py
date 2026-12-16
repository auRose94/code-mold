"""Attention-hop perception: a 6th neighbor that sees the whole causal past.

Field cells normally perceive a small local neighborhood. The attention hop
adds one pooled slot: a causal single-head attention over ALL cells behind
(including self), so every cell has direct, undiluted access to its entire
past at every step — the "large signal across the medium".
"""

import math

import torch
import torch.nn.functional as F


def causal_attention_pool(states: torch.Tensor, wq: torch.Tensor,
                          wk: torch.Tensor, wv: torch.Tensor) -> torch.Tensor:
    """Per-cell causal attention summary. ``(B, L, D) -> (B, L, D)``.

    Cell i attends over cells 0..i (inclusive) using learned projections of
    the step's states. Single head, no output projection: the pooled vector
    feeds the rule MLP directly.
    """
    B, L, D = states.shape
    q = F.linear(states, wq)
    k = F.linear(states, wk)
    v = F.linear(states, wv)
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (B, L, L)
    causal = torch.triu(torch.ones(L, L, dtype=torch.bool,
                                   device=states.device), 1)
    scores = scores.masked_fill(causal, float("-inf"))
    return scores.softmax(-1) @ v


# Incremental generation reuses causal_attention_pool directly: concatenate
# the cached field with the new cell's state, pool, and slice the last row —
# identical to the batch path because cell i only ever attends j <= i.