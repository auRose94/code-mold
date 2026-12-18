"""Attention-hop perception: a 6th neighbor that sees the whole causal past.

Field cells normally perceive a small local neighborhood. The attention hop
adds one pooled slot: a causal single-head attention over ALL cells behind
(including self), so every cell has direct, undiluted access to its entire
past at every step — the "large signal across the medium".
"""

import math

import torch
import torch.nn.functional as F


LONG = 2048  # cells; past this a full score matrix is worth avoiding


def causal_attention_pool(states: torch.Tensor, wq: torch.Tensor,
                          wk: torch.Tensor, wv: torch.Tensor) -> torch.Tensor:
    """Per-cell causal attention summary. ``(B, L, D) -> (B, L, D)``.

    Cell i attends over cells 0..i (inclusive) using learned projections of
    the step's states. Single head, no output projection: the pooled vector
    feeds the rule MLP directly.

    The score matrix is ``L x L``: at 32K cells that is 4 GB before the
    copies the mask and the softmax make. Outside a gradient, a long
    context is pooled a block of rows at a time instead (same rows, a
    fraction of the memory); training keeps the whole matrix, which is
    what backward needs.
    """
    if not torch.is_grad_enabled() and states.shape[1] > LONG:
        return causal_attention_pool_blocked(states, wq, wk, wv)
    B, L, D = states.shape
    q = F.linear(states, wq)
    k = F.linear(states, wk)
    v = F.linear(states, wv)
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (B, L, L)
    causal = torch.triu(torch.ones(L, L, dtype=torch.bool,
                                   device=states.device), 1)
    scores = scores.masked_fill(causal, float("-inf"))
    return scores.softmax(-1) @ v


@torch.no_grad()
def causal_attention_pool_blocked(states: torch.Tensor, wq: torch.Tensor,
                                  wk: torch.Tensor, wv: torch.Tensor,
                                  block: int = 1024) -> torch.Tensor:
    """``causal_attention_pool`` a block of queries at a time: a block
    needs ``block x L`` scores, not ``L x L``. Each row is the same softmax
    over the same cells. No gradient is kept."""
    B, L, D = states.shape
    k, v = F.linear(states, wk), F.linear(states, wv)
    out = torch.empty(B, L, D, device=states.device, dtype=states.dtype)
    cells = torch.arange(L, device=states.device)
    for start in range(0, L, block):
        stop = min(L, start + block)
        scores = F.linear(states[:, start:stop], wq) @ k.transpose(-2, -1) / math.sqrt(D)
        scores = scores.masked_fill(cells[None, None, :] > cells[None, start:stop, None],
                                    float("-inf"))
        out[:, start:stop] = scores.softmax(-1) @ v
    return out


@torch.no_grad()
def causal_attention_last(states: torch.Tensor, wq: torch.Tensor,
                          wk: torch.Tensor, wv: torch.Tensor) -> torch.Tensor:
    """The last cell's row of ``causal_attention_pool``, ``(B, 1, D)``, for
    ``L`` work instead of ``L x L``: what incremental generation needs, once
    per new cell per step. The last cell attends over every cell, so there
    is no mask to apply."""
    q, k, v = (F.linear(states[:, -1:], wq), F.linear(states, wk),
               F.linear(states, wv))
    return (q @ k.transpose(-2, -1) / math.sqrt(states.size(-1))).softmax(-1) @ v


# Incremental generation asks for the last cell's row alone
# (causal_attention_last): identical to the batch path's last row, because
# cell i only ever attends j <= i.