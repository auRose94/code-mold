"""2D field dynamics: the NCA un-imprisoned.

Token ``i`` lives on a wrapped grid at ``(i // W, i % W)`` — a fixed-width
text file where the cursor wraps to the next line's start. In raster order,
each cell's causal 2D neighborhood is exactly:

    [self, left, up-left, up, up-right]

All five are strictly *behind* position ``i`` in reading order (the up-right
neighbor of column ``c`` is token ``i - W + 1``), so autoregressive
causality survives the promotion to 2D. Missing neighbors (left of column 0,
above row 0, right edge's up-right) are zero-masked.

Reach: information diffuses one *row* per step, so after ``T`` steps a cell
sees ``T * W`` tokens of context — versus ``R * T`` in the 1D field — at a
cheaper per-step cost (5 neighbors instead of ``R + 1``).
"""

from typing import Sequence

import torch
import torch.nn.functional as F

from . import core


def build_causal_percept_2d(states: torch.Tensor, width: int) -> torch.Tensor:
    """Wrapped-grid causal perception. ``states: (B, L, D) -> (B, L, 5D)``.

    Order: [self, left, up-left, up, up-right]; zeros where a neighbor does
    not exist (column 0 has no left/up-left, row 0 has no up*, column
    ``width - 1`` has no up-right).
    """
    if width <= 0:
        raise ValueError(f"width must be >= 1, got {width}")
    states = states.to(core.gather_dtype(states))
    B, L, D = states.shape
    P = width + 1  # zero pad so negative flat offsets always land somewhere
    padded = F.pad(states, (0, 0, P, 0))  # (B, L + P, D)
    pos = torch.arange(L, device=states.device)
    col = pos % width

    specs = (
        (-1, (col != 0)),                       # left
        (-(width + 1), (pos >= width) & (col != 0)),   # up-left
        (-width, (pos >= width)),               # up
        (-(width - 1), (pos >= width) & (col != width - 1)),  # up-right
    )
    parts = [states]  # self first
    for off, valid in specs:
        gathered = padded[:, pos + P + off, :]
        parts.append(gathered * valid.unsqueeze(-1).to(states.dtype))
    return torch.cat(parts, dim=-1)


def step_field_2d(states: torch.Tensor, width: int, params: Sequence[torch.Tensor],
                  dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """One synchronous wrapped-grid update: ``s += rule(percept_2d(s))``."""
    percept = build_causal_percept_2d(states, width)
    from .core import mlp
    delta = mlp(percept, *params, dropout=dropout)
    return states + delta


def settle_2d(states: torch.Tensor, width: int, params: Sequence[torch.Tensor],
              steps: int, dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """Evolve the 2D field for ``steps`` timesteps."""
    for _ in range(steps):
        states = step_field_2d(states, width, params, dropout=dropout)
    return states