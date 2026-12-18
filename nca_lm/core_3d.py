"""3D wrapped-grid field: the code mold in a hyper-prism.

Token ``i`` lives at ``(x, y, z)`` in a grid of width ``W`` and height
``H`` (flat index ``x + W*y + W*H*z``). In raster order the causal
neighborhood is 13 cells:

    same plane (z):    left, up-left, up, up-right          (4)
    plane behind (z-1): the full 3x3 slab at every (dx, dy) (9)

All are strictly behind ``i`` in reading order — a z-neighbor is a direct,
undiluted link ~W*H tokens back. Reach = steps * W * H tokens.
"""

from typing import Sequence

import torch
import torch.nn.functional as F

from . import core

# Causal offsets (dx, dy, dz), fixed order: same-plane row, then plane slab.
OFFSETS_3D = (
    (-1, 0, 0), (-1, -1, 0), (0, -1, 0), (1, -1, 0),        # in-plane row
    (-1, -1, -1), (0, -1, -1), (1, -1, -1),                  # plane slab,
    (-1, 0, -1), (0, 0, -1), (1, 0, -1),                     # rows y-1, y, y+1
    (-1, 1, -1), (0, 1, -1), (1, 1, -1),
)


def build_causal_percept_3d(states: torch.Tensor, width: int,
                            height: int) -> torch.Tensor:
    """3D causal perception. ``(B, L, D) -> (B, L, 14D)`` (self + 13).

    Slot order: [self] + OFFSETS_3D order. Masked neighbors are zeros.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width/height must be >= 1, got {width}/{height}")
    states = states.to(core.gather_dtype(states))
    B, L, D = states.shape
    plane = width * height
    pad = plane + width + 1  # covers the largest negative offset
    padded = F.pad(states, (0, 0, pad, 0))  # (B, L + pad, D)
    pos = torch.arange(L, device=states.device)
    x = pos % width
    y = (pos // width) % height
    z = pos // plane

    x_gt = (x > 0).to(states.dtype)
    x_lt = (x < width - 1).to(states.dtype)
    y_gt = (y > 0).to(states.dtype)
    y_lt = (y < height - 1).to(states.dtype)
    z_gt = (z > 0).to(states.dtype)

    parts = [states]
    for dx, dy, dz in OFFSETS_3D:
        valid = torch.ones_like(pos, dtype=states.dtype)
        if dx == -1:
            valid = valid * x_gt
        elif dx == 1:
            valid = valid * x_lt
        if dy == -1:
            valid = valid * y_gt
        elif dy == 1:
            valid = valid * y_lt
        if dz == -1:
            valid = valid * z_gt
        gathered = padded[:, pos + pad + dx + width * dy + plane * dz, :]
        parts.append(gathered * valid.unsqueeze(-1))
    return torch.cat(parts, dim=-1)


def step_field_3d(states: torch.Tensor, width: int, height: int,
                  params: Sequence[torch.Tensor],
                  dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """One synchronous 3D update: ``s += rule(percept_3d(s))``."""
    from .core import mlp
    percept = build_causal_percept_3d(states, width, height)
    return states + mlp(percept, *params, dropout=dropout)


def settle_3d(states: torch.Tensor, width: int, height: int,
              params: Sequence[torch.Tensor], steps: int,
              dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """Evolve the 3D field for ``steps`` timesteps."""
    for _ in range(steps):
        states = step_field_3d(states, width, height, params, dropout=dropout)
    return states