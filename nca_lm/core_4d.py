"""4D wrapped-hyperprism field: the code mold in four dimensions.

Token ``i`` lives at ``(x, y, z, l)`` in a grid of width ``W``, height
``H``, depth ``Z`` (flat index ``x + W*y + W*H*z + W*H*Z*l``). Raster-order
causality generalizes: the causal neighborhood is 40 cells —

    layer behind (l-1):  the full 27-cell slab at every (dx, dy, dz)  (27)
    same layer, depth behind (z-1): the full 3x3 plane at every (dx, dy) (9)
    same plane, row behind (y-1): any dx                                (3)
    same row: left (dx=-1)                                              (1)

Every valid neighbor is strictly behind ``i`` in reading order PROVIDED the
grid is not degenerately thin: ``W*H*(Z-1) >= W+1`` (asserted). Each new
axis adds another *scale* of direct, undiluted shortcuts: ~W, ~W*H, ~W*H*Z
tokens back — Rose's "avenues far across the medium".
"""

from typing import Sequence

import torch
import torch.nn.functional as F

from . import core


def causal_offsets_4d():
    """The 40 causal (dx, dy, dz, dl) offsets in fixed documented order."""
    offsets = []
    for dl in (-1, 0):
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (dx, dy, dz, dl) == (0, 0, 0, 0):
                        continue
                    # Same-layer same-depth same-row: only dx=-1 is causal;
                    # deeper-back groups allow the +1 directions because the
                    # further-back axis dominates the raster delta.
                    if dl == 0 and dz == 0 and dy == 0 and dx == 1:
                        continue
                    if dl == 0 and dz == 0 and dy == 1:
                        continue  # dy=+1 same depth: forward
                    if dl == 0 and dz == 1:
                        continue  # dz=+1 same layer: forward
                    offsets.append((dx, dy, dz, dl))
    return offsets


OFFSETS_4D = causal_offsets_4d()


def build_causal_percept_4d(states: torch.Tensor, width: int, height: int,
                            depth: int) -> torch.Tensor:
    """4D causal perception. ``(B, L, D) -> (B, L, 41D)`` (self + 40)."""
    if width < 1 or height < 1 or depth < 1:
        raise ValueError(f"grid dims must be >= 1, got {width}/{height}/{depth}")
    if width * height * (depth - 1) < width + 1:
        raise ValueError(
            f"grid too thin for causal 4D: need W*H*(Z-1) >= W+1, got "
            f"{width}*{height}*({depth}-1) < {width}+1")
    states = states.to(core.gather_dtype(states))
    B, L, D = states.shape
    plane = width * height
    slab = plane * depth
    pad = slab + plane + width + 1  # covers the largest negative offset
    padded = F.pad(states, (0, 0, pad, 0))  # (B, L + pad, D)
    pos = torch.arange(L, device=states.device)
    x = pos % width
    y = (pos // width) % height
    z = (pos // plane) % depth
    l = pos // slab

    x_gt = (x > 0).to(states.dtype)
    x_lt = (x < width - 1).to(states.dtype)
    y_gt = (y > 0).to(states.dtype)
    y_lt = (y < height - 1).to(states.dtype)
    z_gt = (z > 0).to(states.dtype)
    z_lt = (z < depth - 1).to(states.dtype)
    l_gt = (l > 0).to(states.dtype)

    axes = {"x": (x_gt, x_lt), "y": (y_gt, y_lt),
            "z": (z_gt, z_lt), "l": (l_gt, None)}
    parts = [states]
    for dx, dy, dz, dl in OFFSETS_4D:
        valid = torch.ones_like(pos, dtype=states.dtype)
        for d, (gt, lt) in (("x", (x_gt, x_lt)), ("y", (y_gt, y_lt)),
                            ("z", (z_gt, z_lt)), ("l", (l_gt, None))):
            delta = {"x": dx, "y": dy, "z": dz, "l": dl}[d]
            if delta == -1:
                valid = valid * gt
            elif delta == 1 and lt is not None:
                valid = valid * lt
            elif delta == 1:
                pass  # layer axis: no upper bound to mask
        offset = dx + width * dy + plane * dz + slab * dl
        gathered = padded[:, pos + pad + offset, :]
        parts.append(gathered * valid.unsqueeze(-1))
    return torch.cat(parts, dim=-1)


def step_field_4d(states: torch.Tensor, width: int, height: int, depth: int,
                  params: Sequence[torch.Tensor],
                  dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """One synchronous 4D update: ``s += rule(percept_4d(s))``."""
    from .core import mlp
    percept = build_causal_percept_4d(states, width, height, depth)
    return states + mlp(percept, *params, dropout=dropout)


def settle_4d(states: torch.Tensor, width: int, height: int, depth: int,
              params: Sequence[torch.Tensor], steps: int,
              dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """Evolve the 4D field for ``steps`` timesteps."""
    for _ in range(steps):
        states = step_field_4d(states, width, height, depth, params,
                               dropout=dropout)
    return states