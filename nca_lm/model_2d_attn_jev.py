"""NCA2DAttnJev_LM: the hop field whose cells also answer typed questions.

The field is ``NCA2DAttn_LM`` untouched. On top of it every cell carries a
small head per question (``nca_lm.jev``): a linear read of its state into a
distribution over the question's choices, read at the same depth as the
token. The heads start at zero, the uniform distribution, so at
initialisation every answer has confidence 0.
"""

import torch
import torch.nn as nn

from nca_lm import core
from nca_lm.model_2d_attn import NCA2DAttn_LM

# The questions a cell can be asked. ``tier`` is asked for by name only:
# labelled with its band's own garden, the label says which depth the cell
# runs at, and that is all the head learns (measured on the tier corpus:
# sure of T=8 and T=16, and calling T=32 the same as T=16 at 0.96).
HEADS = ("right", "stop", "tier")
DEFAULT_HEADS = ("right", "stop")


class NCA2DAttnJev_LM(NCA2DAttn_LM):
    """2D+hop field with a decision head per question on every cell.

    ``heads`` names the questions from ``HEADS`` (``DEFAULT_HEADS`` unless
    given); ``tiers`` is how many answer tiers the ``tier`` head chooses
    between; ``head_kind`` is the proper scoring rule the trainer asks for
    ("brier" or "log").
    """

    def __init__(self, vocab_size: int, d_model: int = 128, hidden: int = 128,
                 grid_width: int = 64, n_steps: int = 16, dropout: float = 0.0,
                 seed: int = 0, grad_checkpoint: bool = False,
                 ckpt_segment: int = 1, clock: int = 0, clock_read: bool = False,
                 heads=DEFAULT_HEADS, tiers: int = 2, head_kind: str = "brier",
                 band_depths=()):
        super().__init__(vocab_size=vocab_size, d_model=d_model, hidden=hidden,
                         grid_width=grid_width, n_steps=n_steps, dropout=dropout,
                         seed=seed, grad_checkpoint=grad_checkpoint,
                         ckpt_segment=ckpt_segment, clock=clock,
                         clock_read=clock_read, band_depths=band_depths)
        unknown = [name for name in heads if name not in HEADS]
        if unknown:
            raise ValueError(f"unknown heads {unknown}; choose from {HEADS}")
        if "tier" in heads and tiers < 2:
            raise ValueError("a tier head needs at least two tiers")
        self.arch = "field2d-attn-jev"
        self.head_names = tuple(heads)
        self.tiers = tiers
        self.head_kind = head_kind
        sizes = {name: tiers if name == "tier" else 2 for name in self.head_names}
        self.head_w = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(n, d_model)) for name, n in sizes.items()})
        self.head_b = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(n)) for name, n in sizes.items()})

    def decisions(self, states: torch.Tensor) -> dict:
        """Each head's logits ``(B, L, choices)`` from the cells' states."""
        return {name: nn.functional.linear(states, self.head_w[name], self.head_b[name])
                for name in self.head_names}

    def forward_states(self, idx: torch.Tensor, steps: int | None = None):
        """``forward``'s logits together with the settled states the heads
        read."""
        loops = self.n_steps if steps is None else max(1, steps)
        states = core.settle_indexed(
            self._step, self.emb(idx), loops, self.dropout,
            self.ckpt_segment if self.grad_checkpoint and self.training
            and torch.is_grad_enabled() else 0)
        return self._readout(states, loops - 1), states

    def forward(self, idx: torch.Tensor,
                steps: int | None = None) -> torch.Tensor:
        return self.forward_states(idx, steps)[0]
