"""NCA4D_LM: the code mold in four dimensions, as a language model.

40-neighbor causal 4D field. Same contract as every arch: embed, settle,
read out, exact incremental generation via per-step trajectory caching
(every 4D neighbor of cell i is strictly behind i in raster order, given
the thin-grid constraint asserted at construction).
"""

import torch
import torch.nn as nn

from . import core, core_4d
from .model import _sample_from


class NCA4D_LM(nn.Module):
    """4D wrapped-hyperprism field language model (40-neighbor causal rule)."""

    def __init__(self, vocab_size: int, d_model: int = 128, hidden: int = 128,
                 grid_width: int = 8, grid_height: int = 4, grid_depth: int = 4,
                 grid_layers: int = 4, n_steps: int = 16, dropout: float = 0.0,
                 seed: int = 0, radius: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.grid_depth = grid_depth
        self.grid_layers = grid_layers
        self.n_steps = n_steps
        self.arch = "field4d"

        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02, generator=g)

        d_in = 41 * d_model  # self + 40 neighbors
        self.w1 = nn.Parameter(torch.empty(hidden, d_in))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.empty(d_model, hidden))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        nn.init.xavier_normal_(self.w1, generator=g)
        nn.init.xavier_normal_(self.w2, generator=g)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.w_out = nn.Parameter(torch.empty(vocab_size, d_model))
        self.b_out = nn.Parameter(torch.zeros(vocab_size))
        nn.init.xavier_normal_(self.w_out, generator=g)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def rule_params(self):
        return (self.w1, self.b1, self.w2, self.b2)

    def forward(self, idx: torch.Tensor,
                steps: int | None = None) -> torch.Tensor:
        """Teacher-forced logits; ``steps`` overrides the settling depth."""
        loops = self.n_steps if steps is None else max(1, steps)
        states = self.emb(idx)
        states = core_4d.settle_4d(states, self.grid_width, self.grid_height,
                                   self.grid_depth, self.rule_params(),
                                   loops, dropout=self.dropout)
        return core.readout(states, self.w_out, self.b_out)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int | None = None,
                 repetition_penalty: float = 1.0,
                 seed: int | None = None) -> torch.Tensor:
        if seed is not None:
            torch.manual_seed(seed)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        idx = prompt.clone()
        W, H, Z = self.grid_width, self.grid_height, self.grid_depth

        traj = [self.emb(idx)]
        for _ in range(self.n_steps):
            traj.append(core_4d.step_field_4d(traj[-1], W, H, Z,
                                              self.rule_params()))

        for _ in range(max_new_tokens):
            logits = core.readout(traj[-1], self.w_out, self.b_out)[:, -1]
            nxt = _sample_from(logits, idx, temperature, top_k,
                               repetition_penalty)

            new_traj = [self.emb(nxt)]
            for k in range(1, self.n_steps + 1):
                ctx = torch.cat([traj[k - 1], new_traj[k - 1]], dim=1)
                percept = core_4d.build_causal_percept_4d(ctx, W, H, Z)[:, -1:]
                new_traj.append(new_traj[-1] + core.mlp(
                    percept, *self.rule_params()))
            traj = [torch.cat([t, nt], dim=1) for t, nt in zip(traj, new_traj)]
            idx = torch.cat([idx, nxt], dim=1)
        return idx