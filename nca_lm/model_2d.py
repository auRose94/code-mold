"""NCA2D_LM: the 2D wrapped-grid field language model.

Same contract as NCA_LM — embed, settle, read out, exact incremental
generation — but the field is Rose's wrapping fixed-width grid: cell ``i``
perceives ``[self, left, up-left, up, up-right]``, so context diffuses one
*row* per timestep and the receptive field becomes ``steps * width`` tokens.
"""

import torch
import torch.nn as nn

from . import core, core_2d
from .model import _sample_from


class NCA2D_LM(nn.Module):
    """2D wrapped-grid NCA language model.

    Parameters:
        vocab_size: size of the token vocabulary.
        d_model: state dimension of each cell.
        hidden: width of the hidden layer in the shared rule MLP.
        grid_width: tokens per wrapped row (the fixed-width "medium").
        n_steps: field-evolution timesteps (BPTT depth).
    """

    def __init__(self, vocab_size: int, d_model: int = 128, hidden: int = 128,
                 grid_width: int = 64, n_steps: int = 16, dropout: float = 0.0,
                 seed: int = 0, radius: int = 0):
        # radius accepted-and-ignored so all archs share one CLI.
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.grid_width = grid_width
        self.n_steps = n_steps
        self.arch = "field2d"

        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02, generator=g)

        # Shared 2D rule: perception is 5 cells wide (self + 4 neighbors).
        d_in = 5 * d_model
        self.w1 = nn.Parameter(torch.empty(hidden, d_in))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.empty(d_model, hidden))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.w1, std=0.02, generator=g)
        nn.init.normal_(self.w2, std=0.02, generator=g)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.w_out = nn.Parameter(torch.empty(vocab_size, d_model))
        self.b_out = nn.Parameter(torch.zeros(vocab_size))
        nn.init.normal_(self.w_out, std=0.02, generator=g)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def rule_params(self):
        return (self.w1, self.b1, self.w2, self.b2)

    def forward(self, idx: torch.Tensor,
                signal: torch.Tensor | None = None,
                steps: int | None = None) -> torch.Tensor:
        """Teacher-forced next-token logits; ``steps`` overrides the
        settling depth (multi-band training / inference-time compute)."""
        loops = self.n_steps if steps is None else max(1, steps)
        states = self.emb(idx)
        states = core_2d.settle_2d(states, self.grid_width, self.rule_params(),
                                   loops, dropout=self.dropout)
        return core.readout(states, self.w_out, self.b_out)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int | None = None,
                 repetition_penalty: float = 1.0,
                 seed: int | None = None) -> torch.Tensor:
        """Autoregressive generation; exact via per-step trajectory cache.

        The 2D causal neighborhood of flat position ``i`` only involves
        positions ``<= i`` (raster order), so appending a cell never changes
        any existing cell's per-step state. Each new cell evolves against the
        cached snapshots — verified per-step equivalent to batch
        recomputation in tests.
        """
        if seed is not None:
            torch.manual_seed(seed)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        idx = prompt.clone()
        W = self.grid_width

        # Per-step snapshots: traj[k] = field state after step k.
        traj = [self.emb(idx)]
        for _ in range(self.n_steps):
            traj.append(core_2d.step_field_2d(traj[-1], W, self.rule_params()))

        for _ in range(max_new_tokens):
            logits = core.readout(traj[-1], self.w_out, self.b_out)[:, -1]
            nxt = _sample_from(logits, idx, temperature, top_k,
                               repetition_penalty)

            # Evolve the new cell; its step-0 (embedding) snapshot must join
            # traj[0] or the next token's perception would miss it.
            new_traj = [self.emb(nxt)]  # (B, 1, D)
            for k in range(1, self.n_steps + 1):
                # Perception of the NEW cell: it must be part of the field
                # when sliced, or [:, -1:] would read the previous cell.
                ctx = torch.cat([traj[k - 1], new_traj[k - 1]], dim=1)
                percept = core_2d.build_causal_percept_2d(ctx, W)[:, -1:]
                new_traj.append(new_traj[-1] + core.mlp(
                    percept, *self.rule_params()))
            traj = [torch.cat([t, nt], dim=1) for t, nt in zip(traj, new_traj)]
            idx = torch.cat([idx, nxt], dim=1)
        return idx