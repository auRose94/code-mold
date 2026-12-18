"""NCA4DAttn_LM: the 4D wrapped-hyperprism field + attention hop.

Both long-range mechanisms in one shared rule: the 40-neighbor 4D causal
neighborhood (a 27-cell slab from the layer behind, a 3x3 plane from the
depth behind, a row, and the left cell) plus a causal attention pool over
the entire past. Perception is 42 cells wide: self + 40 neighbors + pool.
Same contract as every arch: embed, settle, read out, exact incremental
generation via per-step trajectory caching.
"""

import torch
import torch.nn as nn

from . import core, core_4d, core_attn
from .model import _sample_from


class NCA4DAttn_LM(nn.Module):
    """4D wrapped-hyperprism field + attention hop, as a language model."""

    def __init__(self, vocab_size: int, d_model: int = 128, hidden: int = 128,
                 grid_width: int = 8, grid_height: int = 4, grid_depth: int = 4,
                 grid_layers: int = 2, n_steps: int = 16, dropout: float = 0.0,
                 seed: int = 0, radius: int = 0, use_signal: bool = False,
                 grad_checkpoint: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.grid_depth = grid_depth
        self.grid_layers = grid_layers
        self.n_steps = n_steps
        self.arch = "field4d-attn"
        self.use_signal = use_signal
        self.grad_checkpoint = grad_checkpoint

        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02, generator=g)

        # Learned disturbance vector, injected at error-flagged cells.
        self.err_vec = nn.Parameter(torch.zeros(d_model))
        if use_signal:
            nn.init.normal_(self.err_vec, std=0.02, generator=g)

        d_in = 42 * d_model  # self + 40 4D neighbors + 1 attention pool
        self.w1 = nn.Parameter(torch.empty(hidden, d_in))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.empty(d_model, hidden))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        # Xavier-normal: a fixed std ignores fan-in, and fan-in is 42*D here.
        nn.init.xavier_normal_(self.w1, generator=g)
        nn.init.xavier_normal_(self.w2, generator=g)

        self.wq = nn.Parameter(torch.empty(d_model, d_model))
        self.wk = nn.Parameter(torch.empty(d_model, d_model))
        self.wv = nn.Parameter(torch.empty(d_model, d_model))
        for w in (self.wq, self.wk, self.wv):
            nn.init.xavier_normal_(w, generator=g)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.w_out = nn.Parameter(torch.empty(vocab_size, d_model))
        self.b_out = nn.Parameter(torch.zeros(vocab_size))
        nn.init.xavier_normal_(self.w_out, generator=g)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def rule_params(self):
        return (self.w1, self.b1, self.w2, self.b2)

    def attn_params(self):
        return (self.wq, self.wk, self.wv)

    def _step(self, states: torch.Tensor, dropout) -> torch.Tensor:
        percept = core_4d.build_causal_percept_4d(
            states, self.grid_width, self.grid_height, self.grid_depth)
        pooled = core_attn.causal_attention_pool(states, *self.attn_params())
        delta = core.mlp(torch.cat([percept, pooled], dim=-1),
                         *self.rule_params(), dropout=dropout)
        return states + delta

    def forward(self, idx: torch.Tensor,
                signal: torch.Tensor | None = None,
                steps: int | None = None) -> torch.Tensor:
        """Teacher-forced logits; ``signal`` (B, L, 1) flags error cells.

        ``steps`` overrides the settling depth (multi-band training and
        inference-time compute); ``None`` means the trained depth.
        """
        loops = self.n_steps if steps is None else max(1, steps)
        states = self.emb(idx)
        if signal is not None:
            states = states + signal * self.err_vec
        for _ in range(loops):
            if self.grad_checkpoint and self.training \
                    and torch.is_grad_enabled():
                # Recompute activations in backward: what makes billion-tier
                # fit in 16GB.
                states = torch.utils.checkpoint.checkpoint(
                    self._step, states, self.dropout, use_reentrant=False)
            else:
                states = self._step(states, self.dropout)
        return core.readout(states, self.w_out, self.b_out)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int | None = None,
                 repetition_penalty: float = 1.0,
                 seed: int | None = None,
                 signal: torch.Tensor | None = None) -> torch.Tensor:
        """Exact incremental generation via per-step trajectory caching.

        Every 4D neighbor of cell ``i`` is strictly behind ``i`` in raster
        order (thin-grid constraint asserted by core_4d), and the attention
        pool is causal, so appending a cell never changes an existing cell's
        per-step state.
        """
        if seed is not None:
            torch.manual_seed(seed)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        idx = prompt.clone()
        W, H, Z = self.grid_width, self.grid_height, self.grid_depth

        traj = [self.emb(idx)]
        if signal is not None:
            traj[0] = traj[0] + signal * self.err_vec
        for _ in range(self.n_steps):
            traj.append(self._step(traj[-1], dropout=None))

        for _ in range(max_new_tokens):
            logits = core.readout(traj[-1], self.w_out, self.b_out)[:, -1]
            nxt = _sample_from(logits, idx, temperature, top_k,
                               repetition_penalty)

            new_traj = [self.emb(nxt)]
            for k in range(1, self.n_steps + 1):
                ctx = torch.cat([traj[k - 1], new_traj[k - 1]], dim=1)
                percept = core_4d.build_causal_percept_4d(ctx, W, H, Z)[:, -1:]
                pooled = core_attn.causal_attention_pool(
                    ctx, *self.attn_params())[:, -1:]
                new_traj.append(new_traj[-1] + core.mlp(
                    torch.cat([percept, pooled], dim=-1),
                    *self.rule_params()))
            traj = [torch.cat([t, nt], dim=1) for t, nt in zip(traj, new_traj)]
            idx = torch.cat([idx, nxt], dim=1)
        return idx
