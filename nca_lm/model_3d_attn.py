"""NCA3DAttn_LM: 3D wrapped-grid field + attention hop.

The Phase-6 flagship: 13-neighbor 3D perception (plane-slab shortcuts)
plus a causal attention pool over the entire past (undiluted global
access) — both long-range mechanisms in one shared rule. Same contract
as every arch: embed, settle, read out, exact incremental generation.
"""

import torch
import torch.nn as nn

from . import core, core_3d, core_attn
from .model import _sample_from


class NCA3DAttn_LM(nn.Module):
    """3D wrapped-grid field + attention hop, as a language model."""

    def __init__(self, vocab_size: int, d_model: int = 128, hidden: int = 128,
                 grid_width: int = 32, grid_height: int = 8, n_steps: int = 8,
                 dropout: float = 0.0, seed: int = 0, radius: int = 0,
                 use_signal: bool = False, grad_checkpoint: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.n_steps = n_steps
        self.arch = "field3d-attn"
        self.use_signal = use_signal
        self.grad_checkpoint = grad_checkpoint

        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02, generator=g)

        # Learned disturbance vector, injected at error-flagged cells.
        # Zero signal => exactly the un-conditioned model (backward compat).
        self.err_vec = nn.Parameter(torch.zeros(d_model))
        if use_signal:
            nn.init.normal_(self.err_vec, std=0.02, generator=g)

        d_in = 15 * d_model  # self + 13 3D neighbors + 1 attention pool
        self.w1 = nn.Parameter(torch.empty(hidden, d_in))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.empty(d_model, hidden))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        # Xavier-normal init: a fixed std=0.02 ignores fan-in and explodes
        # at D=5120 (output std ~5.5/loop -> logits in the tens of thousands).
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
        percept3d = core_3d.build_causal_percept_3d(
            states, self.grid_width, self.grid_height)
        pooled = core_attn.causal_attention_pool(states, *self.attn_params())
        delta = core.mlp(torch.cat([percept3d, pooled], dim=-1),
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
                # Recompute activations in backward: ~4x activation savings
                # for +33% compute — what makes billion-tier fit in 16GB.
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

        ``signal``: (B, L_prompt, 1) flag over the prompt cells (e.g. the
        lines a traceback blamed). Newly generated cells are unflagged.
        """
        if seed is not None:
            torch.manual_seed(seed)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        idx = prompt.clone()
        W, H = self.grid_width, self.grid_height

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
                percept3d = core_3d.build_causal_percept_3d(ctx, W, H)[:, -1:]
                pooled = core_attn.causal_attention_pool(
                    ctx, *self.attn_params())[:, -1:]
                new_traj.append(new_traj[-1] + core.mlp(
                    torch.cat([percept3d, pooled], dim=-1),
                    *self.rule_params()))
            traj = [torch.cat([t, nt], dim=1) for t, nt in zip(traj, new_traj)]
            idx = torch.cat([idx, nxt], dim=1)
        return idx