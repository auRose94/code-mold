"""NCA2DAttnMoE_LM: the attention-hop 2D field with a routed rule.

Identical to NCA2DAttn_LM except the one shared rule MLP is replaced by K
smaller experts behind a router: each cell's percept is scored against every
expert, the router keeps the top-k, and the cell's update is the gate-weighted
sum of the chosen outputs. Every FLOP of the dense rule passes through a
single MLP, so at the same memory K smaller experts either cut the arithmetic
per step or buy K times the rule parameters at the dense speed. Routing on
the cell's own state is also a cell differentiating by state — the
``load_balance_loss`` (``moe.py``) keeps that differentiation from collapsing
onto one expert early in training; during a training forward the per-step
sum is stored on ``self.last_aux_loss`` for the trainer to add to the token
loss (``None`` in eval or under ``no_grad``).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import core, core_2d, core_attn, moe
from .model import _sample_from


class NCA2DAttnMoE_LM(nn.Module):
    """2D wrapped-grid field + attention hop, routed to a rule mixture."""

    def __init__(self, vocab_size: int, d_model: int = 128, hidden: int = 128,
                 grid_width: int = 64, n_steps: int = 16, experts: int = 8,
                 top_k: int = 1, dropout: float = 0.0, seed: int = 0,
                 grad_checkpoint: bool = False, ckpt_segment: int = 1):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.grid_width = grid_width
        self.n_steps = n_steps
        self.experts = experts
        self.top_k = top_k
        self.grad_checkpoint = grad_checkpoint
        self.ckpt_segment = ckpt_segment
        self.arch = "field2d-attn-moe"
        self.last_aux_loss: torch.Tensor | None = None
        # Where forward accumulates the per-step balance losses; None means
        # do not collect (eval, no_grad, or outside a forward entirely).
        self._route_terms: list | None = None

        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02, generator=g)

        d_in = 6 * d_model  # 5 2D neighbors + 1 attention pool
        # Expert stacks, leading axis = expert: K experts of width ``hidden``
        # make the rule K times the dense rule's parameters at this width.
        self.w1 = nn.Parameter(torch.empty(experts, hidden, d_in))
        self.b1 = nn.Parameter(torch.zeros(experts, hidden))
        self.w2 = nn.Parameter(torch.empty(experts, d_model, hidden))
        self.b2 = nn.Parameter(torch.zeros(experts, d_model))
        # Xavier-normal init per expert, as in the dense hop fields.
        for e in range(experts):
            nn.init.xavier_normal_(self.w1[e], generator=g)
            nn.init.xavier_normal_(self.w2[e], generator=g)

        # Router over the percept. Near-zero weights start the logits close
        # together, so routing is roughly balanced before training.
        self.w_router = nn.Parameter(torch.empty(experts, d_in))
        self.b_router = nn.Parameter(torch.zeros(experts))
        nn.init.normal_(self.w_router, std=0.02, generator=g)

        # Tiny single-head attention hop (no output projection), as dense.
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
        """The expert stacks, in application order: (w1, b1, w2, b2)."""
        return (self.w1, self.b1, self.w2, self.b2)

    def attn_params(self):
        return (self.wq, self.wk, self.wv)

    def _delta(self, percept: torch.Tensor,
               dropout) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed rule applied to assembled percepts. ``(B, L, 6D)`` ->
        (``(B, L, D)`` update, balance loss of the routing behind it).

        The balance loss is computed unconditionally — a checkpoint segment
        must re-run exactly the ops its forward ran, or recompute saves a
        different set of tensors and torch refuses the backward.
        """
        router_logits = F.linear(percept, self.w_router, self.b_router)
        indices, weights = moe.route(router_logits, self.top_k)
        aux = moe.load_balance_loss(router_logits, self.top_k)
        if self._route_terms is not None:
            self._route_terms.append(aux)
        return moe.apply_experts(percept, *self.rule_params(), indices,
                                 weights, dropout=dropout), aux

    def _step(self, states: torch.Tensor, dropout) -> torch.Tensor:
        percept2d = core_2d.build_causal_percept_2d(states, self.grid_width)
        pooled = core_attn.causal_attention_pool(states, *self.attn_params())
        delta, _ = self._delta(torch.cat([percept2d, pooled], dim=-1), dropout)
        return states + delta

    def forward(self, idx: torch.Tensor,
                steps: int | None = None) -> torch.Tensor:
        """Teacher-forced next-token logits ``(B, L) -> (B, L, V)``.

        ``steps`` overrides the settling depth (multi-band training and
        inference-time compute); ``None`` means the trained depth.
        """
        loops = self.n_steps if steps is None else max(1, steps)
        self.last_aux_loss = None
        # Collect only a genuine training forward. The list is cleared before
        # any backward can re-run a checkpointed segment, so a recompute pass
        # appends nothing and pins no activations.
        self._route_terms = ([] if self.training and torch.is_grad_enabled()
                             else None)
        states = self.emb(idx)
        # Recompute activations in backward (training only): a deep band
        # then costs one segment's activations. One state is kept per segment.
        states = core.settle_checkpointed(
            self._step, states, loops, self.dropout,
            self.ckpt_segment if self.grad_checkpoint and self.training
            and torch.is_grad_enabled() else 0)
        if self._route_terms:
            self.last_aux_loss = torch.stack(self._route_terms).sum()
        self._route_terms = None
        return core.readout(states, self.w_out, self.b_out)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int | None = None,
                 repetition_penalty: float = 1.0,
                 seed: int | None = None) -> torch.Tensor:
        """Exact incremental generation via per-step trajectory caching."""
        if seed is not None:
            torch.manual_seed(seed)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        idx = prompt.clone()
        W = self.grid_width
        self._route_terms = None  # generation must never collect aux losses

        traj = [self.emb(idx)]
        for _ in range(self.n_steps):
            traj.append(self._step(traj[-1], dropout=None))

        for _ in range(max_new_tokens):
            logits = core.readout(traj[-1], self.w_out, self.b_out)[:, -1]
            nxt = _sample_from(logits, idx, temperature, top_k,
                               repetition_penalty)

            # Evolve the new cell; its step-0 state must join traj[0].
            new_traj = [self.emb(nxt)]  # (B, 1, D)
            for k in range(1, self.n_steps + 1):
                ctx = torch.cat([traj[k - 1], new_traj[k - 1]], dim=1)
                percept2d = core_2d.build_causal_percept_2d(ctx, W)[:, -1:]
                pooled = core_attn.causal_attention_pool(
                    ctx, *self.attn_params())[:, -1:]
                new_traj.append(new_traj[-1] + self._delta(
                    torch.cat([percept2d, pooled], dim=-1), dropout=None)[0])
            traj = [torch.cat([t, nt], dim=1) for t, nt in zip(traj, new_traj)]
            idx = torch.cat([idx, nxt], dim=1)
        return idx
