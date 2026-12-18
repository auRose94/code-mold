"""NCA2DAttn_LM: the 2D wrapped-grid field with an attention hop.

Identical to NCA2D_LM except the rule's perception is six cells wide:
[self, left, up-left, up, up-right] + an attention-pooled summary of the
entire causal past. Hypothesis under test: if task-binding failed because
task signal *dilutes* over diffusion hops (not because capacity is missing),
direct access to the past should crack it at matched scale.
"""

from typing import Sequence

import torch
import torch.nn as nn

from . import core, core_2d, core_attn
from .model import GenerationInfo, _sample_from


def bands_from_config(cfg: dict) -> tuple:
    """The bands a checkpoint's config names for a readout per band:
    none unless it was trained with ``--band-readout``."""
    if not cfg.get("band_readout"):
        return ()
    return tuple(int(d) for d in str(cfg.get("multi_depth", "")).split(",")
                 if d.strip())


class NCA2DAttn_LM(nn.Module):
    """2D wrapped-grid field + attention hop, as a language model."""

    def __init__(self, vocab_size: int, d_model: int = 128, hidden: int = 128,
                 grid_width: int = 64, n_steps: int = 16, dropout: float = 0.0,
                 seed: int = 0, radius: int = 0, grad_checkpoint: bool = False,
                 ckpt_segment: int = 1, clock: int = 0,
                 clock_read: bool = False, band_depths: Sequence[int] = ()):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.grid_width = grid_width
        self.n_steps = n_steps
        self.grad_checkpoint = grad_checkpoint
        self.ckpt_segment = ckpt_segment
        self.clock_len = clock
        self.arch = "field2d-attn"

        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02, generator=g)

        d_in = 6 * d_model  # 5 2D neighbors + 1 attention pool
        self.w1 = nn.Parameter(torch.empty(hidden, d_in))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.empty(d_model, hidden))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        # Xavier-normal init, as in the 3D/4D hop fields: a fixed std ignores
        # fan-in, and would give this topology a different starting scale in
        # a matched comparison.
        nn.init.xavier_normal_(self.w1, generator=g)
        nn.init.xavier_normal_(self.w2, generator=g)

        # Tiny single-head attention hop (no output projection).
        self.wq = nn.Parameter(torch.empty(d_model, d_model))
        self.wk = nn.Parameter(torch.empty(d_model, d_model))
        self.wv = nn.Parameter(torch.empty(d_model, d_model))
        for w in (self.wq, self.wk, self.wv):
            nn.init.xavier_normal_(w, generator=g)

        # A learned vector per step, added to what the rule reads; the state
        # itself is untouched. Zero at init, so the model starts out exactly
        # the clockless one. Without it the rule is the same at every step
        # and depth can only mean "more settled"; with it a step can know how
        # deep it is, which is what a depth that chooses *what* to say needs.
        # The last vector serves every step beyond ``clock``.
        # ``clock_read``: the readout reads the settled state through the
        # last step's clock vector too, so the depth that chose the answer
        # is legible where the answer is written. Without it the clock
        # reaches the readout only through what the rule made of it.
        self.clock_read = clock_read
        self.clock = (nn.Parameter(torch.zeros(clock, d_model))
                      if clock > 0 else None)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.w_out = nn.Parameter(torch.empty(vocab_size, d_model))
        self.b_out = nn.Parameter(torch.zeros(vocab_size))
        nn.init.xavier_normal_(self.w_out, generator=g)

        # A readout per band. The rule is one and the states at two depths
        # settle close to each other, so one shared readout blends the
        # bands into one policy: on the tier corpus, taught to stop after
        # one sentence at T=8 and after four at T=32, it mostly stopped
        # after one at every depth. A constant per-depth bias cannot say
        # "stop after the k-th sentence, where k is the band's"; a readout
        # of its own can, reading the count from the shared state. A depth
        # between two bands is read through the nearer band's readout.
        self.band_depths = tuple(sorted(int(d) for d in band_depths))
        if self.band_depths:
            if len(self.band_depths) < 2:
                raise ValueError("a readout per band needs at least two bands")
            self.w_band = nn.Parameter(torch.empty(len(self.band_depths), vocab_size,
                                                   d_model))
            for w in self.w_band:
                nn.init.xavier_normal_(w, generator=g)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def rule_params(self):
        return (self.w1, self.b1, self.w2, self.b2)

    def attn_params(self):
        return (self.wq, self.wk, self.wv)

    def _read(self, states: torch.Tensor, t: int) -> torch.Tensor:
        """The state as the rule sees it at step ``t``: itself, shifted by
        that step's clock vector when the model has a clock."""
        if self.clock is None:
            return states
        return states + self.clock[min(t, self.clock_len - 1)]

    def _step(self, states: torch.Tensor, dropout, t: int = 0) -> torch.Tensor:
        read = self._read(states, t)
        percept2d = core_2d.build_causal_percept_2d(read, self.grid_width)
        pooled = core_attn.causal_attention_pool(read, *self.attn_params())
        delta = core.mlp(torch.cat([percept2d, pooled], dim=-1),
                         *self.rule_params(), dropout=dropout)
        return states + delta

    def _out(self, states: torch.Tensor, t: int) -> torch.Tensor:
        """The settled states as the readout reads them after step ``t``."""
        return self._read(states, t) if self.clock_read else states

    def _readout(self, states: torch.Tensor, t: int) -> torch.Tensor:
        """``t + 1`` settling steps read out: through the nearer band's
        readout when the model has one per band, else the shared one."""
        states = self._out(states, t)
        if self.band_depths:
            band = min(range(len(self.band_depths)),
                       key=lambda k: abs(self.band_depths[k] - (t + 1)))
            return core.readout(states, self.w_band[band], self.b_out)
        return core.readout(states, self.w_out, self.b_out)

    def forward(self, idx: torch.Tensor,
                steps: int | None = None) -> torch.Tensor:
        """Teacher-forced next-token logits ``(B, L) -> (B, L, V)``.

        ``steps`` overrides the settling depth (multi-band training and
        inference-time compute); ``None`` means the trained depth.
        """
        loops = self.n_steps if steps is None else max(1, steps)
        states = self.emb(idx)
        # Recompute activations in backward (training only): a deep band
        # then costs one segment's activations. One state is kept per segment.
        states = core.settle_indexed(
            self._step, states, loops, self.dropout,
            self.ckpt_segment if self.grad_checkpoint and self.training
            and torch.is_grad_enabled() else 0)
        return self._readout(states, loops - 1)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int | None = None,
                 repetition_penalty: float = 1.0,
                 seed: int | None = None, steps: int | None = None,
                 stop_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Exact incremental generation via per-step trajectory caching.

        ``steps`` settles to that depth instead of the trained ``n_steps``
        (the depth dial); ``stop_ids`` ends generation as soon as a sampled
        token joins the set — the stop token is kept, so the result can be
        shorter than ``max_new_tokens`` new tokens.
        """
        out, _ = self.generate_with_info(prompt, max_new_tokens, temperature,
                                         top_k, repetition_penalty, seed,
                                         steps, stop_ids)
        return out

    @torch.no_grad()
    def generate_with_info(self, prompt: torch.Tensor,
                           max_new_tokens: int = 64,
                           temperature: float = 1.0, top_k: int | None = None,
                           repetition_penalty: float = 1.0,
                           seed: int | None = None, steps: int | None = None,
                           stop_ids: Sequence[int] | None = None,
                           ) -> tuple[torch.Tensor, GenerationInfo]:
        """``generate`` plus its outcome: ``(ids, GenerationInfo)``.

        With a batch, rows keep generating until every row has sampled a
        stop token; trim each row at its own first stop token afterwards.
        """
        if seed is not None:
            torch.manual_seed(seed)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        idx = prompt.clone()
        W = self.grid_width
        depth = self.n_steps if steps is None else max(1, steps)
        stop_t = None
        if stop_ids is not None:
            stop_t = torch.as_tensor(list(stop_ids), dtype=torch.long,
                                     device=idx.device)
        stop_reason = "length"

        traj = [self.emb(idx)]
        for k in range(depth):
            traj.append(self._step(traj[-1], None, k))

        for _ in range(max_new_tokens):
            logits = self._readout(traj[-1], depth - 1)[:, -1]
            nxt = _sample_from(logits, idx, temperature, top_k,
                               repetition_penalty)
            if stop_t is not None and stop_t.numel() and bool(
                    (nxt.unsqueeze(-1) == stop_t).any(-1).all()):
                idx = torch.cat([idx, nxt], dim=1)
                stop_reason = "stop"
                break

            # Evolve the new cell; its step-0 state must join traj[0].
            new_traj = [self.emb(nxt)]  # (B, 1, D)
            for k in range(1, depth + 1):
                ctx = self._read(torch.cat([traj[k - 1], new_traj[k - 1]], dim=1),
                                 k - 1)
                percept2d = core_2d.build_causal_percept_2d(ctx, W)[:, -1:]
                pooled = core_attn.causal_attention_last(ctx, *self.attn_params())
                new_traj.append(new_traj[-1] + core.mlp(
                    torch.cat([percept2d, pooled], dim=-1),
                    *self.rule_params()))
            traj = [torch.cat([t, nt], dim=1) for t, nt in zip(traj, new_traj)]
            idx = torch.cat([idx, nxt], dim=1)
        return idx, GenerationInfo(idx.size(1) - prompt.size(1), stop_reason)