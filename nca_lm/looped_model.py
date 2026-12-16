"""LoopedLM: a Universal-Transformer-style sibling of the NCA language model.

One shared block — pre-LN causal multi-head attention plus a pre-LN MLP — is
applied K times to the whole sequence. Where NCA_LM binds context through
local field diffusion, LoopedLM binds it through attention lookup, at the
cost of being slightly less alien. Same engineering discipline: the block is
shared across loops (tiny parameter count), and incremental generation is
exact via a per-loop KV cache, verified per-step against batch recomputation.
"""

import torch
import torch.nn as nn

from . import core
from .model import _sample_from


class LoopedLM(nn.Module):
    """K-loop shared-block causal transformer language model.

    Parameters:
        vocab_size: size of the token vocabulary.
        d_model: model width (must be divisible by n_heads).
        hidden: hidden width of the shared MLP.
        n_heads: attention heads in the shared block.
        n_loops: number of times the shared block is applied (depth budget).
    """

    def __init__(self, vocab_size: int, d_model: int = 128, hidden: int = 128,
                 n_heads: int = 4, n_loops: int = 12, dropout: float = 0.0,
                 seed: int = 0, radius: int = 0, n_steps: int = 0):
        # radius/n_steps accepted-and-ignored so both archs share one CLI.
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_loops = n_loops
        self.arch = "attn"

        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02, generator=g)

        # Shared block (applied n_loops times, weights reused).
        d = d_model
        self.ln1 = nn.LayerNorm(d)
        self.wq = nn.Parameter(torch.empty(d, d))
        self.wk = nn.Parameter(torch.empty(d, d))
        self.wv = nn.Parameter(torch.empty(d, d))
        self.wo = nn.Parameter(torch.empty(d, d))
        for w in (self.wq, self.wk, self.wv, self.wo):
            nn.init.normal_(w, std=0.02, generator=g)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)
        nn.init.normal_(self.fc1.weight, std=0.02, generator=g)
        nn.init.normal_(self.fc2.weight, std=0.02, generator=g)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.w_out = nn.Parameter(torch.empty(vocab_size, d))
        self.b_out = nn.Parameter(torch.zeros(vocab_size))
        nn.init.normal_(self.w_out, std=0.02, generator=g)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _attn_proj(self, h: torch.Tensor):
        """Project pre-LN states to q, k, v. ``h: (B, L, D)``"""
        B, L, _ = h.shape
        H, dh = self.n_heads, self.d_model // self.n_heads
        q = core.F.linear(h, self.wq).view(B, L, H, dh).transpose(1, 2)
        k = core.F.linear(h, self.wk).view(B, L, H, dh).transpose(1, 2)
        v = core.F.linear(h, self.wv).view(B, L, H, dh).transpose(1, 2)
        return q, k, v

    def _mlp(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(torch.nn.functional.gelu(self.fc1(h))))

    def forward_with_cache(self, idx: torch.Tensor):
        """Full-sequence forward; returns (logits, per-loop k/v caches).

        Caches are the per-loop keys/values of every position, layout
        ``(B, H, L, dh)`` — the exact tensors an incrementally-added token
        must attend to at each loop, by strict causality.
        """
        x = self.emb(idx)
        B, L, _ = x.shape
        H, dh = self.n_heads, self.d_model // self.n_heads
        ks, vs = [], []
        for _ in range(self.n_loops):
            h = self.ln1(x)
            q, k, v = self._attn_proj(h)
            ks.append(k)
            vs.append(v)
            attn = core.causal_mha(h, self.wq, self.wk, self.wv, self.wo,
                                   self.n_heads)
            x = x + attn
            x = x + self._mlp(self.ln2(x))
        return core.readout(x, self.w_out, self.b_out), (ks, vs)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Teacher-forced next-token logits ``(B, L) -> (B, L, V)``."""
        logits, _ = self.forward_with_cache(idx)
        return logits

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int | None = None,
                 repetition_penalty: float = 1.0,
                 seed: int | None = None) -> torch.Tensor:
        """Autoregressive generation with exact per-loop KV caching.

        Causality guarantees past tokens' per-loop keys/values never change
        when a token is appended, so each new token runs the shared block
        against the cached projections — bit-for-bit identical to re-running
        the batch forward (verified per-step in tests).
        """
        if seed is not None:
            torch.manual_seed(seed)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        idx = prompt.clone()
        H, dh = self.n_heads, self.d_model // self.n_heads

        logits, (ks, vs) = self.forward_with_cache(idx)

        for _ in range(max_new_tokens):
            nxt = _sample_from(logits[:, -1], idx, temperature, top_k,
                               repetition_penalty)
            # Evolve the new token through the shared block against caches.
            x = self.emb(nxt)  # (B, 1, D)
            new_ks, new_vs = [], []
            for l in range(self.n_loops):
                h = self.ln1(x)
                q, k, v = self._attn_proj(h)  # (B, H, 1, dh) each
                k_all = torch.cat([ks[l], k], dim=2)
                v_all = torch.cat([vs[l], v], dim=2)
                new_ks.append(k_all)
                new_vs.append(v_all)
                x = x + core.causal_mha_cached(q, k_all, v_all, self.wo)
                x = x + self._mlp(self.ln2(x))
            ks, vs = new_ks, new_vs
            logits = core.readout(x, self.w_out, self.b_out)
            idx = torch.cat([idx, nxt], dim=1)
        return idx