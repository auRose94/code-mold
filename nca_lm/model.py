"""Trainable module wrapping the pure-functional NCA-LM core."""

from typing import NamedTuple, Sequence

import torch
import torch.nn as nn

from . import core


class GenerationInfo(NamedTuple):
    """What one generate() call did, beyond the returned ids.

    ``stop_reason`` is "stop" when a sampled token hit ``stop_ids`` — the
    stop token stays in the output, so the result can be short — or
    "length" when the budget ran out first. ``generated_tokens`` counts
    the tokens appended after the prompt, stop token included.
    """
    generated_tokens: int
    stop_reason: str


def _sample_from(logits: torch.Tensor, idx: torch.Tensor, temperature: float,
                 top_k: int | None, repetition_penalty: float) -> torch.Tensor:
    """Shared next-token sampling for all architectures. ``(idx: (B, L) history)``"""
    # Runaway settling can push states/logits to inf/NaN — sanitize BEFORE
    # softmax/multinomial, or the device-side assert takes down the queue.
    logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0)
    if repetition_penalty != 1.0:
        logits = core.apply_repetition_penalty(logits, idx, repetition_penalty)
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = (logits / max(temperature, 1e-6)).clamp(-30.0, 30.0)
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        v, _ = torch.topk(logits, k, dim=-1)
        # Per-row threshold; finite mask so softmax never NaNs.
        logits = torch.where(logits < v[:, -1:],
                             torch.full_like(logits, -1e4), logits)
    probs = torch.softmax(logits, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    return torch.multinomial(probs, num_samples=1)


class NCA_LM(nn.Module):
    """Neural Cellular Automaton language model.

    Parameters:
        vocab_size: size of the token vocabulary.
        d_model: state dimension of each cell.
        hidden: width of the hidden layer in the shared rule MLP.
        radius: causal left-neighborhood radius.
        n_steps: number of field-evolution timesteps (BPTT depth).
    """

    def __init__(self, vocab_size: int, d_model: int = 64, hidden: int = 64,
                 radius: int = 4, n_steps: int = 8, dropout: float = 0.0,
                 seed: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.radius = radius
        self.n_steps = n_steps

        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02, generator=g)

        # Shared rule: two-layer MLP with a small output scale so the field
        # starts near its initial condition and "settles" gently.
        # Weights follow F.linear convention: (out_features, in_features).
        self.w1 = nn.Parameter(torch.empty(hidden, d_model * (radius + 1)))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.empty(d_model, hidden))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.w1, std=0.02, generator=g)
        nn.init.normal_(self.w2, std=0.02, generator=g)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Readout to next-token logits.
        self.w_out = nn.Parameter(torch.empty(vocab_size, d_model))
        self.b_out = nn.Parameter(torch.zeros(vocab_size))
        nn.init.normal_(self.w_out, std=0.02, generator=g)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def rule_params(self):
        """Explicit tuple of rule tensors for the pure core functions."""
        return (self.w1, self.b1, self.w2, self.b2)

    def encode(self, idx: torch.Tensor) -> torch.Tensor:
        """Token indices ``(B, L)`` -> initial cell states ``(B, L, D)``."""
        return self.emb(idx)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Teacher-forced next-token logits.

        ``idx``: ``(B, L)`` token ids. Returns ``(B, L, V)`` logits where
        position ``t`` predicts the token at ``t + 1`` (shifted by the caller's
        loss, matching the standard LM convention).
        """
        states = self.encode(idx)
        states = core.settle(states, self.radius, self.rule_params(),
                             self.n_steps, dropout=self.dropout)
        return core.readout(states, self.w_out, self.b_out)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int | None = None,
                 repetition_penalty: float = 1.0,
                 seed: int | None = None, steps: int | None = None,
                 stop_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Autoregressive generation with exact incremental field evolution.

        Cells only perceive leftward, so appending a token never changes the
        per-timestep trajectory of existing cells. We cache every snapshot of
        the field and evolve each new cell against exactly the neighbor states
        it would see in a full batch recomputation — equivalent to re-running
        ``forward`` on the extended sequence (verified per-step in tests),
        at O(radius) rule applications per timestep.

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
        if idx.ndim != 2:
            raise ValueError(f"prompt must be (B, L) or (L,), got {prompt.shape}")
        depth = self.n_steps if steps is None else max(1, steps)
        stop_t = None
        if stop_ids is not None:
            stop_t = torch.as_tensor(list(stop_ids), dtype=torch.long,
                                     device=idx.device)
        stop_reason = "length"

        # Settle the prompt once, keeping every timestep's snapshot.
        traj = [self.encode(idx)]  # traj[k] = field state at step k
        for _ in range(depth):
            traj.append(core.step_field(traj[-1], self.radius,
                                        self.rule_params()))

        for _ in range(max_new_tokens):
            # Next-token logits from the settled last cell.
            logits = core.readout(traj[-1], self.w_out, self.b_out)[:, -1]
            nxt = _sample_from(logits, idx, temperature, top_k,
                               repetition_penalty)
            if stop_t is not None and stop_t.numel() and bool(
                    (nxt.unsqueeze(-1) == stop_t).any(-1).all()):
                idx = torch.cat([idx, nxt], dim=1)
                stop_reason = "stop"
                break

            # Evolve the new cell against the cached trajectory snapshots:
            # at its step k it must perceive neighbors' step-(k-1) states,
            # exactly as the batch path would compute them.
            new_traj = [self.encode(nxt)]  # (B, 1, D)
            for k in range(1, depth + 1):
                ctx = torch.cat([traj[k - 1], new_traj[k - 1]], dim=1)
                percept = core.build_causal_percept(ctx, self.radius)[:, -1:]
                new_traj.append(new_traj[-1] + core.mlp(
                    percept, *self.rule_params()))

            # Append. Existing cells' trajectories are unchanged (causality).
            traj = [torch.cat([t, nt], dim=1) for t, nt in zip(traj, new_traj)]
            idx = torch.cat([idx, nxt], dim=1)
        return idx, GenerationInfo(idx.size(1) - prompt.size(1), stop_reason)