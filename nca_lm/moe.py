"""Mixture-of-experts routing for the hop-field rule (pure functions).

The dense rule pushes every cell through one shared MLP. A routed rule keeps
K smaller copies of it plus a per-cell gate: from the cell's own percept the
router picks its top-k experts, and the cell's update is the gate-weighted
sum of their outputs. Every function here is stateless: tensors in, tensors
out — the model module composes these into a trainable ``nn.Module``, and the
tests exercise them directly (as in ``core.py``).
"""

import torch

from . import core


def route(router_logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k gate over the last axis. ``(..., E) -> (..., k), (..., k)``.

    Weights are the softmax probabilities of the chosen experts, renormalised
    to sum to 1 so the mixed update stays a convex combination (with ``k`` 1
    the single weight is exactly 1). Ties break toward the lower index —
    ``topk`` alone does not promise that, a stable sort does.
    """
    n_experts = router_logits.shape[-1]
    if not 1 <= k <= n_experts:
        raise ValueError(f"k must be in [1, {n_experts}], got {k}")
    probs = router_logits.softmax(dim=-1)
    weights, indices = torch.sort(probs, dim=-1, descending=True, stable=True)
    weights = weights[..., :k]
    return indices[..., :k], weights / weights.sum(dim=-1, keepdim=True)


def apply_experts(percept: torch.Tensor, w1_stack: torch.Tensor,
                  b1_stack: torch.Tensor, w2_stack: torch.Tensor,
                  b2_stack: torch.Tensor, indices: torch.Tensor,
                  weights: torch.Tensor,
                  dropout: "torch.nn.Dropout | None" = None) -> torch.Tensor:
    """Mixed expert update. ``(B, L, D_in) + (E, ...) + (B, L, k) -> (B, L, D)``.

    Each cell's update is the gate-weighted sum of its chosen experts'
    outputs, and each expert is computed by ``core.mlp`` on just its own
    cells — the arithmetic stays proportional to the routed cells, not to
    ``E x cells``. The per-expert gather/scatter loop is the readable
    reference a fused grouped kernel would replace.
    """
    B, L = indices.shape[:2]
    out = torch.zeros(B, L, w2_stack.shape[1], dtype=percept.dtype,
                      device=percept.device)
    for slot in range(indices.shape[-1]):
        routed = torch.zeros_like(out)
        for e in range(w1_stack.shape[0]):
            mask = indices[..., slot] == e
            if bool(mask.any()):
                routed[mask] = core.mlp(percept[mask], w1_stack[e],
                                        b1_stack[e], w2_stack[e],
                                        b2_stack[e], dropout=dropout)
        out = out + weights[..., slot:slot + 1] * routed
    return out


def load_balance_loss(router_logits: torch.Tensor, k: int) -> torch.Tensor:
    """Switch-transformer auxiliary loss: ``E * sum_e f_e * p_e``.

    ``f_e`` is the fraction of routed (cell, slot) assignments that land on
    expert ``e``, ``p_e`` the mean router probability it is given. Balanced
    routing (f = p = 1/E) costs 1; a collapsed router (everything on one
    expert) costs E. The gradient flows through ``p`` only — the assignment
    counts are discrete, which is exactly why the loss exists: it pushes the
    probabilities back toward uniform wherever the argmax has collapsed.
    """
    n_experts = router_logits.shape[-1]
    probs = router_logits.softmax(dim=-1)
    indices, _ = route(router_logits, k)
    counts = torch.bincount(indices.reshape(-1), minlength=n_experts)
    f = counts / counts.sum()
    p = probs.reshape(-1, n_experts).mean(dim=0)
    return n_experts * (f * p).sum()
