"""Jev-style cells: each cell answers typed questions about itself.

Alongside the token a cell predicts, a small head per question reads the
cell's state and returns a distribution over the question's choices. The
answers and their confidence are ``nca_lm.decisions``: the questions are
answered in parallel from one state and none depends on another, as in the
public description of Jev. Every head is trained against a label the data
already holds or the field gives itself, with a proper scoring rule, so the
confidence is something the rest of the system can lean on:

    right   will this cell's next-token prediction be correct? (noul)
    stop    does the turn end with the next token? (noul)
    tier    which answer tier is this cell speaking in? (choice)

A head starts at zero, which is the uniform distribution: confidence 0, an
honest "I don't know yet".
"""

import torch

from nca_lm import decisions

TRUE, FALSE = 0, 1  # a noul's choices, "true" first
IGNORE = -1         # a position with no label for a head


def right_labels(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``TRUE`` where the field's own pick is the target token."""
    return (logits.argmax(dim=-1) != y).long()


def stop_labels(y: torch.Tensor, stop_ids) -> torch.Tensor:
    """``TRUE`` where the next token ends the turn."""
    ends = torch.zeros(y.numel(), dtype=torch.bool, device=y.device)
    for token in stop_ids:
        ends |= y.reshape(-1) == token
    return (~ends).long().reshape(y.shape)


def tier_labels(reference: torch.Tensor, tier: int) -> torch.Tensor:
    """Every position labelled ``tier``, or ``IGNORE`` when there is none."""
    return torch.full(reference.shape, IGNORE if tier is None else tier,
                      dtype=torch.long, device=reference.device)


def head_losses(head_logits: dict, labels: dict, kind: str = "brier") -> dict:
    """One scalar per head that has a label: the calibration loss over the
    positions that carry one. A head with no labelled position is left out."""
    out = {}
    for name, logits in head_logits.items():
        if name not in labels:
            continue
        flat, target = logits.reshape(-1, logits.size(-1)), labels[name].reshape(-1)
        keep = target != IGNORE
        if keep.any():
            out[name] = decisions.calibration_loss(flat[keep].softmax(-1),
                                                   target[keep], kind=kind)
    return out


def head_scores(head_logits: dict, labels: dict, bins: int = 10) -> dict:
    """Accuracy, calibration error and Brier score per head that has a
    label. Numbers to report, no gradients."""
    out = {}
    for name, logits in head_logits.items():
        if name not in labels:
            continue
        flat, target = logits.reshape(-1, logits.size(-1)), labels[name].reshape(-1)
        keep = target != IGNORE
        if not keep.any():
            continue
        probs = flat[keep].softmax(-1).tolist()
        truth = target[keep].tolist()
        out[name] = {
            "acc": sum(p.index(max(p)) == t for p, t in zip(probs, truth)) / len(truth),
            "ece": decisions.expected_calibration_error(probs, truth, bins=bins),
            "brier": decisions.brier(probs, truth),
        }
    return out


def scores_str(scores: dict) -> str:
    """``right acc 0.912 ece 0.034`` per head, in the heads' own order."""
    return "  ".join(f"{name} acc {s['acc']:.3f} ece {s['ece']:.3f}"
                     for name, s in scores.items())


def gated_logits(shallow_logits: torch.Tensor, shallow_right: torch.Tensor,
                 deep_logits: torch.Tensor, threshold: float) -> torch.Tensor:
    """Each position read from the shallower field where that field says it
    will be right with at least ``threshold``, and from the deeper one
    everywhere else.

    ``shallow_right`` is the shallower field's ``right`` distribution over
    its two choices, ``true`` first -- the head's own output, not one
    probability squeezed out of it. The deeper field is never asked: it is
    the fallback, and asking it would mean settling everything deeply.
    """
    if shallow_right.shape != shallow_logits.shape[:-1] + (2,):
        raise ValueError("shallow_right is the right head's distribution over "
                         f"its two choices, {tuple(shallow_logits.shape[:-1])} + (2,); "
                         f"got {tuple(shallow_right.shape)}")
    confident = shallow_right[..., TRUE] >= threshold
    return torch.where(confident.unsqueeze(-1), shallow_logits, deep_logits)


def share_confident(shallow_right: torch.Tensor, threshold: float) -> float:
    """The share of positions the shallower field claims at ``threshold``."""
    return (shallow_right[..., TRUE] >= threshold).float().mean().item()
