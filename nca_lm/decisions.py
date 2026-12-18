"""Typed decisions with calibrated confidence, Jev-style.

Jev (TypeSafe AI, 2026) is a proprietary discriminative "System One" model:
given a state plus typed multiple-choice questions it returns, in parallel,
one probability distribution per question together with a typed answer and
a confidence. It never generates text. The model itself is not public; this
module implements only what the public description commits to
(https://en.wikipedia.org/wiki/Jev_(AI_model)) as pure functions, so heads
we train locally can speak the same shape.

Kinds:
- ``noul``: binary, choices "true"/"false"; the typed value is a bool.
- ``choice``: an unordered list of items; the value is the chosen item,
  or the mode's index when no items are given.
- ``score``: an ordered list of items; the value is the probability-weighted
  average index.

Confidence is a fixed formula of the distribution, never generated text.
For noul/choice it rescales the mode's probability into [0, 1]; for score
it measures the spread around the mode against the uniform spread. Edge
cases, by construction: a uniform distribution has confidence 0.0, a
one-hot distribution 1.0.

The calibration tools (``brier``, ``log_loss``, ``expected_calibration_error``,
``reliability_curve``) score a head's distributions against known-correct
answers, and ``calibration_loss`` is their differentiable torch form for
training such a head.
"""

import math
from dataclasses import dataclass

import torch

NOUL_ITEMS = ("true", "false")
QUESTION_KINDS = ("noul", "choice", "score")

# Distributions must sum to 1 within float noise, not within hand-waving.
_SUM_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Decision:
    """One question's outcome: the distribution, its typed value, confidence."""

    kind: str
    distribution: list[float]
    value: bool | str | float
    confidence: float


def _validated(probs: list[float]) -> list[float]:
    """Return ``probs`` as a float list, or raise ValueError with the reason."""
    if len(probs) < 2:
        raise ValueError(f"a decision needs >= 2 choices, got {len(probs)}")
    probs = [float(p) for p in probs]
    if any(p < 0.0 for p in probs):
        raise ValueError("probabilities must be non-negative")
    if abs(sum(probs) - 1.0) > _SUM_TOLERANCE:
        raise ValueError(f"probabilities must sum to 1, got {sum(probs)}")
    return probs


def _mode(probs: list[float]) -> int:
    # max() keeps the first maximum, so ties break toward the lower index.
    return max(range(len(probs)), key=lambda i: probs[i])


def answer(probs: list[float], kind: str,
           items: list[str] | None = None) -> Decision:
    """Turn one distribution into a Decision: typed value + confidence.

    ``items`` labels the choices for ``choice``; without it the value is the
    mode's index. ``noul`` takes no items (its choices are fixed) and yields
    a bool. Unknown kinds and invalid distributions raise ValueError.
    """
    if kind not in QUESTION_KINDS:
        raise ValueError(f"kind must be one of {QUESTION_KINDS}, got {kind!r}")
    probs = _validated(probs)
    n = len(probs)
    if kind == "noul":
        if items is not None:
            raise ValueError("noul has fixed choices; pass no items")
        if n != 2:
            raise ValueError(f"noul is binary, got {n} choices")
        value = probs[0] >= probs[1]  # "true" first: ties keep the lower index
        confidence = (max(probs) - 1.0 / n) / (1.0 - 1.0 / n)
        return Decision(kind, probs, value, confidence)
    if kind == "choice":
        if items is not None and len(items) != n:
            raise ValueError(f"{len(items)} items for {n} probabilities")
        mode = _mode(probs)
        value = items[mode] if items else mode
        return Decision(kind, probs, value,
                        (max(probs) - 1.0 / n) / (1.0 - 1.0 / n))
    # score: value is the probability-weighted average index; confidence is
    # how tightly the mass hugs the mode, 1 - MAD/MAD_uniform where MAD is
    # measured from the mode and MAD_uniform is the uniform distribution's
    # MAD from the center. Off-center mass inflates MAD past MAD_uniform,
    # so the clamp, not the formula, is what keeps uniformity at 0.
    mode = _mode(probs)
    value = sum(i * p for i, p in enumerate(probs))
    mad = sum(p * abs(i - mode) for i, p in enumerate(probs))
    mad_uniform = sum(abs(i - (n - 1) / 2.0) for i in range(n)) / n
    return Decision(kind, probs, value, max(0.0, 1.0 - mad / mad_uniform))


@dataclass(frozen=True)
class Question:
    """A typed question, mirroring the public API's JSON object shape.

    ``items`` is the choice list for choice/score questions (JSON ``items``);
    noul has fixed choices and carries none.
    """

    type: str
    instructions: str
    criteria: str
    items: list[str] | None = None


def validate_question(obj: dict) -> list[str]:
    """Validation errors for one JSON question object ([] when valid)."""
    if not isinstance(obj, dict):
        return ["question must be a JSON object"]
    errors: list[str] = []
    kind = obj.get("type")
    if kind not in QUESTION_KINDS:
        errors.append(f"type must be one of {QUESTION_KINDS}, got {kind!r}")
    for field in ("instructions", "criteria"):
        v = obj.get(field)
        if not isinstance(v, str) or not v.strip():
            errors.append(f"{field} must be a non-empty string")
    items = obj.get("items")
    if kind == "noul":
        if items is not None:
            errors.append("noul has fixed choices; items must be absent")
    elif (not isinstance(items, list) or len(items) < 2
          or not all(isinstance(i, str) and i.strip() for i in items)):
        errors.append(f"{kind} needs items: >= 2 non-empty strings")
    elif len(set(items)) != len(items):
        errors.append("items must be distinct")
    return errors


def parse_question(obj: dict) -> Question:
    """Build a Question from JSON, raising ValueError on any validation error."""
    errors = validate_question(obj)
    if errors:
        raise ValueError("; ".join(errors))
    return Question(type=obj["type"], instructions=obj["instructions"],
                    criteria=obj["criteria"], items=obj.get("items"))


def _check_pairs(probs: list[list[float]], correct: list[int]) -> None:
    """Validate a batch of (distribution, correct index) pairs."""
    if not probs:
        raise ValueError("calibration needs at least one prediction")
    if len(probs) != len(correct):
        raise ValueError(f"{len(probs)} distributions for "
                         f"{len(correct)} answers")
    for p, c in zip(probs, correct):
        _validated(p)
        if not 0 <= c < len(p):
            raise ValueError(f"correct index {c} out of range for "
                             f"{len(p)} choices")


def brier(probs: list[list[float]], correct: list[int]) -> float:
    """Mean multi-class Brier score: mean of sum_i (p_i - 1[i==correct])^2.

    0.0 when every distribution is the correct one-hot; the worst case is
    2.0 for binary questions (this is the multi-class sum form, not the
    halved binary one — 2.0, not 1.0, is "confidently and fully wrong").
    """
    _check_pairs(probs, correct)
    total = 0.0
    for p, c in zip(probs, correct):
        total += sum((pi - (1.0 if i == c else 0.0)) ** 2
                     for i, pi in enumerate(p))
    return total / len(probs)


def log_loss(probs: list[list[float]], correct: list[int]) -> float:
    """Mean -log p(correct), probabilities clamped at 1e-12.

    The clamp keeps a confidently wrong prediction huge but finite — an
    infinite loss would poison everything averaged with it.
    """
    _check_pairs(probs, correct)
    total = 0.0
    for p, c in zip(probs, correct):
        total += -math.log(max(p[c], 1e-12))
    return total / len(probs)


def _bin_stats(probs: list[list[float]], correct: list[int],
               bins: int) -> tuple[list[float], list[float], list[int]]:
    """Per-bin (hits, confidence mass, question count), uniform-width bins."""
    hits, conf, counts = [0.0] * bins, [0.0] * bins, [0] * bins
    for p, c in zip(probs, correct):
        b = min(int(max(p) * bins), bins - 1)
        hits[b] += 1.0 if _mode(p) == c else 0.0
        conf[b] += max(p)
        counts[b] += 1
    return hits, conf, counts


def expected_calibration_error(probs: list[list[float]], correct: list[int],
                               bins: int = 10) -> float:
    """Top-probability ECE with uniform-width binning.

    Each question lands in the bin indexed by ``int(max(p) * bins)`` (clamped
    into the last bin, which is closed): bin m covers [m/bins, (m+1)/bins).
    Within a bin, mean confidence is compared to accuracy (argmax correct),
    and ECE is the count-weighted mean of those absolute gaps; empty bins
    contribute nothing.
    """
    if bins < 1:
        raise ValueError("bins must be >= 1")
    _check_pairs(probs, correct)
    hits, conf, counts = _bin_stats(probs, correct, bins)
    n = len(probs)
    return sum(counts[b] / n * abs(hits[b] / counts[b] - conf[b] / counts[b])
               for b in range(bins) if counts[b])


def reliability_curve(probs: list[list[float]], correct: list[int],
                      bins: int = 10) -> tuple[list[float], list[float],
                                               list[int]]:
    """(accuracies, mean confidences, counts) per non-empty bin, in bin order.

    The companion to expected_calibration_error, same binning: a perfectly
    calibrated head lies on the diagonal, accuracy == confidence per bin.
    """
    if bins < 1:
        raise ValueError("bins must be >= 1")
    _check_pairs(probs, correct)
    hits, conf, counts = _bin_stats(probs, correct, bins)
    accs, confs, ns = [], [], []
    for b in range(bins):
        if counts[b]:
            accs.append(hits[b] / counts[b])
            confs.append(conf[b] / counts[b])
            ns.append(counts[b])
    return accs, confs, ns


def calibration_loss(probs: torch.Tensor, correct: torch.Tensor,
                     kind: str = "brier") -> torch.Tensor:
    """Differentiable calibration loss over a batch of distributions.

    ``probs``: (N, n) row-stochastic, as softmax over a head's logits;
    ``correct``: (N,) long indices of the right choice. ``kind`` is "brier"
    or "log", matching the pure scores above; scalar tensor out.
    """
    if kind not in ("brier", "log"):
        raise ValueError(f"kind must be 'brier' or 'log', got {kind!r}")
    if probs.dim() != 2 or correct.dim() != 1 \
            or probs.shape[0] != correct.shape[0]:
        raise ValueError("probs must be (N, n) and correct (N,)")
    if probs.shape[0] == 0:
        raise ValueError("calibration needs at least one prediction")
    n = probs.shape[1]
    if bool((correct < 0).any()) or bool((correct >= n).any()):
        raise ValueError("correct index out of range")
    idx = correct.unsqueeze(1)
    if kind == "brier":
        onehot = torch.zeros_like(probs).scatter(1, idx, 1.0)
        return ((probs - onehot) ** 2).sum(dim=1).mean()
    picked = probs.clamp_min(1e-12).log().gather(1, idx)
    return -picked.squeeze(1).mean()
