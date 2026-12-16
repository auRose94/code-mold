"""NCA-LM: a Neural Cellular Automaton language model.

An unconventional, autoregressive text generator. Instead of attention or
recurrence, a 1D field of cells evolves synchronously under a shared neural
rule until it settles; the settled field is read out as next-token logits.
"""

from .core import build_causal_percept, step_field, settle, readout
from .model import NCA_LM

__all__ = ["build_causal_percept", "step_field", "settle", "readout", "NCA_LM"]