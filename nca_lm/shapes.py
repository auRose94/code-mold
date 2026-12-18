"""Field shapes: how one parameter budget splits across a topology.

Every topology runs the same shared MLP rule on a perception vector of
``SLOTS[arch] * d_model`` numbers. At a fixed ``d_model`` a topology with
more slots therefore needs a narrower hidden layer for the same parameter
count — which is the fair way to compare topologies: equal rule budgets,
not equal hidden widths.
"""

# Perception slots per topology: self + causal neighbours (+ attention pool).
SLOTS = {"field2d": 5, "field2d-attn": 6, "field3d": 14, "field3d-attn": 15,
         "field4d": 41, "field4d-attn": 42}


def rule_params(arch: str, d_model: int, hidden: int) -> int:
    """Parameters of the shared MLP rule (w1, b1, w2, b2)."""
    return hidden * (SLOTS[arch] * d_model + 1 + d_model) + d_model


def matched_hidden(arch: str, d_model: int, budget: int,
                   multiple: int = 64) -> int:
    """Hidden width that gives ``arch`` about ``budget`` rule parameters."""
    per_h = SLOTS[arch] * d_model + 1 + d_model
    return max(multiple, int(round(budget / per_h / multiple)) * multiple)
