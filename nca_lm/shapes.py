"""Field shapes: how one parameter budget splits across a topology.

Every topology runs the same shared MLP rule on a perception vector of
``SLOTS[arch] * d_model`` numbers. At a fixed ``d_model`` a topology with
more slots therefore needs a narrower hidden layer for the same parameter
count — which is the fair way to compare topologies: equal rule budgets,
not equal hidden widths. A ``-moe`` arch routes each cell through ``experts``
copies of its topology's rule: the budget then covers the experts plus their
router, and the width it returns is the per-expert one.
"""

# Perception slots per topology: self + causal neighbours (+ attention pool).
SLOTS = {"field2d": 5, "field2d-attn": 6, "field3d": 14, "field3d-attn": 15,
         "field4d": 41, "field4d-attn": 42}

# A routed arch is named after the dense topology whose rule it mixes.
MOE_SUFFIX = "-moe"


def _slots_of(arch: str) -> int:
    """Perception slots of ``arch``, or of the dense rule an ``-moe`` mixes."""
    base = arch[:-len(MOE_SUFFIX)] if arch.endswith(MOE_SUFFIX) else arch
    return SLOTS[base]


def rule_params(arch: str, d_model: int, hidden: int, experts: int = 1) -> int:
    """Parameters of the shared MLP rule (w1, b1, w2, b2).

    For an ``-moe`` arch, ``hidden`` is the per-expert width and the count
    covers the ``experts`` copies of the rule plus the router.
    """
    slots = _slots_of(arch)
    per_h = slots * d_model + 1 + d_model
    if arch.endswith(MOE_SUFFIX):
        per_expert = hidden * per_h + d_model
        router = (slots * d_model + 1) * experts
        return experts * per_expert + router
    return hidden * per_h + d_model


def matched_hidden(arch: str, d_model: int, budget: int, multiple: int = 64,
                   experts: int = 1) -> int:
    """Hidden width that gives ``arch`` about ``budget`` rule parameters.

    For an ``-moe`` arch the width is per expert: the budget is split over
    the ``experts`` copies of the rule, with the router (which does not
    scale with the width) paid first.
    """
    slots = _slots_of(arch)
    per_h = slots * d_model + 1 + d_model
    if arch.endswith(MOE_SUFFIX):
        fixed = (slots * d_model + 1) * experts + experts * d_model
        return max(multiple, int(round((budget - fixed)
                                       / (experts * per_h) / multiple)) * multiple)
    return max(multiple, int(round(budget / per_h / multiple)) * multiple)
