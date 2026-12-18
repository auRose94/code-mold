"""Shapes: parameter budgets and matched hidden widths (pure functions)."""

import pytest

import tsweep
from nca_lm import shapes

HOP_ARCHES = ["field2d-attn", "field3d-attn", "field4d-attn"]
CFG = {"vocab": 16, "d_model": 8, "hidden": 13, "grid_width": 4,
       "grid_height": 4, "grid_depth": 2, "grid_layers": 2}


def build(arch):
    return tsweep.build_model(arch, CFG, 1)


class TestSlots:
    @pytest.mark.parametrize("arch", sorted(shapes.SLOTS))
    def test_slot_count_is_the_rule_input_width(self, arch):
        assert build(arch).w1.shape[1] == shapes.SLOTS[arch] * CFG["d_model"]


class TestRuleParams:
    @pytest.mark.parametrize("arch", sorted(shapes.SLOTS))
    def test_matches_the_built_model(self, arch):
        built = sum(p.numel() for p in build(arch).rule_params())
        assert shapes.rule_params(arch, CFG["d_model"], CFG["hidden"]) == built


class TestMatchedHidden:
    def test_three_topologies_one_budget(self):
        budget = 25_000_000
        widths = {a: shapes.matched_hidden(a, 256, budget) for a in HOP_ARCHES}
        sizes = {a: shapes.rule_params(a, 256, h) for a, h in widths.items()}
        # Every arm within 2% of the budget and of each other.
        assert all(0.98 < s / budget < 1.02 for s in sizes.values()), sizes
        # More perception slots, narrower rule.
        assert widths["field2d-attn"] > widths["field3d-attn"] > widths["field4d-attn"]

    def test_widths_land_on_tensor_friendly_multiples(self):
        for arch in shapes.SLOTS:
            h = shapes.matched_hidden(arch, 256, 25_000_000)
            assert h % 64 == 0 and h > 0

    def test_expected_widths(self):
        # The A/B arms: the ratio 6080/2240 = 2.7 mirrors the billion-tier
        # candidates (3D+hop H=30720 vs 4D+hop H=11264).
        got = [shapes.matched_hidden(a, 256, 25_000_000) for a in HOP_ARCHES]
        assert got == [13952, 6080, 2240]

    def test_small_budgets_stay_positive(self):
        assert shapes.matched_hidden("field4d-attn", 8, 1) == 64
