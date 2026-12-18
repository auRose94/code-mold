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


MOE_CFG = {**CFG, "experts": 4, "top_k": 2}


class TestMoeBudget:
    def test_matches_the_built_model(self):
        built = tsweep.build_model("field2d-attn-moe", MOE_CFG, 1)
        rule = sum(p.numel() for p in built.rule_params())
        router = built.w_router.numel() + built.b_router.numel()
        assert shapes.rule_params("field2d-attn-moe", CFG["d_model"],
                                  CFG["hidden"], experts=4) == rule + router

    def test_one_expert_is_the_dense_rule_plus_its_router(self):
        dense = shapes.rule_params("field2d-attn", CFG["d_model"], 128)
        moe1 = shapes.rule_params("field2d-attn-moe", CFG["d_model"], 128,
                                  experts=1)
        assert moe1 == dense + (shapes.SLOTS["field2d-attn"] * CFG["d_model"] + 1)

    def test_eight_experts_cost_eight_dense_rules_plus_one_router(self):
        D, H, E = 256, 512, 8
        per_expert = shapes.rule_params("field2d-attn", D, H)
        total = shapes.rule_params("field2d-attn-moe", D, H, experts=E)
        assert total == E * per_expert + (6 * D + 1) * E

    def test_matched_hidden_splits_one_budget_across_experts(self):
        budget = 25_000_000
        h = shapes.matched_hidden("field2d-attn-moe", 256, budget, experts=8)
        assert h % 64 == 0 and h > 0
        # Narrower than the dense arm, and still on budget.
        assert h < shapes.matched_hidden("field2d-attn", 256, budget)
        size = shapes.rule_params("field2d-attn-moe", 256, h, experts=8)
        assert 0.98 < size / budget < 1.02

    def test_small_budgets_stay_positive(self):
        assert shapes.matched_hidden("field2d-attn-moe", 8, 1, experts=8) == 64
