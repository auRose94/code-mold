import pytest

import bench_fit


def test_limit_is_the_floor_until_there_is_history():
    assert bench_fit.stall_limit([]) == 20.0
    assert bench_fit.stall_limit([1.0]) == 20.0


def test_limit_scales_with_typical_step_time():
    # 12x a 5s median is 60s; one slow outlier must not move it much.
    assert bench_fit.stall_limit([5.0] * 10) == pytest.approx(60.0)
    assert bench_fit.stall_limit([5.0] * 10 + [40.0]) == pytest.approx(60.0)
