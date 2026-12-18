import pytest

import bench_fit


def test_limit_is_generous_until_there_is_history():
    # A deep-band step legitimately takes a minute, and with no median yet
    # only a wedged context (a quarter of an hour) counts as a stall.
    assert bench_fit.stall_limit([]) == 900.0
    assert bench_fit.stall_limit([1.0]) == 900.0
    assert bench_fit.stall_limit([1.0, 1.0]) == 900.0
    assert bench_fit.stall_limit([1.0] * 3) == 20.0


def test_limit_scales_with_typical_step_time():
    # 12x a 5s median is 60s; one slow outlier must not move it much.
    assert bench_fit.stall_limit([5.0] * 10) == pytest.approx(60.0)
    assert bench_fit.stall_limit([5.0] * 10 + [40.0]) == pytest.approx(60.0)


def test_limit_uses_the_recent_median_not_the_oldest():
    # Steady at 5s, then a slower phase: the limit follows the last 30 steps.
    times = [5.0] * 40 + [10.0] * 30
    assert bench_fit.stall_limit(times) == pytest.approx(120.0)
