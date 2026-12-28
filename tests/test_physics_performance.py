"""Stable contract tests for the opt-in urban throughput benchmark."""

import pytest

from naigos.bench.urban_physics import summarize


def test_urban_benchmark_summary_units_and_invalid_measurements():
    got = summarize([2.0, 1.0, 1.5], n_worlds=4, n_steps=8)
    assert got == {
        "samples": 3, "best_s": 1.0, "median_s": 1.5, "world_steps_per_s": 32.0,
    }
    for samples, worlds, steps in (([], 1, 1), ([0.0], 1, 1), ([1.0], 0, 1)):
        with pytest.raises(ValueError):
            summarize(samples, n_worlds=worlds, n_steps=steps)
