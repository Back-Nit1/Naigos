"""The terrain-resolution benchmark's pure functions.

`naigos/bench/terrain_resolution.py` is split so that everything deciding what a
measurement *means* is NumPy-only, with JAX, the DEM cache and the clock confined
to the measurement half. That split is what makes these tests possible without a
cache, and it is asserted here too: a benchmark whose arithmetic is only
exercised by running the benchmark is a benchmark whose arithmetic is untested.

The important cases are not the happy paths. They are:

  * `recommend` must be a pure function of the records plus a stated policy, and
    must never claim a configuration passed on an AOI it was not measured on;
  * `PUBLISHED_DEFAULTS` must actually match the shipped defaults, so that
    changing a default without re-running the published results fails here;
  * `los_agreement` must keep false-visible and false-masked apart, because they
    are not symmetric errors and averaging them into an accuracy number is how
    the coarse-grid bias becomes invisible.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from naigos.bench.terrain_resolution import (
    PUBLISHED_DEFAULTS,
    GridPlan,
    ResolutionPolicy,
    diagonal_m,
    height_agreement,
    los_agreement,
    plan_grid,
    ray_step_m,
    recommend,
    sample_ray_endpoints,
    sampling_adequacy,
    soft_visibility,
    throughput_sensitivity,
    throughput_stats,
)

# --- grid planning ------------------------------------------------------------


def test_plan_grid_floors_inside_the_dem_and_refuses_degenerate_cells():
    # 99.7 km at 500 m is 199.4 cells. Rounding up would place the eastern column
    # outside the cached raster, which `TheatreTooSmall` exists to prevent.
    p = plan_grid(99_700.0, 134_600.0, 500.0)
    assert (p.nx, p.ny) == (199, 269)
    assert p.extent_x_m == 198 * 500.0
    assert p.extent_y_m == 268 * 500.0
    assert p.cells == 199 * 269
    assert p.heightmap_bytes == 199 * 269 * 4
    assert GridPlan(**p.as_dict()) == p

    coarse = plan_grid(100_000.0, 100_000.0, 1000.0)
    fine = plan_grid(100_000.0, 100_000.0, 100.0)
    assert fine.heightmap_bytes == pytest.approx(coarse.heightmap_bytes * 100, rel=0.05)

    with pytest.raises(ValueError, match="not a surface"):
        plan_grid(1_000.0, 1_000.0, 900.0)
    with pytest.raises(ValueError, match="positive"):
        plan_grid(1_000.0, 1_000.0, 0.0)


# --- sampling adequacy --------------------------------------------------------


def test_ray_step_sampling_adequacy_and_diagonal():
    # The failure the DEVLOG records: a 128 km ray at 24 samples steps 5.3 km.
    assert ray_step_m(128_000.0, 24) == pytest.approx(5_333.3, abs=1.0)
    # At 1500 m cells that march skips ~3.6 cells per sample.
    assert sampling_adequacy(128_000.0, 24, 1500.0) == pytest.approx(3.56, abs=0.01)
    # Refining the grid makes adequacy *worse* at a fixed sample count.
    assert sampling_adequacy(128_000.0, 24, 100.0) > sampling_adequacy(128_000.0, 24, 1500.0)
    assert sampling_adequacy(100_000.0, 192, 500.0) == pytest.approx(
        sampling_adequacy(100_000.0, 96, 500.0) / 2.0)
    with pytest.raises(ValueError):
        ray_step_m(1000.0, 0)
    assert diagonal_m(3.0, 4.0) == pytest.approx(5.0)
    assert diagonal_m(99_000.0, 134_000.0) == pytest.approx(math.hypot(99_000.0, 134_000.0))


# --- throughput ---------------------------------------------------------------


def test_throughput_is_best_of_n_and_reports_median_and_spread():
    """Interference only ever adds time, so the fastest run is the estimate."""
    s = throughput_stats([0.10, 0.20, 0.40], n_worlds=10, n_steps=100, n_blue=4)
    assert s["estimator"] == "best-of-n"
    assert s["best_s"] == 0.10
    assert s["world_steps_per_s"] == pytest.approx(1000 / 0.10)
    assert s["agent_steps_per_s"] == pytest.approx(s["world_steps_per_s"] * 4)
    # the median is still reported, and it is a different number
    assert s["median_agent_steps_per_s"] == pytest.approx(1000 * 4 / 0.20)
    assert s["agent_steps_per_s"] > s["median_agent_steps_per_s"]

    quiet = throughput_stats([0.100, 0.101, 0.102], 1, 1, 1)
    noisy = throughput_stats([0.100, 0.180, 0.260], 1, 1, 1)
    assert quiet["spread_frac"] < 0.05
    assert noisy["spread_frac"] > 1.0
    assert quiet["world_steps_per_s"] == pytest.approx(noisy["world_steps_per_s"])

    with pytest.raises(ValueError, match="no timing samples"):
        throughput_stats([], 1, 1, 1)
    with pytest.raises(ValueError, match="positive"):
        throughput_stats([0.1, 0.0], 1, 1, 1)


# --- line-of-sight agreement --------------------------------------------------


def test_soft_visibility_is_the_envs_sigmoid():
    assert soft_visibility(np.array([0.0]), 60.0)[0] == pytest.approx(0.5)
    assert soft_visibility(np.array([600.0]), 60.0)[0] > 0.99
    assert soft_visibility(np.array([-600.0]), 60.0)[0] < 0.01
    # monotone in clearance: the gradient the reward shaping relies on
    xs = np.linspace(-300, 300, 50)
    assert np.all(np.diff(soft_visibility(xs, 60.0)) > 0)


def test_los_agreement_keeps_the_two_errors_apart_and_reports_the_bias_direction():
    # ref: masked, masked, clear, clear.  grid: says clear on the first (the
    # coarse-grid failure mode) and masked on the last (the opposite error).
    ref = np.array([-100.0, -100.0, 100.0, 100.0])
    grid = np.array([50.0, -100.0, 100.0, -50.0])
    a = los_agreement(ref, grid, clearance_scale_m=60.0)
    assert a["n_rays"] == 4
    assert a["false_visible_rate"] == 0.25
    assert a["false_masked_rate"] == 0.25
    assert a["sign_agreement"] == 0.5
    assert a["ref_visible_fraction"] == 0.5
    assert a["grid_visible_fraction"] == 0.5
    # equal and opposite errors cancel here, which is why both rates are reported
    assert a["visible_fraction_error_pp"] == pytest.approx(0.0)

    # A grid that smooths ridges away over-reports visibility, and says so.
    ref = np.full(100, -50.0)
    grid = ref.copy()
    grid[:10] = 25.0
    a = los_agreement(ref, grid)
    assert a["false_visible_rate"] == pytest.approx(0.10)
    assert a["false_masked_rate"] == 0.0
    assert a["clearance_bias_m"] > 0
    assert a["soft_visibility_bias"] > 0
    assert a["visible_fraction_error_pp"] == pytest.approx(10.0)

    ref = np.linspace(-500, 500, 101)
    a = los_agreement(ref, ref.copy())
    assert a["sign_agreement"] == 1.0
    assert a["false_visible_rate"] == 0.0
    assert a["clearance_mae_m"] == 0.0
    assert a["soft_visibility_mae"] == 0.0


def test_los_agreement_drops_no_data_rays_and_rejects_bad_inputs():
    a = los_agreement(np.array([10.0, np.nan, -10.0]), np.array([10.0, 5.0, np.nan]))
    assert a["n_rays"] == 1
    assert a["n_discarded"] == 2
    assert a["sign_agreement"] == 1.0
    with pytest.raises(ValueError, match="shape mismatch"):
        los_agreement(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="no finite"):
        los_agreement(np.array([np.nan]), np.array([np.nan]))


def test_height_agreement_reports_the_tail_not_just_the_mean():
    err = np.zeros(100)
    err[-1] = 200.0  # one bad cell, e.g. a ridge crest lost to resampling
    a = height_agreement(np.zeros(100), err)
    assert a["mean_abs_m"] == pytest.approx(2.0)
    assert a["max_abs_m"] == 200.0
    assert a["p95_abs_m"] < a["max_abs_m"]


# --- ray sampling -------------------------------------------------------------


def test_ray_endpoints_are_reproducible_and_stay_off_the_clamping_edge():
    """The same geometry must be reused, or resolutions differ by sampling noise."""
    ex, ey = 100_000.0, 80_000.0
    a = sample_ray_endpoints(ex, ey, 64, seed=7)
    b = sample_ray_endpoints(ex, ey, 64, seed=7)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert sample_ray_endpoints(ex, ey, 64, seed=8)[0].tolist() != a[0].tolist()

    for pts in sample_ray_endpoints(ex, ey, 500, seed=0, inset_frac=0.02):
        assert pts.shape == (500, 2)
        assert pts[:, 0].min() >= 0.02 * ex and pts[:, 0].max() <= 0.98 * ex
        assert pts[:, 1].min() >= 0.02 * ey and pts[:, 1].max() <= 0.98 * ey

    with pytest.raises(ValueError):
        sample_ray_endpoints(1000.0, 1000.0, 0, seed=0)


# --- the recommendation -------------------------------------------------------


def _record(aoi, cell_m, los_samples, *, agent_steps, false_visible, soft_mae=0.001,
            endpoint_p95=1.0, endpoint_build_s=0.01, payload=1024, endpoint_ns=(512,),
            ray_step_cells=1.0):
    return {
        "aoi": aoi,
        "cell_m": float(cell_m),
        "grid": {
            "nx": 10, "ny": 10, "cells": 100,
            "extent_x_m": 1e5, "extent_y_m": 1e5, "diagonal_m": 1.4e5,
            "heightmap_bytes": 400, "relief_m": [0.0, 1.0],
            "los_samples": int(los_samples),
            "ray_step_m_diagonal": 1000.0,
            "ray_step_cells_diagonal": float(ray_step_cells),
        },
        "throughput": {"agent_steps_per_s": float(agent_steps), "spread_frac": 0.01},
        "los": {"false_visible_rate": float(false_visible), "soft_visibility_mae": float(soft_mae)},
        "endpoints": [
            {"n": int(n), "build_s": float(endpoint_build_s), "payload_bytes": int(payload),
             "agreement": {"p95_abs_m": float(endpoint_p95)}}
            for n in endpoint_ns
        ],
    }


def test_recommendation_prefers_the_fastest_passing_configuration_then_the_coarser_grid():
    r = recommend([
        _record("a", 1500, 96, agent_steps=100_000, false_visible=0.05),  # too inaccurate
        _record("a", 500, 96, agent_steps=99_000, false_visible=0.010),  # passes, fast
        _record("a", 500, 384, agent_steps=25_000, false_visible=0.005),  # passes, slow
    ])
    assert (r["physics_cell_m"], r["physics_los_samples"]) == (500.0, 96)
    r = recommend([
        _record("a", 500, 96, agent_steps=100_000, false_visible=0.01),
        _record("a", 100, 96, agent_steps=100_000, false_visible=0.01),
    ])
    assert r["physics_cell_m"] == 500.0


def test_a_configuration_must_be_measured_and_pass_on_every_aoi():
    r = recommend([
        _record("a", 500, 96, agent_steps=100_000, false_visible=0.010),
        _record("b", 500, 96, agent_steps=100_000, false_visible=0.050),  # fails here
        _record("a", 100, 96, agent_steps=100_000, false_visible=0.010),
        _record("b", 100, 96, agent_steps=100_000, false_visible=0.010),
    ])
    assert r["physics_cell_m"] == 100.0
    failed = next(c for c in r["physics_candidates"] if c["cell_m"] == 500.0)
    assert not failed["passes"] and any("b:" in f for f in failed["failures"])

    r = recommend([
        _record("a", 500, 96, agent_steps=100_000, false_visible=0.001),
        _record("a", 100, 96, agent_steps=100_000, false_visible=0.001),
        _record("b", 100, 96, agent_steps=100_000, false_visible=0.001),
    ])
    partial = next(c for c in r["physics_candidates"] if c["cell_m"] == 500.0)
    assert not partial["passes"]
    assert any("not measured on b" in f for f in partial["failures"])
    assert r["physics_cell_m"] == 100.0


def test_throughput_is_judged_against_the_published_baseline_not_the_fastest_row():
    """A ratio taken against a sweep maximum follows whichever row ran cleanest."""
    r = recommend([
        # baseline configuration, deliberately not the fastest row in the sweep
        _record("a", 1500, 96, agent_steps=100_000, false_visible=0.05),
        _record("a", 500, 96, agent_steps=90_000, false_visible=0.01),
        _record("a", 250, 96, agent_steps=200_000, false_visible=0.01),
    ], ResolutionPolicy(min_throughput_frac=0.80))
    assert r["throughput_baseline"]["a"]["agent_steps_per_s"] == 100_000
    assert r["throughput_baseline"]["a"]["is_the_published_configuration"] is True
    # 90k is 0.90x the baseline (passes) but only 0.45x the sweep maximum
    assert all(c["passes"] for c in r["physics_candidates"] if c["cell_m"] in (500.0, 250.0))

    # and when the baseline was not measured, the fallback says so
    r = recommend([_record("a", 500, 96, agent_steps=100_000, false_visible=0.01)])
    assert r["throughput_baseline"]["a"]["is_the_published_configuration"] is False


def test_ray_step_is_advisory_and_never_rejects_a_configuration():
    """The march-step heuristic is a mechanism diagnostic, not the outcome."""
    records = [_record("a", 100, 96, agent_steps=100_000, false_visible=0.01,
                       ray_step_cells=17.4)]
    r = recommend(records)
    cand = r["physics_candidates"][0]
    assert cand["passes"]
    assert cand["advisories"] and "not resolved" in cand["advisories"][0]


def test_presentation_takes_the_finest_grid_above_the_agl_floor_and_the_smallest_payload():
    r = recommend([
        _record("a", 500, 96, agent_steps=1, false_visible=0.9, endpoint_p95=5.0, endpoint_ns=(512, 1024)),
        _record("a", 100, 96, agent_steps=1, false_visible=0.9, endpoint_p95=9.0, endpoint_ns=(512, 1024)),
    ])
    assert r["presentation_cell_m"] == 100.0
    assert r["presentation_endpoint_n"] == 512

    r = recommend([
        _record("a", 500, 96, agent_steps=1, false_visible=0.9, endpoint_p95=13.0),
        _record("a", 100, 96, agent_steps=1, false_visible=0.9, endpoint_p95=25.5),
    ], ResolutionPolicy(max_endpoint_p95_error_m=15.0))
    assert r["presentation_cell_m"] == 500.0

    # each endpoint is counted once, not once per march length
    cand = recommend([
        _record("a", 500, s, agent_steps=1, false_visible=0.9, endpoint_p95=99.0) for s in (96, 192, 384)
    ])["presentation_candidates"]
    assert len(cand) == 1 and len(cand[0]["failures"]) == 1


def test_recommend_records_its_policy_and_declines_without_passing_or_any_records():
    r = recommend([_record("a", 1500, 96, agent_steps=100_000, false_visible=0.9,
                           soft_mae=0.9, endpoint_p95=999.0)])
    assert r["physics_cell_m"] is None
    assert r["presentation_cell_m"] is None
    assert r["policy"]["max_false_visible_rate"] == ResolutionPolicy().max_false_visible_rate
    assert r["policy"]["baseline_cell_m"] == ResolutionPolicy().baseline_cell_m
    with pytest.raises(ValueError, match="no records"):
        recommend([])


# --- sensitivity --------------------------------------------------------------


def test_sensitivity_separates_the_grid_axis_from_the_march_axis():
    records = [
        _record("a", 1500, 96, agent_steps=100_000, false_visible=0.01),
        _record("a", 100, 96, agent_steps=98_000, false_visible=0.01),
        _record("a", 1500, 384, agent_steps=25_000, false_visible=0.01),
    ]
    s = throughput_sensitivity(records)
    by_cell = next(e for e in s["vs_cell_at_fixed_los_samples"] if e["los_samples"] == 96)
    assert by_cell["reference_cell_m"] == 1500.0
    assert [p["relative"] for p in by_cell["points"]] == pytest.approx([1.0, 0.98])
    by_march = next(e for e in s["vs_los_samples_at_fixed_cell"] if e["cell_m"] == 1500.0)
    assert by_march["reference_los_samples"] == 96
    assert [p["relative"] for p in by_march["points"]] == pytest.approx([1.0, 0.25])


# --- guards -------------------------------------------------------------------


def test_published_defaults_still_match_the_shipped_configuration():
    """Changing a default without re-running the published results fails here.

    `PUBLISHED_DEFAULTS` is what the recommendation is contrasted against. If it
    drifts from the code, the benchmark starts reporting "unchanged" about a
    configuration that changed, which is worse than reporting nothing.
    """
    import inspect

    from naigos.env.config import DetectionConfig, TerrainConfig
    from naigos.env.theatre_bridge import env_from_theatre

    assert TerrainConfig().cell == PUBLISHED_DEFAULTS["physics_cell_m"]
    assert DetectionConfig().los_samples == PUBLISHED_DEFAULTS["los_samples"]
    bridge_default = inspect.signature(env_from_theatre).parameters["cell_m"].default
    assert bridge_default == PUBLISHED_DEFAULTS["theatre_bridge_cell_m"]


def test_the_live_demo_cell_size_is_what_the_benchmark_says_it_is():
    import inspect

    pytest.importorskip("pyproj")
    from naigos.demo.live import build_terrain_grid, main  # noqa: F401
    from naigos.demo import live

    src = inspect.getsource(live.main)
    assert f'default={PUBLISHED_DEFAULTS["live_demo_cell_m"]}' in src, (
        "naigos.demo.live --cell-m no longer defaults to the value "
        "PUBLISHED_DEFAULTS records; the benchmark would misreport what shipped"
    )
    assert (
        inspect.signature(build_terrain_grid).parameters["n"].default
        == PUBLISHED_DEFAULTS["terrain_endpoint_n"]
    )


def test_the_env_does_not_depend_on_the_benchmark():
    """A benchmark must be able to measure the shipped configuration, not be it."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent
    offenders = [
        p.relative_to(root)
        for d in ("naigos/env", "naigos/rl", "naigos/data", "naigos/demo")
        for p in (root / d).rglob("*.py")
        if "naigos.bench" in p.read_text() or "from ..bench" in p.read_text()
    ]
    assert not offenders, f"benchmark imported by shipped code: {offenders}"
