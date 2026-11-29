"""The live worker must keep pace, and must never die silently.

Three failures that all looked the same in the browser -- aircraft not moving in
live time -- and none of which any other test caught:

* the CSAR camera raised `OverflowError` under NumPy 2 for any plane with
  `seed >= 26` (plane 1 onward), which killed the worker thread on step one;
* a dead worker left the HTTP server replaying one frozen snapshot with no sign
  of it in the page;
* after any stall the worker repaid the lost time as a burst of back-to-back
  steps, which the viewer showed as a fast-forward.

Unit-level: no server, no browser.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from naigos.data.geodetic import GeoRef
from naigos.demo import live
from naigos.env.config import EnvConfig
from naigos.env.flight_env import NaigosEnv
from naigos.vision import DownwardCamera

NOTES = {"georef": {"utm_epsg": 32639, "origin_easting_m": 500_000.0,
                    "origin_northing_m": 3_950_000.0}}
CFG = EnvConfig(n_blue=3, n_threat=8, n_threat_active=6, max_steps=120)


# --- camera: every plane's seed must render ------------------------------------------------


@pytest.mark.parametrize("plane", range(6))
def test_camera_renders_for_every_plane_seed(plane):
    """The live loop seeds plane i with `seed + i * 31` (csar.py); the hash used to
    overflow int32 for every i >= 1."""
    cam = DownwardCamera()
    frame = cam.render([45_000.0, 52_000.0, 1400.0], 0.3, 0.0, 1200.0, groups=[],
                       seed=plane * 31)
    assert frame.shape == (160, 160, 3) and frame.dtype == np.uint8


def test_camera_handles_a_large_seed_and_far_from_origin_positions():
    cam = DownwardCamera()
    frame = cam.render([-9.0e6, 9.0e6, 900.0], -1.0, 0.1, 700.0, groups=[], seed=2**31 - 1)
    assert frame.shape == (160, 160, 3)


# --- worker: a crash is loud ---------------------------------------------------------------


def _sim(**kw):
    return live.Simulation(env=NaigosEnv(CFG), policy=None, georef=GeoRef(**NOTES["georef"]),
                           speed=1e9, **kw)


def test_a_worker_crash_is_published_not_swallowed(capsys):
    sim = _sim()

    def boom(*a, **k):
        raise RuntimeError("camera exploded")

    sim._step = boom
    sim.run()                      # returns: the exception is handled, not propagated

    assert sim.error == "RuntimeError: camera exploded"
    frame = sim.latest()
    assert frame["sim_error"] == sim.error
    # the frame the page was already drawing is kept, so it can say what froze
    assert "aircraft" in frame
    err = capsys.readouterr().err
    assert "simulation worker stopped" in err and "camera exploded" in err


def test_a_healthy_worker_publishes_no_error():
    sim = _sim()
    assert sim.error is None
    assert "sim_error" not in sim.latest()


# --- worker: a stall is not repaid as a sprint ---------------------------------------------


def test_a_stall_is_not_repaid_as_a_burst_of_steps():
    """Pace at 10 steps/s, stall once for 1.5 s, and check that the steps after the
    stall are still spaced out instead of running back to back."""
    dt = CFG.dt
    sim = live.Simulation(env=NaigosEnv(CFG), policy=None, georef=GeoRef(**NOTES["georef"]),
                          speed=dt * 10.0)           # 0.1 s per step
    stamps: list[float] = []
    n = {"i": 0}

    def fake_step(state, obs, key):
        n["i"] += 1
        stamps.append(time.perf_counter())
        if n["i"] == 3:
            time.sleep(1.5)                           # the stall
        info = {"agent_done": np.zeros(CFG.n_blue, dtype=bool)}
        z = np.zeros(CFG.n_blue)
        terms = type("T", (), dict(shotdown=z, terrain_violation=z, bounds_violation=z,
                                   out_of_fuel=z, arrived=z, exposure=z, diverted=z))()
        return state, obs, terms, info, np.ones(CFG.n_blue, dtype=bool), key

    def fake_publish(feasible, exposure, retasked=None):
        if n["i"] >= 9:
            sim.stop()

    sim._step = fake_step
    sim._derive_events = lambda *a: None
    sim._publish = fake_publish
    sim.run()

    gaps = np.diff(stamps)
    after = gaps[3:]                                  # the steps following the stalled one
    assert len(after) >= 4
    # Without the cap the debt (~1 s) is repaid with near-zero gaps.
    assert after.min() > 0.05, f"steps ran back to back after a stall: {np.round(after, 3)}"
