"""Replay is on Cesium's clock, and the clock must not invent anything.

Handing a recording to `viewer.clock` buys play, scrub, rate control and camera
tracking for free. It also buys, by default, a Lagrange fit through the logged
states -- a smooth trajectory the simulation never produced, drawn at the same
fidelity as the ones it did.

So three properties are pinned here, and they are the difference between a
replay and an animation:

  * one sample per logged frame, at the simulation timestep;
  * LINEAR interpolation at degree 1, and no other algorithm anywhere;
  * availability that ends where the track ends, so a lost aircraft stops being
    drawn rather than holding its last position for the rest of the timeline.

Static assertions over the page text, in the style of
`tests/test_visual_renderer.py`: they must pass with no browser, no credential
and no network, which is exactly the condition under which a viewer quietly
starts drawing more than it logged. The Python half checks the data those rules
are applied to -- that `alive` really is a prefix, so "where the track ends" is
a well-defined instant.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PAGE = (REPO / "naigos" / "demo" / "assets" / "cesium.html").read_text()

#: The replay machinery, isolated. Several assertions below are about what this
#: block does *not* contain, which only means anything if it is really the whole
#: of it.
BLOCK = PAGE[PAGE.index("  if (REPLAY) {"):PAGE.index("  const es = new EventSource(")]


# --- the samples are the logged states --------------------------------------------------


def test_replay_samples_are_the_logged_states_linearly_joined():
    """One sample per logged frame at the recording's own dt from a fixed epoch,
    joined linearly: Cesium's default Lagrange fit would invent trajectory."""
    assert "new Cesium.SampledPositionProperty()" in BLOCK
    assert "craft[b].position = sp;" in BLOCK
    assert "const dt = rp.dt_s;" in BLOCK
    assert "Cesium.JulianDate.addSeconds(EPOCH, f * dt, new Cesium.JulianDate())" in BLOCK
    assert "for (let f = 0; f < nFrames; f++) {" in BLOCK
    assert "sp.addSample(timeAt(f), c3(a.lon, a.lat, a.alt));" in BLOCK
    assert 'Cesium.JulianDate.fromIso8601("2000-01-01T00:00:00Z")' in BLOCK
    assert "Date.now()" not in BLOCK and "new Date(" not in BLOCK
    opts = BLOCK[BLOCK.index("sp.setInterpolationOptions({"):BLOCK.index("let last = -1;")]
    assert "interpolationDegree: 1," in opts
    assert "interpolationAlgorithm: Cesium.LinearApproximation," in opts
    assert BLOCK.index("sp.setInterpolationOptions({") < BLOCK.index("sp.addSample(")
    for algorithm in ("LagrangePolynomialApproximation", "HermitePolynomialApproximation"):
        assert algorithm not in PAGE, f"{algorithm} would smooth the logged states"
    # the drawn track samples the same property, never shows the future, and is
    # rebuilt when the relief multiplier changes
    assert "craft[b].path.resolution = dt;" in BLOCK and "leadTime: 0" in PAGE
    assert "if (rebuildTracks) rebuildTracks();" in PAGE and "rebuildTracks = buildTracks;" in BLOCK


def test_availability_ends_where_the_track_ends():
    """Without it Cesium holds the last sample, and a shot-down aircraft sits over
    the map as though it were still flying."""
    assert "if (!a.alive) break;" in BLOCK
    avail = BLOCK[BLOCK.index("craft[b].availability"):BLOCK.index("craft[b].show = true;")]
    assert "new Cesium.TimeInterval({ start: EPOCH, stop: timeAt(last) })" in avail
    # no live frames at all -> an EMPTY collection, not a zero-length interval
    assert "last < 0" in avail and "new Cesium.TimeIntervalCollection()" in avail
    # the live per-frame writer stands down in replay
    guard = PAGE[PAGE.index("      if (!isReplay) {"):PAGE.index("      const lockTier =")]
    assert "c.position = new Cesium.CallbackPositionProperty(" in guard
    assert "c.show = a.alive;" in guard


# --- linear, and only linear ------------------------------------------------------------


def test_interpolation_is_linear_at_degree_one():
    """Cesium's default for three or more samples is a Lagrange fit. Between two
    logged states the simulation makes no claim at all, so a straight segment is
    the only thing the data supports; a curve would be invented detail rendered
    at the same fidelity as the measurements."""
    opts = BLOCK[BLOCK.index("sp.setInterpolationOptions({"):
                 BLOCK.index("let last = -1;")]
    assert "interpolationDegree: 1," in opts
    assert "interpolationAlgorithm: Cesium.LinearApproximation," in opts


# --- the widgets, and only where they make sense ----------------------------------------


def test_the_clock_camera_and_hud_follow_the_recording_only_in_replay():
    assert "animation: REPLAY, timeline: REPLAY, shouldAnimate: REPLAY," in PAGE
    assert 'const REPLAY = scene.mode === "replay";' in PAGE
    for setting in ("viewer.clock.startTime", "viewer.clock.stopTime",
                    "viewer.clock.currentTime", "viewer.clock.clockRange",
                    "viewer.clock.clockStep", "viewer.clock.multiplier", "viewer.timeline.zoomTo("):
        assert setting in BLOCK, f"{setting} left at the library default"
    stream = PAGE[PAGE.index("  const es = new EventSource("):]
    assert "viewer.clock" not in stream and "JulianDate" not in stream
    for gone in ('id="rp-play"', 'id="rp-scrub"', "setInterval("):
        assert gone not in PAGE, f"{gone} duplicates a clock widget"
    assert 'id="rp-policies"' in PAGE
    # the HUD numbers come from the nearest logged frame, never interpolated
    assert "const frameAt = t => Math.min(nFrames - 1, Math.max(0," in BLOCK
    assert "Cesium.JulianDate.secondsDifference(t, EPOCH) / dt))" in BLOCK
    assert "viewer.clock.onTick.addEventListener(c => render(frameAt(c.currentTime)));" in BLOCK
    # the camera tracks the interpolated entity, not the per-frame position
    pick = PAGE[PAGE.index("  function availableAircraft(time)"):PAGE.index("  const aircraftList =")]
    assert "selected.isAvailable(time)" in pick and "c.isAvailable(time)" in pick
    mode = PAGE[PAGE.index("  function setCameraMode(mode)"):PAGE.index('  document.getElementById("t-follow").onclick')]
    assert "viewer.trackedEntity = follow && !SAFE_FOLLOW" in mode
    assert "? availableAircraft(viewer.clock.currentTime) : undefined;" in mode
    button = PAGE[PAGE.index('document.getElementById("t-follow").onclick'):]
    assert "setCameraMode(" in button[:button.index("};")]


# --- the hud, and the camera ------------------------------------------------------------


def test_the_hud_reads_the_nearest_logged_frame():
    """Positions on screen are interpolated between samples; the numbers beside
    them are not, because there is no such thing as an interpolated shootdown."""
    assert "const frameAt = t => Math.min(nFrames - 1, Math.max(0," in BLOCK
    assert "Cesium.JulianDate.secondsDifference(t, EPOCH) / dt))" in BLOCK
    assert "viewer.clock.onTick.addEventListener(c => render(frameAt(c.currentTime)));" in BLOCK


# --- the data the rules are applied to --------------------------------------------------


@pytest.fixture(scope="module")
def recording():
    p = REPO / "runs" / "demo" / "demo.json"
    if not p.exists():
        pytest.skip("no recorded rollout; run naigos.demo.replay")
    return json.loads(p.read_text())


def test_the_export_puts_the_timestep_where_the_page_reads_it(recording):
    """The page reads `rp.dt_s` off `/frames` and spaces every sample by it. If
    the export stopped setting it, the samples would pile up at one instant."""
    from naigos.data.geodetic import GeoRef
    from naigos.demo.live import replay_payload

    src = REPO / "runs" / "demo" / "demo.json"
    rp = replay_payload(src, GeoRef(**recording["georef"]), aoi=recording["theatre"])
    assert rp["dt_s"] == pytest.approx(recording["dt_s"])
    assert rp["dt_s"] > 0
    for name in rp["policies"]:
        assert len(rp["frames"][name]) == len(recording["worlds"][name]["pos"])
