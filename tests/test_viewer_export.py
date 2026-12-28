"""The static replay export must draw the scene the rollout actually happened in.

The failure mode this guards against is the one that already bit this repo once
(see DEVLOG, the north-south mirror at the env/data seam): the terrain still
looks like terrain, the tracks still look like tracks, and the aircraft are
silently flying over a mirrored or misaligned heightmap. So rather than checking
that a file was written, these tests re-implement the viewer's own bilinear
lookup and assert it reproduces the AGL the environment logged.

Two lookups, because there are two grids. `_enu_ground` is the recording's own
`terrain.heights` in local ENU metres -- what `demo.json` carries. `_page_ground`
is `sampleGrid` from `assets/cesium.html`, over the lat/lon grid the export
embeds at `/terrain`. The second is the one the browser actually draws, so it is
the one that has to agree with the logged AGL.

`naigos.demo.viewer` used to emit a separate three.js page that rendered the same
recordings in a bare ENU box. It is gone: the export is now `cesium.html` with
its routes inlined, so the artifact and the live globe are one renderer.
"""

from __future__ import annotations

import base64
import json
import math
import re
from pathlib import Path

import jax
import numpy as np
import pytest

from naigos.data.geodetic import GeoRef
from naigos.demo import replay, viewer
from naigos.env.config import EnvConfig
from naigos.env.flight_env import NaigosEnv
from naigos.rl.networks import Actor

CFG = EnvConfig(n_blue=3, n_threat=8, n_threat_active=6, max_steps=120)

#: A real UTM zone with the AOI origin inside it, so `GeoRef` round-trips
#: through pyproj exactly as it does for a cited theatre. Tehran's zone.
NOTES = {
    "theatre": "test_basin",
    "georef": {"utm_epsg": 32639, "origin_easting_m": 500_000.0, "origin_northing_m": 3_950_000.0},
}


@pytest.fixture(scope="module")
def demo_json(tmp_path_factory):
    env = NaigosEnv(CFG)
    _, o = env.reset(jax.random.PRNGKey(0))
    params = Actor(CFG).init(jax.random.PRNGKey(1), o.ego, o.threats, o.threat_mask,
                             o.friends, o.friend_mask)
    results = replay.run(env, params, n_worlds=4, seed=7)

    # The georef and the bounds the recording needs to be placeable at all.
    # `env_from_theatre` supplies these for a real AOI; a synthetic env has no
    # ground truth, so they are derived from the georef itself.
    georef = GeoRef(**NOTES["georef"])
    lon, lat = georef.to_wgs84(
        np.array([0.0, CFG.terrain.extent_x]), np.array([0.0, CFG.terrain.extent_y]))
    notes = dict(NOTES, geo_bounds={
        "west": float(lon[0]), "east": float(lon[1]),
        "south": float(lat[0]), "north": float(lat[1]),
    })

    out = tmp_path_factory.mktemp("demo") / "demo.json"
    replay.to_json(results, CFG, out, env=env, notes=notes)
    return out


@pytest.fixture(scope="module")
def exported(demo_json, tmp_path_factory):
    return viewer.build(demo_json, tmp_path_factory.mktemp("html") / "demo.html")


def _embedded(html_path: Path) -> dict:
    """Pull the EMBED blob back out of the artifact, the way the page sees it."""
    html = html_path.read_text()
    m = re.search(r"^const EMBED = (\{.*\});$", html, re.M)
    assert m, "the EMBED substitution point was not filled in"
    return json.loads(m.group(1))


def _enu_ground(T, x_m, y_m):
    """The recording's own heightmap, in local ENU metres."""
    cell = T["cell_m"]
    nx, ny, h = T["nx"], T["ny"], T["heights"]
    fx = min(max(x_m / cell, 0.0), nx - 1)
    fy = min(max(y_m / cell, 0.0), ny - 1)
    x0, y0 = int(math.floor(fx)), int(math.floor(fy))
    x1, y1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1)
    tx, ty = fx - x0, fy - y0
    a, b = h[y0 * nx + x0], h[y0 * nx + x1]
    c, d = h[y1 * nx + x0], h[y1 * nx + x1]
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty


def _page_ground(meta, heights, lon_deg, lat_deg):
    """Byte-for-byte the `sampleGrid` in assets/cesium.html, inside the AOI."""
    d_lon = meta["east"] - meta["west"]
    d_lat = meta["north"] - meta["south"]
    u = (lon_deg - meta["west"]) / d_lon
    v = (lat_deg - meta["south"]) / d_lat
    cu, cv = min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)
    fx, fy = cu * (meta["nx"] - 1), cv * (meta["ny"] - 1)
    x0, y0 = int(math.floor(fx)), int(math.floor(fy))
    x1, y1 = min(x0 + 1, meta["nx"] - 1), min(y0 + 1, meta["ny"] - 1)
    tx, ty = fx - x0, fy - y0
    a, b = heights[y0 * meta["nx"] + x0], heights[y0 * meta["nx"] + x1]
    c, d = heights[y1 * meta["nx"] + x0], heights[y1 * meta["nx"] + x1]
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty


# --- the recording ----------------------------------------------------------------------


def test_viewer_terrain_lookup_reproduces_the_logged_agl(demo_json):
    """THE orientation test. If the heightmap were flipped or transposed on the
    way out, this is where it shows up -- everything else would still look
    plausible. The mirrored control proves the bound is not vacuous."""
    d = json.loads(demo_json.read_text())
    T = d["terrain"]
    w = d["worlds"]["trained"]

    def worst(terrain):
        out = 0.0
        for f in range(0, len(w["pos"]), 3):
            for b in range(d["n_blue"]):
                if w["alive"][f][b]:
                    x, y, z = w["pos"][f][b]
                    out = max(out, abs((z - _enu_ground(terrain, x, y)) - w["agl"][f][b]))
        return out

    # the export rounds positions and heights to 0.1 m
    assert worst(T) < 1.0, f"viewer terrain disagrees with the env by up to {worst(T):.2f} m"
    h = np.asarray(T["heights"]).reshape(T["ny"], T["nx"])
    mirrored = dict(T, heights=np.flipud(h).reshape(-1).tolist())
    assert worst(mirrored) > 10.0, "a mirrored heightmap should be obvious"


def test_tracks_stop_where_lost_and_frames_are_spaced_at_the_env_clock(demo_json):
    """The replay must not draw an aircraft that is gone."""
    d = json.loads(demo_json.read_text())
    assert len(d["worlds"]["trained"]["pos"]) == math.ceil(CFG.max_steps / 2)  # default stride 2
    assert d["dt_s"] == pytest.approx(CFG.dt * 2)
    for name, w in d["worlds"].items():
        alive = np.asarray(w["alive"])
        for b in range(d["n_blue"]):
            col = alive[:, b]
            if col.all():
                continue
            first_dead = int(np.argmin(col))
            assert not col[first_dead:].any(), f"{name}: aircraft {b} came back from the dead"


# --- the artifact -----------------------------------------------------------------------


def test_the_export_is_the_cesium_page_with_nothing_left_to_fetch(exported):
    html = exported.read_text()
    assert "/*__EMBED__*/null" not in html, "the data placeholder was not substituted"
    # Exactly one external script, the same pinned CesiumJS build the live server serves.
    srcs = re.findall(r'<script[^>]*src="([^"]+)"', html)
    assert len(srcs) == 1 and "cesium.com/downloads/cesiumjs" in srcs[0]
    assert "three.min.js" not in html
    assert "http://" not in html.replace('xmlns="http://www.w3.org/2000/svg"', "")
    # keyed by route: the artifact and a served session hand the renderer the same shapes
    embed = _embedded(exported)
    assert set(embed) == {"/scene", "/frames", "/terrain"}
    assert embed["/scene"]["mode"] == "replay"
    assert embed["/scene"]["n_blue"] == CFG.n_blue
    assert embed["/frames"]["policies"]
    # models travel inline; there is no live route to fetch them from
    for m in embed["/scene"]["models"]["models"].values():
        assert m["uri"].startswith("data:")
    assert '"uri": "/models/' not in html and '"uri":"/models/' not in html


def test_the_embedded_terrain_reproduces_the_logged_agl(exported):
    """The end-to-end orientation check: the lat/lon grid the BROWSER samples,
    against the AGL the env logged. The ENU test above checks the recording; this
    checks the resample, the georef and the page's own lookup together."""
    embed = _embedded(exported)
    meta = embed["/scene"]["terrain"]
    heights = np.frombuffer(base64.b64decode(embed["/terrain"]), dtype="<i2")
    assert heights.size == meta["nx"] * meta["ny"]
    frames = embed["/frames"]["frames"]["trained"]

    def mean_error(grid):
        errs = [abs((a["alt"] - _page_ground(meta, grid, a["lon"], a["lat"])) - a["agl"])
                for f in range(0, len(frames), 3) for a in frames[f] if a["alive"]]
        assert errs, "no live aircraft to check"
        return np.mean(errs)

    # The served grid is a 512x512 resample of the env grid rounded to the metre,
    # so agreement is close but not exact; the mirrored control gives the bound meaning.
    assert mean_error(heights) < 25.0, f"mean AGL disagreement {mean_error(heights):.1f} m"
    flipped = np.flipud(heights.reshape(meta["ny"], meta["nx"])).reshape(-1)
    assert mean_error(flipped) > 100.0, "a mirrored grid should be obvious"


def test_the_scene_describes_the_recordings_threats_not_a_live_envs(exported, demo_json):
    """A recording's envelopes must come from the recording. The served replay
    mode used to patch terrain over the LIVE env's scene, so the domes drawn were
    whichever sites the running simulation happened to hold."""
    embed = _embedded(exported)
    d = json.loads(demo_json.read_text())
    threats = embed["/scene"]["threats"]
    assert len(threats) == len(d["threats"])
    for i, (t, rec) in enumerate(zip(threats, d["threats"])):
        assert t["i"] == i
        assert t["label"] == rec["label"]
        assert t["lethal_m"] == rec["lethal_m"]
        assert t["active"] == rec["active"]

    # ...and they are placed at the positions the recording logged, not at a
    # live env's. Checked by round-tripping one back through the georef.
    georef = GeoRef(**d["georef"])
    tp = np.asarray(d["worlds"]["trained"]["threat_pos"])[0]
    lon, lat = georef.to_wgs84(tp[:, 0], tp[:, 1])
    for i, t in enumerate(threats):
        assert t["lon"] == pytest.approx(float(lon[i]), abs=1e-5)
        assert t["lat"] == pytest.approx(float(lat[i]), abs=1e-5)


def test_the_artifact_carries_no_credential(exported):
    """It gets committed. The export resolves its visual config with no token and
    no key, which lands on keyless OSM over the simulation's own DEM."""
    html = exported.read_text()
    embed = _embedded(exported)
    assert "const ION_TOKEN = null;" in html
    assert "const GOOGLE_API_KEY = null;" in html
    assert not re.search(r"eyJ[A-Za-z0-9_-]{20,}\.", html), "a JWT-shaped token is in the artifact"
    assert not re.search(r"AIza[0-9A-Za-z_-]{35}", html)
    # ...and it is still the evidence-grade posture.
    visual = re.search(r"^const VISUAL = (\{.*\});$", html, re.M)
    assert visual and json.loads(visual.group(1))["evidence_grade"] is True
    assert embed["/scene"]["terrain"]["grid"]
