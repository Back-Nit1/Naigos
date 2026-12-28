"""nyc_harbor and los_angeles_basin: what is particular to each US urban theatre.

Offline, from the committed snapshot, fixtures and obstacle artifact; nothing here reads the
network or the research cache. The contract every urban_physics theatre shares lives in
tests/test_theatre_urban_physics.py; this file holds each city's documented numbers and the
simulation checks (environment, procedural threats, generic hazards, the zero-shot checkpoint).
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _theatre_fixtures import offline_theatre, viewer_sampler

from naigos.data import urban_obstacles as uo
from naigos.demo import cities, presentation, scenario
from naigos.research import cache
from naigos.research.aoi import get_aoi

REPO = Path(__file__).resolve().parents[1]

# Documented values; (lo, hi) pairs are open intervals.
EXPECTED = {
    "nyc_harbor": dict(
        bbox=(-74.4, 40.48, -73.85, 40.92), ew_km=(44.0, 49.0), ns_km=(46.0, 51.0),
        fingerprint="997eeb1b1c", utm=32618,
        min_m=(-10.0, 5.0), max_m=(120.0, 290.0),
        points=[((-74.04, 40.66), (-6.0, 6.0))], weather_tol_m=25.0,
        tallest_m=(500.0, 560.0), median_height_m=(8.0, 40.0), median_ground_m=(-1.0, 40.0),
        presets={"urban_overview", "coastal_corridor", "street_canyon"}, atmosphere="cool_atlantic_coast",
    ),
    "los_angeles_basin": dict(
        bbox=(-118.62, 33.8, -118.0, 34.3), ew_km=(55.0, 59.0), ns_km=(53.0, 57.0),
        fingerprint="89ce98e489", utm=32611,
        min_m=(-5.0, 5.0), max_m=(1500.0, 2000.0),
        points=[((-118.2437, 34.0522), (60.0, 120.0)), ((-118.06, 34.22), (700.0, 1900.0))], weather_tol_m=60.0,
        tallest_m=(280.0, 340.0), median_height_m=(4.0, 20.0), median_ground_m=(60.0, 130.0),
        presets={"urban_overview", "valley_overview", "street_canyon"}, atmosphere="warm_coastal_basin",
    ),
}
AOIS_UNDER_TEST = sorted(EXPECTED)


def comp(aoi: str, cid: str) -> dict:
    return json.loads((REPO / "components" / "aoi" / aoi / f"{cid}.json").read_text())


def between(value, bounds) -> bool:
    return bounds[0] < float(value) < bounds[1]


# --- the AOI, its georeference and its obstacle surface ------------------------------------------


@pytest.mark.parametrize("aoi", AOIS_UNDER_TEST)
def test_documented_bounds_georeference_and_obstacle_scale(aoi):
    from naigos.data.geodetic import GeoRef

    x = EXPECTED[aoi]
    a = get_aoi(aoi)
    assert a.bbox == x["bbox"]
    ew, ns = a.span_km()
    assert between(ew, x["ew_km"]) and between(ns, x["ns_km"])
    assert a.country == "US" and a.dem_source == "usgs_3dep" and a.exclude_military_airfields
    env = comp(aoi, "env.aoi")["parameters"]
    assert env["fingerprint"] == a.fingerprint == x["fingerprint"] and env["bbox_wgs84"] == list(a.bbox)
    assert env["utm_epsg"] == x["utm"]
    assert env["urban_physics"] == {"bounds_wgs84": list(a.urban_physics.bounds), "cell_m": 10.0}

    # the physics and visual urban boxes are separate and nested
    pw, ps, pe, pn = a.urban_physics.bounds
    vw, vs, ve, vn = cities.get_city(aoi).urban_bounds
    assert a.west < vw < ve < a.east and a.south < vs < vn < a.north
    assert vw <= pw < pe <= ve and vs <= ps < pn <= vn, "the physics box sits inside the visual box"
    assert (vn - vs) * (ve - vw) > (pn - ps) * (pe - pw), "the two boxes are documented separately"

    # the DEM lands where it should, and a wrong UTM zone would be caught
    s = viewer_sampler(aoi)
    m = s.m
    assert abs(m["west"] - a.west) < 0.02 and abs(m["east"] - a.east) < 0.02
    assert between(m["min_m"], x["min_m"]) and between(m["max_m"], x["max_m"])
    for (lon, lat), bounds in x["points"]:
        assert between(s(lon, lat), bounds), (lon, lat)
    site = comp(aoi, "data.atmosphere")["evidence"]["site"]
    assert abs(s(site["lon"], site["lat"]) - site["model_elevation_m"]) < x["weather_tol_m"]
    g = GeoRef(**m["georef"])
    bad = GeoRef(**{**m["georef"], "utm_epsg": m["georef"]["utm_epsg"] + 1})
    assert g.utm_epsg == x["utm"]
    assert abs(float(g.to_wgs84(0.0, 0.0)[0]) - float(bad.to_wgs84(0.0, 0.0)[0])) > 1.0

    # the obstacle surface has the expected physical scale
    grid = uo.load_urban_obstacles(
        REPO / "tests" / "fixtures" / "urban_physics_root" / comp(aoi, "data.urban_obstacles")["parameters"]["artifact_dir"])
    h = grid.height_agl_m[grid.building == 1]
    assert between(h.max(), x["tallest_m"]), "the tallest cell is a plausible tower, not noise"
    assert between(np.median(h), x["median_height_m"])
    assert between(np.median(grid.ground_amsl_m[grid.coverage == 1]), x["median_ground_m"])


# --- offline rebuild --------------------------------------------------------------------------


@pytest.mark.parametrize("aoi", AOIS_UNDER_TEST)
def test_a_second_research_run_uses_the_cache(aoi, tmp_path, monkeypatch):
    """Every network entry point the urban builder has returns the cached artifact, never fetches."""
    import requests

    from naigos.research.roots import research_roots
    from naigos.research.sources import terrain, urban_physics as up

    a = get_aoi(aoi)

    def no_network(*args, **kw):
        raise AssertionError("a cached rerun made a network call")

    monkeypatch.setattr(requests, "get", no_network)
    monkeypatch.setattr(requests, "head", no_network)
    monkeypatch.setattr(terrain, "BUILDERS", {k: (no_network, u, lbl) for k, (_, u, lbl) in terrain.BUILDERS.items()})
    with research_roots(cache_dir=tmp_path):
        gs = up.GridSpec(EXPECTED[aoi]["utm"], (0.0, 0.0), 0.0, 0.0, 10.0, 4, 4)
        seeded = {
            f"urban_ground/{aoi}/{a.fingerprint}/10m": ("usgs_3dep", "urban_src/g.tif"),
            f"urban_lidar_rasters/{aoi}/{a.fingerprint}/10m": ("usgs_3dep_lidar", "urban_src/l.npz"),
            f"lidar/{up.LIDAR[aoi]['collection']}/ept": ("usgs_3dep_lidar", "lidar/ept.json"),
            f"dem/{aoi}/30m/{a.fingerprint}": ("usgs_3dep", "terrain/x.tif"),
            f"open_meteo/profile/{aoi}/{a.fingerprint}": ("open_meteo", "atmosphere/x.json"),
        }
        for key, (src, rel) in seeded.items():
            body = b'{"hourly": {"time": []}}' if rel.endswith(".json") else b"cached"
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_bytes(body)
            cache.record(key, src, "https://example.invalid", rel, body)
        assert up.fetch_ground(a, gs).path == "urban_src/g.tif"
        assert up.fetch_lidar(a, gs).path == "urban_src/l.npz"
        from naigos.research.sources import atmosphere

        assert terrain.fetch_dem(a).path == "terrain/x.tif"
        assert atmosphere.fetch_profile(a).path == "atmosphere/x.json"


def test_the_builder_only_talks_to_allowlisted_hosts():
    from naigos.research.allowlist import check_url
    from naigos.research.sources import urban_physics as up

    for url, key in ((up.EPT_BASE + "/x", "usgs_3dep_lidar"), (up.TNM_PRODUCTS, "usgs_3dep_lidar"),
                     (up.NYC_FOOTPRINTS, "nyc_building_footprints")):
        check_url(url, key)
    with pytest.raises(Exception):
        check_url("https://example.com/ept.json", "usgs_3dep_lidar")


# --- the simulation ---------------------------------------------------------------------------


@pytest.mark.parametrize("aoi", AOIS_UNDER_TEST)
def test_the_env_is_the_normal_one_with_generic_threats_evasive_blue_and_layouts_in_the_aoi(aoi):
    from naigos.data.geodetic import GeoRef
    from naigos.env.config import BLUE_ACTION_NAMES
    from naigos.env.flight_env import NaigosEnv
    from naigos.env.theatre_bridge import env_from_theatre

    with offline_theatre(aoi):
        cfg, hmap, notes = env_from_theatre(aoi=aoi, n_blue=4, n_threat=10, cell_m=1500.0)
    assert notes["theatre"] == aoi and bool(jnp.isfinite(hmap).all())

    tehran = comp("tehran_basin", "model.detection")["parameters"]["threat_classes"]
    ours = comp(aoi, "model.detection")["parameters"]["threat_classes"]
    assert set(ours) == set(tehran)
    for k in ours:
        assert ours[k]["radar"]["design_range_km"] == tehran[k]["radar"]["design_range_km"], k
    assert cfg.action_dim == 3 and BLUE_ACTION_NAMES == ("bank_cmd", "gamma_cmd", "throttle_cmd")

    env = NaigosEnv(cfg, hmap=hmap)
    g = GeoRef(**notes["georef"])
    a = get_aoi(aoi)
    seen = []
    for seed in range(4):
        st, _ = env.reset(jax.random.PRNGKey(seed))
        seen.append(np.asarray(st.threats.pos).copy())
        for arr in (np.asarray(st.threats.pos), np.asarray(st.air.pos), np.asarray(st.objective)):
            lon, lat = g.to_wgs84(arr[:, 0], arr[:, 1])
            assert (lon > a.west).all() and (lon < a.east).all() and (lat > a.south).all() and (lat < a.north).all()
    assert not np.allclose(seen[0], seen[1]) and not np.allclose(seen[1], seen[2]), "layouts are procedural"

    st, _ = env.reset(jax.random.PRNGKey(0))
    for _ in range(3):
        st, *_ = env.step(st, jnp.zeros((cfg.n_blue, cfg.action_dim)))
    for leaf in jax.tree_util.tree_leaves(st):
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            assert bool(jnp.isfinite(leaf).all())


# --- presentation -----------------------------------------------------------------------------


@pytest.mark.parametrize("aoi", AOIS_UNDER_TEST)
def test_cameras_zones_and_scene_follow_the_city_standard(aoi):
    from naigos.demo import camera
    from naigos.rl.checkpoint import resolve_dynamic_checkpoint

    x = EXPECTED[aoi]
    c = cities.get_city(aoi)
    assert set(c.presets) == x["presets"] and c.default_preset == "urban_overview"
    s = viewer_sampler(aoi)
    for key, o in cities.city_presets(c, s).items():
        assert cities.point_in_polygon(o["camera_lon"], o["camera_lat"], c.safe_region), key
        assert cities.point_in_polygon(o["lon"], o["lat"], c.safe_region), key
        for z in c.zones("camera"):
            assert not z.contains(o["camera_lon"], o["camera_lat"]) and not z.contains(o["lon"], o["lat"])

    # the page is handed the zones to cut out and guard
    p = camera.presets(s.m, s.m, city=c, sample=s)
    assert {z["name"] for z in p["protected"]} >= {z.name for z in c.zones("render_cutout")}

    ck = scenario.checkpoint_theatre(resolve_dynamic_checkpoint("auto"))
    f = presentation.resolve(aoi, "urban-presentation", checkpoint=ck).scene_fields()
    assert f["scenario"]["label"] == "notional contested-airspace simulation"
    assert f["scenario"]["checkpoint"]["relation"] == "zero_shot"
    assert "ZERO-SHOT" in f["scenario"]["checkpoint"]["text"].upper()
    assert f["atmosphere"]["key"] == x["atmosphere"]
    with pytest.raises(presentation.PresentationError):
        presentation.resolve(aoi, "physics", ambience="conflict_ambience")


@pytest.mark.parametrize("aoi", AOIS_UNDER_TEST)
def test_the_city_layer_stays_inside_its_box_when_built(aoi):
    from naigos.demo import urban

    st = urban.load(aoi)
    if not st.available:
        pytest.skip(f"local city layer not built here; run `python -m naigos.demo.urban --aoi {aoi}`")
    p = st.payload
    w, s, e, n = cities.get_city(aoi).urban_bounds
    for ch in p["chunks"]:
        for rec in ch["b"] + ch["r"]:
            for lon, lat in urban.decode_coords(rec[1:], tuple(p["origin"])):
                assert w - 1e-4 <= lon <= e + 1e-4 and s - 1e-4 <= lat <= n + 1e-4
    assert "OpenStreetMap" in p["source"]["attribution"]
