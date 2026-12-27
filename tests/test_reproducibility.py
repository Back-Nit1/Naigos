"""Reproducibility guarantees: pinned Open-Meteo date window & terrain sha256 verification."""

from __future__ import annotations

import datetime
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from naigos.data import enu, terrain, theatre
from naigos.pipeline import egress
from naigos.research import allowlist, cache
from naigos.research.aoi import get_aoi
from naigos.research.roots import research_roots
from naigos.research.sources import atmosphere

REPO = Path(__file__).resolve().parents[1]
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# --- 1. Open-Meteo pinned date window -----------------------------------------------------


def test_open_meteo_request_uses_pinned_historical_window_without_relative_days():
    aoi = get_aoi("owens_valley")
    url, params = atmosphere.profile_request(aoi)

    assert url == atmosphere.HISTORICAL_FORECAST_URL
    assert "historical-forecast-api.open-meteo.com" in url
    assert params["start_date"] == atmosphere.PINNED_START_DATE
    assert params["end_date"] == atmosphere.PINNED_END_DATE
    assert params["timezone"] == "GMT"
    assert "past_days" not in params
    assert "forecast_days" not in params


def test_open_meteo_request_is_independent_of_wall_clock_date(monkeypatch):
    """Changing the current calendar date must not change the Open-Meteo request."""

    class FutureDate(datetime.date):
        @classmethod
        def today(cls):
            return cls(2031, 4, 15)

    class PastDate(datetime.date):
        @classmethod
        def today(cls):
            return cls(2024, 1, 2)

    aoi = get_aoi("tehran_basin")
    monkeypatch.setattr(atmosphere, "date", PastDate)
    req_past = atmosphere.profile_request(aoi)

    monkeypatch.setattr(atmosphere, "date", FutureDate)
    req_future = atmosphere.profile_request(aoi)

    assert req_past == req_future
    assert req_future[1]["start_date"] == atmosphere.PINNED_START_DATE
    assert req_future[1]["end_date"] == atmosphere.PINNED_END_DATE


def test_open_meteo_historical_host_is_allowlisted_and_permitted_by_egress():
    src = allowlist.check_url(atmosphere.HISTORICAL_FORECAST_URL, "open_meteo")
    assert src.key == "open_meteo"
    assert "historical-forecast-api.open-meteo.com" in egress.allowlisted_hosts()


@pytest.mark.parametrize(
    "start_date,end_date",
    [
        ("2026-09-09", "2026-09-08"),  # inverted range
        ("not-a-date", "2026-09-08"),
        ("2026-09-06", "2026-13-45"),
    ],
)
def test_open_meteo_profile_request_rejects_invalid_dates(start_date, end_date):
    aoi = get_aoi("owens_valley")
    with pytest.raises(ValueError):
        atmosphere.profile_request(aoi, start_date=start_date, end_date=end_date)


def test_fetch_profile_sends_pinned_dates_and_separates_custom_window_cache(tmp_path, monkeypatch):
    import requests

    seen: list[tuple[str, dict]] = []

    class FakeResp:
        status_code = 200
        content = b'{"hourly": {"time": ["2026-09-06T00:00"]}}'

        def __init__(self, url: str):
            self.url = url

        def raise_for_status(self):
            return None

    def fake_get(url, params=None, **kwargs):
        seen.append((url, dict(params or {})))
        return FakeResp(url)

    monkeypatch.setattr(requests, "get", fake_get)
    aoi = get_aoi("owens_valley")

    with research_roots(cache_dir=tmp_path):
        art_default = atmosphere.fetch_profile(aoi)
        assert art_default.key == f"open_meteo/profile/{aoi.name}/{aoi.fingerprint}"
        assert len(seen) == 1
        assert seen[0][0] == atmosphere.HISTORICAL_FORECAST_URL
        assert seen[0][1]["start_date"] == atmosphere.PINNED_START_DATE
        assert seen[0][1]["end_date"] == atmosphere.PINNED_END_DATE
        assert "past_days" not in seen[0][1]
        assert "forecast_days" not in seen[0][1]

        # Re-fetching the default window hits the cache with zero network calls.
        art_cached = atmosphere.fetch_profile(aoi)
        assert art_cached.sha256 == art_default.sha256
        assert len(seen) == 1

        # An explicit non-default date override uses its own cache key and path.
        art_custom = atmosphere.fetch_profile(aoi, start_date="2026-09-01", end_date="2026-09-03")
        assert len(seen) == 2
        assert seen[1][1]["start_date"] == "2026-09-01"
        assert seen[1][1]["end_date"] == "2026-09-03"
        assert art_custom.key != art_default.key
        assert art_custom.path != art_default.path

        # An entry under the default key that was fetched for another window is replaced.
        cache.record(art_default.key, "open_meteo", f"{atmosphere.FORECAST_URL}?past_days=2",
                     art_default.path, FakeResp.content)
        atmosphere.fetch_profile(aoi)
        assert len(seen) == 3
        assert seen[2][1]["start_date"] == atmosphere.PINNED_START_DATE


# --- 2. Terrain file sha256 verification on load ------------------------------------------


def _sample_grid() -> terrain.TerrainGrid:
    z = np.arange(16, dtype=np.float32).reshape(4, 4) * 10.0 + 100.0
    return terrain.TerrainGrid(z=z, origin_x=500_000.0, origin_y=4_000_000.0, pixel_m=30.0, crs="EPSG:32611")


def test_terrain_grid_from_npz_verifies_matching_and_mismatched_sha256(tmp_path):
    npz_path = _sample_grid().to_npz(tmp_path / "dem.npz")
    expected_sha = terrain.sha256_file(npz_path)

    # Matching hash loads cleanly.
    loaded = terrain.TerrainGrid.from_npz(npz_path, expected_sha256=expected_sha)
    assert loaded.shape == (4, 4)
    assert loaded.pixel_m == 30.0

    # Direct load without expected_sha256 remains supported for synthetic paths.
    loaded_direct = terrain.TerrainGrid.from_npz(npz_path)
    assert np.array_equal(loaded_direct.z, loaded.z)

    # Wrong expected hash raises a clear ValueError naming path, expected, and actual.
    wrong_sha = "0" * 64
    with pytest.raises(ValueError) as exc_info:
        terrain.TerrainGrid.from_npz(npz_path, expected_sha256=wrong_sha)
    msg = str(exc_info.value)
    assert str(npz_path) in msg
    assert wrong_sha in msg
    assert expected_sha in msg

    # Tampering with bytes on disk is caught against the original hash.
    raw = bytearray(npz_path.read_bytes())
    raw[-1] ^= 0xFF
    npz_path.write_bytes(bytes(raw))
    tampered_sha = terrain.sha256_file(npz_path)
    assert tampered_sha != expected_sha
    with pytest.raises(ValueError) as exc_info:
        terrain.TerrainGrid.from_npz(npz_path, expected_sha256=expected_sha)
    msg = str(exc_info.value)
    assert str(npz_path) in msg
    assert expected_sha in msg
    assert tampered_sha in msg


def test_terrain_grid_from_geotiff_verifies_sha256(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    tif_path = tmp_path / "dem.tif"
    z = np.arange(16, dtype=np.float32).reshape(4, 4) + 50.0
    with rasterio.open(
        tif_path, "w", driver="GTiff", height=4, width=4, count=1,
        dtype="float32", crs="EPSG:32611", transform=from_origin(500_000.0, 4_000_000.0, 30.0, 30.0),
    ) as dst:
        dst.write(z, 1)

    expected_sha = terrain.sha256_file(tif_path)
    grid = terrain.TerrainGrid.from_geotiff(tif_path, expected_sha256=expected_sha)
    assert grid.shape == (4, 4)

    with pytest.raises(ValueError, match="sha256 mismatch"):
        terrain.TerrainGrid.from_geotiff(tif_path, expected_sha256="f" * 64)


def test_theatre_and_enu_reject_tampered_terrain_npz_against_component_sha256(tmp_path):
    cache_root = tmp_path / "cache"
    comp_root = tmp_path / "components"
    rel = "terrain/synth_dem.npz"
    npz_path = _sample_grid().to_npz(cache_root / rel)
    good_sha = terrain.sha256_file(npz_path)

    comp_root.mkdir(parents=True)
    (comp_root / "data.terrain_dem.json").write_text(json.dumps({
        "cached_artifacts": [{"path": rel, "sha256": good_sha}],
    }))

    with research_roots(cache_dir=cache_root, components_dir=comp_root):
        assert theatre._dem_path() == npz_path
        grid_enu = enu.real_terrain(nx=2, ny=2, cell_m=30.0)
        assert grid_enu.heightmap.shape == (2, 2)

        # Corrupt one byte of the cached DEM.
        raw = bytearray(npz_path.read_bytes())
        raw[len(raw) // 2] ^= 0x01
        npz_path.write_bytes(bytes(raw))
        bad_sha = terrain.sha256_file(npz_path)

        with pytest.raises(ValueError) as exc_dem:
            theatre._dem_path()
        assert good_sha in str(exc_dem.value) and bad_sha in str(exc_dem.value)

        with pytest.raises(ValueError) as exc_enu:
            enu.real_terrain(nx=2, ny=2, cell_m=30.0)
        assert good_sha in str(exc_enu.value) and bad_sha in str(exc_enu.value)


def test_load_theatre_rejects_tampered_dem_in_offline_theatre(tmp_path):
    from _theatre_fixtures import offline_theatre

    with offline_theatre("tehran_basin") as cache_root:
        loaded = theatre.load_theatre("tehran_basin")
        assert loaded.name == "tehran_basin"

        dem_file = next((cache_root / "terrain").glob("*.npz"))
        orig_sha = terrain.sha256_file(dem_file)
        raw = bytearray(dem_file.read_bytes())
        raw[0] ^= 0xAA
        dem_file.write_bytes(bytes(raw))
        new_sha = terrain.sha256_file(dem_file)

        with pytest.raises(ValueError) as exc_info:
            theatre.load_theatre("tehran_basin")
        msg = str(exc_info.value)
        assert "sha256 mismatch" in msg
        assert orig_sha in msg
        assert new_sha in msg


def test_all_shipped_terrain_specs_record_valid_npz_sha256():
    spec_paths = [REPO / "components" / "data.terrain_dem.json"]
    spec_paths.extend(sorted((REPO / "components" / "aoi").glob("*/data.terrain_dem.json")))
    assert len(spec_paths) >= 2
    for path in spec_paths:
        doc = json.loads(path.read_text())
        npz = [a for a in doc["cached_artifacts"] if a["path"].endswith(".npz")]
        assert npz, f"{path} has no .npz artifact"
        assert SHA256_RE.match(npz[0].get("sha256", "")), f"{path} missing valid 64-hex sha256"


@pytest.mark.parametrize("aoi_name", ["owens_valley", "tehran_basin"])
def test_real_cached_theatre_terrain_loads_with_sha256_verification(aoi_name):
    comp_path = REPO / "components" / "aoi" / aoi_name / "data.terrain_dem.json"
    comp = json.loads(comp_path.read_text())
    npz = next(a for a in comp["cached_artifacts"] if a["path"].endswith(".npz"))
    dem_path = cache.cache_dir() / npz["path"]
    if not dem_path.exists():
        pytest.skip(f"real DEM cache for {aoi_name} not populated at {dem_path}")

    th = theatre.load_theatre(aoi_name)
    assert th.name == aoi_name
    assert th.terrain.shape[0] > 100 and th.terrain.shape[1] > 100
    assert terrain.sha256_file(dem_path) == npz["sha256"]
