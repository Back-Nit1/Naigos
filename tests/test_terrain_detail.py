from types import SimpleNamespace

import numpy as np
import pytest

from naigos.demo import terrain_detail


def test_detail_grid_uses_viewer_bounds_and_row_order(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    path = tmp_path / "detail.tif"
    # The east quarter is outside the source raster. The southern half is lower.
    with rasterio.open(path, "w", driver="GTiff", width=6, height=8, count=1,
                       dtype="int16", crs="EPSG:4326",
                       transform=rasterio.transform.from_bounds(0, 0, 0.75, 1, 6, 8)) as dst:
        dst.write(np.repeat([[300], [100]], 4, axis=0).repeat(6, axis=1).astype("int16"), 1)

    payload = terrain_detail.render_grid(path, {"west": 0, "south": 0, "east": 1, "north": 1})
    side = terrain_detail.SIDE
    assert len(payload) == 2 * side * side
    grid = np.frombuffer(payload, dtype="<i2").reshape(side, side)
    assert grid[side // 4, side // 4] == 100
    assert grid[3 * side // 4, side // 4] == 300
    assert grid[side // 2, -1] == terrain_detail.MISSING


def test_live_detail_route_builds_once_on_demand(monkeypatch, tmp_path):
    from naigos.demo.live import make_handler

    path = tmp_path / "detail.tif"
    bounds = {"west": 0, "south": 0, "east": 1, "north": 1}
    builds = []

    def render_grid(source, view_bounds):
        builds.append((source, view_bounds))
        return b"detail"

    monkeypatch.setattr(terrain_detail, "source_for", lambda _: path)
    monkeypatch.setattr(terrain_detail, "render_grid", render_grid)
    sim = SimpleNamespace(terrain_grid=lambda _: (b"simulation", bounds))
    handler = make_handler(sim, {"theatre": "sample"}, None)
    request = handler.__new__(handler)
    request._send = lambda body, _: body
    request.path = "/terrain"
    assert request.do_GET() == b"simulation"
    assert builds == []

    request.path = "/terrain-detail"
    assert request.do_GET() == b"detail"
    assert request.do_GET() == b"detail"
    assert builds == [(path, bounds)]
