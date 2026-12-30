"""Optional browser terrain sampled from the theatre's cached elevation raster."""

from pathlib import Path

import numpy as np

from naigos.research import cache
from naigos.research.spec import load_component

SIDE = 1024
MISSING = -32768


def source_for(theatre: str | None) -> Path | None:
    if not theatre:
        return None
    try:
        component = load_component("data.terrain_dem", theatre)
    except (OSError, ValueError):
        return None
    cache_root = cache.cache_dir()
    cache_resolved = cache_root.resolve()
    for artifact in component.get("cached_artifacts", ()):
        rel = artifact.get("path")
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or Path(rel).drive:
            continue
        path = cache_root / rel
        if not path.resolve().is_relative_to(cache_resolved):
            continue
        if path.suffix in (".tif", ".tiff") and path.is_file():
            return path
    return None


def render_grid(path: Path, bounds: dict) -> bytes:
    """Return a bounded, south-first int16 grid without expanding the source raster."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.vrt import WarpedVRT

    w, s, e, n = (bounds[key] for key in ("west", "south", "east", "north"))
    dx = (e - w) / (2 * (SIDE - 1))
    dy = (n - s) / (2 * (SIDE - 1))
    transform = from_bounds(w - dx, s - dy, e + dx, n + dy, SIDE, SIDE)
    try:
        with rasterio.Env(GDAL_CACHEMAX=8 * 1024 * 1024), rasterio.open(path) as src:
            with WarpedVRT(src, crs="EPSG:4326", transform=transform, width=SIDE, height=SIDE,
                           dtype="float32", nodata=np.nan, resampling=Resampling.bilinear,
                           warp_mem_limit=8) as vrt:
                z = vrt.read(1)
    except rasterio.errors.RasterioError as exc:
        raise OSError("could not read detailed terrain") from exc
    valid = np.isfinite(z) & (z > MISSING) & (z <= 32767)
    if not valid.any():
        raise ValueError("terrain raster does not cover this view")
    return np.where(valid, np.rint(z), MISSING)[::-1].astype("<i2").tobytes()
