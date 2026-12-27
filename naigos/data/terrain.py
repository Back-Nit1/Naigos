"""Terrain grid + line-of-sight, the reference implementation the JAX env mirrors.

Pure numpy on purpose: the CMDP verifier and the geometry tests must run without JAX (spec
section 9), and this is the ground truth the vectorized env is checked against.

Geometry conventions:
  * Coordinates are metres in the AOI's UTM zone. ``x`` is easting, ``y`` is northing,
    ``z`` is elevation above the WGS84-derived DEM datum (treated as MSL).
  * The grid is stored north-up: ``z[0, 0]`` is the north-west corner.
  * Line of sight applies the standard 4/3-Earth effective-radius correction, which folds
    normal atmospheric refraction into a straight-ray geometry (Blake, Radar Range-Performance
    Analysis, 1986; ITU-R P.834). Over an 80 km leg this is a ~130 m bulge -- the difference
    between "masked" and "tracked" for a low-flying aircraft, so it is not optional.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

EARTH_RADIUS_M = 6_371_000.0
K_EFFECTIVE_EARTH = 4.0 / 3.0


def sha256_file(path: str | Path) -> str:
    """Compute the lowercase hex SHA-256 digest of ``path`` using chunked reads."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_sha256(path: str | Path, expected_sha256: str) -> str:
    """Verify ``path`` against ``expected_sha256``, raising ``ValueError`` on mismatch."""
    expected = expected_sha256.strip().lower()
    if not expected:
        raise ValueError(f"expected_sha256 for {path} must be a non-empty hex digest")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"terrain file sha256 mismatch for {path}: expected {expected}, got {actual}. "
            "The file is corrupted or does not match components/; delete it and re-run "
            "naigos-research to rebuild it and record its hash."
        )
    return actual


@dataclass
class TerrainGrid:
    """A north-up metric elevation grid."""

    z: np.ndarray  # (rows, cols) float32 elevation in metres, NaN where no data
    origin_x: float  # easting of the west edge of column 0
    origin_y: float  # northing of the north edge of row 0
    pixel_m: float
    crs: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.z.shape

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(min_x, min_y, max_x, max_y) in metres."""
        rows, cols = self.z.shape
        return (
            self.origin_x,
            self.origin_y - rows * self.pixel_m,
            self.origin_x + cols * self.pixel_m,
            self.origin_y,
        )

    # --- sampling ---------------------------------------------------------------------

    def elevation(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear terrain elevation at metric coordinates. Out-of-bounds -> NaN."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        col = (x - self.origin_x) / self.pixel_m - 0.5
        row = (self.origin_y - y) / self.pixel_m - 0.5
        rows, cols = self.z.shape

        # "Inside" is the raster footprint, not the interpolable interior. Testing the index
        # requirement instead would return NaN for a point sitting exactly on the southern or
        # eastern edge -- a hole the resampler then has to paper over. Within the outer half
        # cell the value is clamped to the edge cell, which is the correct nearest estimate.
        min_x, min_y, max_x, max_y = self.bounds
        inside = (x >= min_x) & (x <= max_x) & (y >= min_y) & (y <= max_y)

        col = np.clip(col, 0.0, cols - 1.0)
        row = np.clip(row, 0.0, rows - 1.0)
        c0 = np.clip(np.floor(col).astype(np.int64), 0, max(cols - 2, 0))
        r0 = np.clip(np.floor(row).astype(np.int64), 0, max(rows - 2, 0))
        fc = col - c0
        fr = row - r0

        c1 = np.minimum(c0 + 1, cols - 1)
        r1 = np.minimum(r0 + 1, rows - 1)
        z00 = self.z[r0, c0]
        z01 = self.z[r0, c1]
        z10 = self.z[r1, c0]
        z11 = self.z[r1, c1]
        top = z00 * (1.0 - fc) + z01 * fc
        bot = z10 * (1.0 - fc) + z11 * fc
        out = top * (1.0 - fr) + bot * fr
        return np.where(inside, out, np.nan)

    # --- serialization ----------------------------------------------------------------

    @classmethod
    def from_geotiff(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> "TerrainGrid":
        if expected_sha256 is not None:
            verify_file_sha256(path, expected_sha256)
        import rasterio

        with rasterio.open(path) as ds:
            z = ds.read(1, masked=True).filled(np.nan).astype(np.float32)
            t = ds.transform
            if abs(t.b) > 1e-9 or abs(t.d) > 1e-9:
                raise ValueError("rotated rasters are not supported; reproject to a north-up grid")
            return cls(z=z, origin_x=t.c, origin_y=t.f, pixel_m=abs(t.a), crs=str(ds.crs))

    def to_npz(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            z=self.z,
            origin_x=self.origin_x,
            origin_y=self.origin_y,
            pixel_m=self.pixel_m,
            crs=self.crs,
        )
        return path

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> "TerrainGrid":
        if expected_sha256 is not None:
            verify_file_sha256(path, expected_sha256)
        with np.load(path, allow_pickle=False) as d:
            return cls(
                z=d["z"],
                origin_x=float(d["origin_x"]),
                origin_y=float(d["origin_y"]),
                pixel_m=float(d["pixel_m"]),
                crs=str(d["crs"]),
            )


# --- line of sight --------------------------------------------------------------------


def earth_bulge_m(d1: np.ndarray, d2: np.ndarray, k: float = K_EFFECTIVE_EARTH) -> np.ndarray:
    """Apparent terrain rise at a point ``d1`` from one end and ``d2`` from the other.

    Standard effective-Earth formulation: h = d1*d2 / (2*k*Re). Adding this to the terrain
    height along the ray is equivalent to bending the ray, and keeps the LOS test a straight
    line comparison.
    """
    return d1 * d2 / (2.0 * k * EARTH_RADIUS_M)


def _sample_count(grid: TerrainGrid, dist_m: float) -> int:
    """One sample per half pixel along the ray, clamped so short rays stay cheap."""
    return int(max(2, min(4096, np.ceil(2.0 * dist_m / grid.pixel_m) + 1)))


def line_of_sight(
    grid: TerrainGrid,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    *,
    k: float = K_EFFECTIVE_EARTH,
    clearance_m: float = 0.0,
) -> bool:
    """True if the straight segment ``p0``->``p1`` clears the terrain.

    ``clearance_m`` requires the ray to pass that far above the terrain, which models the
    first-Fresnel-zone grazing loss crudely; set it to 0 for pure geometric LOS.
    """
    return bool(los_margin(grid, p0, p1, k=k)[0] > clearance_m)


def los_margin(
    grid: TerrainGrid,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    *,
    k: float = K_EFFECTIVE_EARTH,
) -> tuple[float, float]:
    """Minimum ray-above-terrain clearance along the segment, and where it occurs.

    Returns ``(min_clearance_m, fraction_along_ray)``. Negative clearance means the terrain
    blocks the sightline -- the aircraft is masked. This single scalar is what the detection
    model consumes: it degrades smoothly through grazing geometry instead of flipping a
    boolean, which matters because a hard 0/1 mask gives the policy no gradient to climb.
    """
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    total = float(np.hypot(x1 - x0, y1 - y0))
    if total <= 0.0:
        return (float(z0 - np.nan_to_num(grid.elevation(np.array(x0), np.array(y0)), nan=-1e4)), 0.0)

    n = _sample_count(grid, total)
    t = np.linspace(0.0, 1.0, n)
    xs = x0 + (x1 - x0) * t
    ys = y0 + (y1 - y0) * t
    ray_z = z0 + (z1 - z0) * t

    ground = grid.elevation(xs, ys)
    # Outside the DEM there is no terrain evidence; treat it as non-blocking rather than as
    # a wall, so an AOI edge never fabricates cover.
    ground = np.where(np.isfinite(ground), ground, -np.inf)

    d1 = t * total
    d2 = (1.0 - t) * total
    apparent = ground + earth_bulge_m(d1, d2, k=k)

    clearance = ray_z - apparent
    interior = slice(1, -1) if n > 2 else slice(None)
    idx = int(np.argmin(clearance[interior])) + (1 if n > 2 else 0)
    return (float(clearance[idx]), float(t[idx]))


def masked_fraction(
    grid: TerrainGrid,
    sensor: tuple[float, float, float],
    *,
    target_agl_m: float = 100.0,
    n_samples: int = 4000,
    seed: int = 0,
) -> float:
    """Fraction of the AOI at ``target_agl_m`` above ground that is hidden from ``sensor``.

    This is the honest masking statistic: it runs the real LOS test from a real sensor
    position over random points in the AOI, and answers "how much of this terrain can actually
    hide an aircraft flying this low". A value near 0 means the AOI is too flat for masking to
    be a learnable mechanic; a value near 1 means the sensor is nearly useless there.
    """
    rng = np.random.default_rng(seed)
    min_x, min_y, max_x, max_y = grid.bounds
    xs = rng.uniform(min_x, max_x, n_samples)
    ys = rng.uniform(min_y, max_y, n_samples)
    ground = grid.elevation(xs, ys)
    ok = np.isfinite(ground)
    xs, ys, ground = xs[ok], ys[ok], ground[ok]
    if xs.size == 0:
        return 0.0

    x0, y0, z0 = sensor
    totals = np.hypot(xs - x0, ys - y0)
    z1s = ground + target_agl_m

    blocked = 0
    zero = totals <= 0.0
    if zero.any():
        g0 = float(np.nan_to_num(grid.elevation(np.array(x0), np.array(y0)), nan=-1e4))
        blocked += int(zero.sum()) if (z0 - g0) <= 0.0 else 0

    pos = np.flatnonzero(~zero)
    if pos.size:
        order = pos[np.argsort(totals[pos])]
        batch_size = 32
        inv_2kre = 1.0 / (2.0 * K_EFFECTIVE_EARTH * EARTH_RADIUS_M)
        for start in range(0, order.size, batch_size):
            idx = order[start : start + batch_size]
            n = _sample_count(grid, float(totals[idx[-1]]))
            t = np.linspace(0.0, 1.0, n)
            interior = slice(1, -1) if n > 2 else slice(None)
            ti = t[interior]  # (S,)
            d_batch = totals[idx][:, None]  # (B, 1)
            rx = x0 + (xs[idx] - x0)[:, None] * ti[None, :]
            ry = y0 + (ys[idx] - y0)[:, None] * ti[None, :]
            rz = z0 + (z1s[idx] - z0)[:, None] * ti[None, :]
            g_ray = grid.elevation(rx, ry)
            g_ray = np.where(np.isfinite(g_ray), g_ray, -np.inf)
            bulge = (ti * (1.0 - ti))[None, :] * (d_batch * d_batch) * inv_2kre
            min_clr = np.min(rz - (g_ray + bulge), axis=1)
            blocked += int(np.sum(min_clr <= 0.0))
    return blocked / max(len(xs), 1)
