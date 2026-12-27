"""Build a theatre's env with no data cache: the component snapshot plus a coarse DEM fixture.

The component snapshot (`components/aoi/<aoi>/`) is committed; the 30 m DEM it
cites lives in the git-ignored cache. `offline_theatre` points the research
cache at a temporary directory holding `tests/fixtures/dem_<aoi>.npz` at the
exact relative path the `data.terrain_dem` component names, so
`env_from_theatre(aoi=...)` runs the normal load path -- component -> npz ->
ENU grid -> EnvConfig -- on a fresh clone.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def offline_theatre(aoi: str):
    from naigos.data.terrain import sha256_file
    from naigos.research.roots import research_roots

    src_comp_dir = REPO / "components" / "aoi" / aoi
    comp = json.loads((src_comp_dir / "data.terrain_dem.json").read_text())
    rel = next(a["path"] for a in comp["cached_artifacts"] if a["path"].endswith(".npz"))
    with tempfile.TemporaryDirectory(prefix=f"naigos-{aoi}-") as tmp:
        tmp_path = Path(tmp)
        cache_root = tmp_path / "cache"
        comp_root = tmp_path / "components"
        dest = cache_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        fixture_dem = REPO / "tests" / "fixtures" / f"dem_{aoi}.npz"
        shutil.copy2(fixture_dem, dest)
        # Mirror the theatre's component snapshot with the coarse fixture's sha256
        # so terrain integrity verification runs end-to-end with no bypass flag.
        comp_aoi = comp_root / "aoi" / aoi
        shutil.copytree(src_comp_dir, comp_aoi)
        fixture_sha = sha256_file(dest)
        for art in comp["cached_artifacts"]:
            if art["path"] == rel:
                art["sha256"] = fixture_sha
                art["bytes"] = dest.stat().st_size
        (comp_aoi / "data.terrain_dem.json").write_text(json.dumps(comp, indent=2) + "\n")
        # A theatre that declares urban_physics also needs its (committed, hashed) obstacle
        # artifact at the exact relative path its data.urban_obstacles component names.
        up = src_comp_dir / "data.urban_obstacles.json"
        if up.exists():
            urel = json.loads(up.read_text())["parameters"]["artifact_dir"]
            shutil.copytree(REPO / "tests" / "fixtures" / "urban_physics_root" / urel, cache_root / urel)
        with research_roots(cache_dir=cache_root, components_dir=comp_root):
            yield cache_root


def viewer_sampler(aoi: str):
    import numpy as np

    from naigos.demo.cities import TerrainSampler

    f = np.load(REPO / "tests" / "fixtures" / f"viewer_grid_{aoi}.npz")
    return TerrainSampler(f["heights"], json.loads(str(f["meta"])))
