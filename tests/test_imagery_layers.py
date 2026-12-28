"""Imagery and terrain are two layers, and the difference is a correctness claim.

The globe's relief is evidence: it is the surface every line-of-sight ray was
computed against, so a viewer that takes elevation from an imagery provider is
illustrating terrain masking rather than demonstrating it. That defect shipped
once already (next-steps E-9). These tests pin the separation in place:

  * imagery comes from Cesium ion asset 3954 (Copernicus Sentinel-2), terrain
    from the env's own heightmap, and no ion terrain provider is constructed;
  * nothing under naigos/env or naigos/rl can name a visual provider at all --
    the Sentinel-2 skin or the photorealistic 3D tileset -- so neither provider
    pixels nor provider geometry can reach an observation;
  * the ion token is read from the environment, and neither it nor a Google key
    is in the repository;
  * the Sentinel-2 attribution required by Cesium ion's Content Usage guide is
    rendered on screen.

They are static and structural on purpose -- they must pass with no token, no
network and no browser, which is exactly when this rule is easiest to break.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


from naigos.demo import imagery

REPO = Path(__file__).resolve().parents[1]
PAGE = (REPO / "naigos" / "demo" / "assets" / "cesium.html").read_text()


# --- token handling ---------------------------------------------------------------------


def test_token_resolution_order_and_blank_handling():
    """Explicit flag, then the project variable, then the generic one. A blank
    export is absent, not a token ion would reject into a blank globe."""
    env = {"NAIGOS_CESIUM_ION_TOKEN": "ours", "CESIUM_ION_TOKEN": "someone-elses"}
    assert imagery.resolve_ion_token("cli", env) == "cli"
    assert imagery.resolve_ion_token(None, env) == "ours"
    assert imagery.resolve_ion_token(None, {"CESIUM_ION_TOKEN": "generic"}) == "generic"
    assert imagery.resolve_ion_token(None, {"CESIUM_ION_TOKEN": "   "}) is None
    assert imagery.resolve_ion_token("  ", {}) is None
    assert imagery.resolve_ion_token(None, {}) is None


def test_no_ion_token_or_google_key_is_committed_to_the_repository():
    """ion tokens are JWTs (`eyJ...`) and Google Maps keys are `AIza` plus 35
    characters, so both are recognisable. Scanning tracked files means one pasted
    into the page template fails here rather than reaching a public repo.

    Vendored dependencies are excluded: CesiumJS embeds its own default demo
    token in its distributed bundle, which is Cesium's to publish and not a leak
    of ours. Everything we author is in scope.
    """
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    secret = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
                        r"|AIza[0-9A-Za-z_-]{35}")
    offenders = []
    for rel in tracked:
        if rel.startswith(("node_modules/", "data_cache/")):
            continue
        path = REPO / rel
        if not path.is_file() or path.suffix in (".png", ".jpg", ".pkl", ".tif", ".npz"):
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if secret.search(text):
            offenders.append(rel)
    assert not offenders, f"token-shaped secret committed in: {offenders}"


# --- the separation ---------------------------------------------------------------------


def test_terrain_never_comes_from_an_imagery_provider():
    """THE test. The globe's surface must stay the simulation's own heightmap,
    and imagery must be its own layer -- never Cesium's Bing default."""
    assert "CustomHeightmapTerrainProvider" in PAGE
    for ion_terrain in ("createWorldTerrain", "CesiumTerrainProvider", "fromIonAssetId"):
        assert ion_terrain not in PAGE, f"{ion_terrain} would replace the modelled surface"
    opts = PAGE[PAGE.index("const opts = {"):PAGE.index("const viewer = new Cesium.Viewer")]
    assert "terrainProvider," in opts and "baseLayer," in opts
    assert "createWorldImagery" not in PAGE and "BingMapsImageryProvider" not in PAGE
    # `new IonImageryProvider` was removed in CesiumJS 1.107; fromAssetId is current
    assert "Cesium.IonImageryProvider.fromAssetId(IMAGERY.ion_asset)" in PAGE
    assert "new Cesium.IonImageryProvider(" not in PAGE
    cfg = imagery.resolve_visual_config(ion_token="a-token").to_page()
    assert (cfg["mode"], cfg["ion_asset"]) == ("sentinel2", 3954)
    assert "Copernicus Sentinel" in cfg["attribution"]
    assert "bing" not in json.dumps(cfg).lower()
    assert imagery.resolve_visual_config(ion_token="a-token", imagery="osm").to_page()["mode"] == "osm"
    keyless = imagery.resolve_visual_config(ion_token=None).to_page()
    assert (keyless["mode"], keyless["ion_asset"]) == ("osm", None)
    assert keyless["osm_url"].startswith("https://")


#: The words a simulation module must not be able to say. Whole words that can
#: only mean a viewer visual provider, in both families: the base-imagery skin,
#: and the photorealistic 3D tileset the --visual mode can drape over it. A
#: provider the simulation packages cannot name is a provider they cannot be
#: reading.
#:
#: Deliberately NOT here: plain "sentinel" is a sentinel index in the spatial
#: hash; bare "Cesium" appears in a comment about what the georef is FOR; and
#: bare "ion" appears in naigos/rl/runmeta.py explaining why run.json never
#: captures os.environ -- a docstring about *avoiding* credentials, which is the
#: opposite of a data path. "tile" alone would hit terrain tiling code, so the
#: tileset words are spelled out rather than left loose.
#:
#: The boundary is not `\b`. `_` is a word character in Python's regex, so
#: `\bimagery\b` does NOT match `fetch_imagery(...)` and `\bgoogle\b` does not match
#: `GOOGLE_TILES` -- and an identifier is exactly the shape a real violation would
#: take. Alphanumeric edges instead, so `_` separates.
#:
#: Defined once and shared with the two tests below, so a typo in the alternation
#: cannot disable the scan while leaving its teeth test green.
_EDGE_L, _EDGE_R = r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])"
_FORBIDDEN_WORDS = (
    r"imagery", r"sentinel[-_ ]?2", r"basemap", r"ion_token", r"IonImageryProvider",
    r"satellite", r"orthophoto",
    # the photorealistic family
    r"google", r"photo[-_ ]?realistic", r"tilesets?", r"3d[-_ ]?tiles",
    r"Cesium3DTileset",
)
FORBIDDEN_IN_SIMULATION = re.compile(
    "|".join(f"{_EDGE_L}(?:{w}){_EDGE_R}" for w in _FORBIDDEN_WORDS), re.IGNORECASE
)


def test_the_guard_catches_violations_and_spares_the_simulations_vocabulary():
    """Teeth, both ways: a typo in the pattern would leave the scan below passing
    on nothing, and a guard that cries wolf gets widened until it means nothing."""
    for line in (
        "from naigos.demo.imagery import SENTINEL2_ION_ASSET",
        "        pixels = fetch_imagery(bbox)",
        "    # blend the Sentinel-2 composite into the observation",
        "    basemap = load_basemap()",
        "    tileset = Cesium3DTileset.fromIonAssetId(2275207)",
        "    heights = sample_google_photorealistic_3d_tiles(lon, lat)",
        "    surface = GOOGLE_TILES.sample(x, y)",
        "    key = os.environ['GOOGLE_API_KEY']",
        "    obs = jnp.concatenate([ego, satellite_patch])",
    ):
        assert FORBIDDEN_IN_SIMULATION.search(line), f"guard missed: {line}"
    for line in (
        "    sentinel = self._sentinel_index(cell)",
        "    # the georef exists so Cesium can place the ENU frame on a globe",
        "    # exported an ion token would put credentials into a committed file",
        "    for tile_y in range(self.tiling.ny):",
    ):
        assert not FORBIDDEN_IN_SIMULATION.search(line), f"false positive: {line}"


def test_no_satellite_pixel_can_reach_the_policy():
    """The observation is built from state and the heightmap. If the simulation
    packages cannot even name a visual provider, they cannot be reading one."""
    hits, imports = [], []
    for package in ("env", "rl"):
        for path in sorted((REPO / "naigos" / package).rglob("*.py")):
            for n, line in enumerate(path.read_text().splitlines(), 1):
                if FORBIDDEN_IN_SIMULATION.search(line):
                    hits.append(f"{path.relative_to(REPO)}:{n}: {line.strip()}")
                if re.search(r"^\s*(from|import)\s+.*\bdemo\b", line):
                    imports.append(f"{path.relative_to(REPO)}:{n}")
    assert not hits, f"simulation code references a visual provider: {hits}"
    assert not imports, f"simulation imports the demo package: {imports}"


# --- attribution ------------------------------------------------------------------------


def test_the_sentinel2_attribution_is_rendered_on_screen():
    """Cesium ion's Content Usage guide requires the provider attribution to be
    visible. The credit display carries the authoritative version; the HUD line
    means a screenshot carries it too."""
    assert 'id="imagerynote"' in PAGE
    assert "imagerynote" in PAGE.split("const viewer = new Cesium.Viewer")[1]
    assert "IMAGERY.separation_note" in PAGE
    assert "creditContainer" not in PAGE and "cesium-widget-credits" not in PAGE
    text = imagery.SENTINEL2_ATTRIBUTION
    assert "Copernicus Sentinel" in text and "Cesium ion" in text
    assert "modified Copernicus Sentinel data" in text


def test_the_visual_sources_are_allowlisted_with_licence_and_attribution_flag():
    from naigos.research.allowlist import ALLOWLIST

    for key in ("copernicus_sentinel2", "google_photorealistic_3d_tiles"):
        src = ALLOWLIST[key]
        assert src.attribution_required, key
        assert src.license and src.citation and src.role, key
        assert src.hosts == (), f"{key}: nothing server-side fetches it; the browser streams the tiles"
    assert "Copernicus" in ALLOWLIST["copernicus_sentinel2"].license
