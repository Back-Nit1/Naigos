"""The browser contract for visual modes: what the viewer is allowed to draw.

`tests/test_visual_modes.py` pins the server-side half -- which mode is resolved
from which credentials, and that no credential survives into the config object.
This file pins the half that runs in the browser, because that is where the
claim is actually made: the picture is what a reader believes.

The rule the whole file exists to enforce is one sentence. *Exactly one surface
is drawn at a time, and the page says which.* Photorealistic mode brings the
provider's own geometry -- ground, buildings, trees -- none of which the
simulation has ever seen, so while it is on:

  * the globe carrying the modelled surface is switched OFF, so there are never
    two surfaces competing to be the truth (and, incidentally, never two to
    z-fight);
  * a banner says so continuously, and is hidden by exactly one thing, leaving
    the mode;
  * overlays are not depth-tested against the provider's mesh, since an
    occlusion the simulation never computed must not be drawn as though it had;
  * physics terrain is one click away, and is where a provider failure lands by
    itself.

Static and structural, like `tests/test_imagery_layers.py`: they must pass with
no credential, no network and no browser, which is exactly the condition under
which a viewer quietly starts claiming more than it measured.
"""

from __future__ import annotations

import re
from pathlib import Path


from naigos.demo import imagery

REPO = Path(__file__).resolve().parents[1]
PAGE = (REPO / "naigos" / "demo" / "assets" / "cesium.html").read_text()
SERVER = (REPO / "naigos" / "demo" / "live.py").read_text()

#: The mode machinery, isolated from the rest of the page. Several tests below
#: are about what this block does *not* contain, which only means anything if
#: the block is really the whole of it.
BLOCK = PAGE[PAGE.index("// ------------------------------------------------------- visual modes"):
             PAGE.index("// --------------------------------------------------------------- stream")]

PHOTO_PATH = BLOCK[BLOCK.index("async function showPhotorealisticContext()"):
                   BLOCK.index("photoBtn.onclick =")]
PHYSICS_PATH = BLOCK[BLOCK.index("function showPhysicsTerrain("):
                     BLOCK.index("async function showPhotorealisticContext()")]

#: The block with its comments stripped. The identifier scans below are about
#: what the code does, and a comment naming `craft` to promise it is left alone
#: must not read as touching it.
CODE = re.sub(r"//.*", "", BLOCK)


# --- physics is the default and the destination -----------------------------------------


def test_the_page_boots_into_physics_terrain_and_the_toggle_returns_to_it():
    """The first surface drawn is the modelled one, and the button leads back to
    it (or is disabled, saying why, when no route was resolved)."""
    assert 'let visualMode = "physics";' in PAGE
    assert BLOCK.index("showPhysicsTerrain();") < BLOCK.index("if (PHOTO) {")
    toggle = BLOCK[BLOCK.index("photoBtn.onclick ="):BLOCK.index("showPhysicsTerrain();\n")]
    assert 'visualMode === "photorealistic"' in toggle and "showPhysicsTerrain(" in toggle
    assert 'photoBtn.textContent = "physics terrain";' in PHOTO_PATH
    assert "photoBtn.disabled = true;" in BLOCK and "VISUAL.fallback_reason" in BLOCK


# --- exactly one surface ----------------------------------------------------------------


def test_only_one_surface_is_ever_drawn():
    """THE test. Two surfaces on screen is two competing claims about the same
    ground, and the prettier one is the one that is not evidence."""
    assert "viewer.scene.globe.show = false;" in PHOTO_PATH
    assert "viewer.scene.globe.show = true;" in PHYSICS_PATH
    # ...and nowhere else, so no other code path can put both up at once.
    assert PAGE.count("viewer.scene.globe.show =") == 2
    # The terrain provider is built outside the mode machinery, so it is never
    # torn down or replaced by the tileset.
    assert "CustomHeightmapTerrainProvider" not in BLOCK
    assert "Cesium.createGooglePhotorealistic3DTileset(" in PHOTO_PATH
    assert "new Cesium.Cesium3DTileset(" not in PAGE, "bypasses the provider's credit plumbing"
    assert "onlyUsingWithGoogleGeocoder: true" in PHOTO_PATH and "geocoder: false" in PAGE
    # the globe-only controls and relief multiplier stand down with the globe
    assert "if (EXAG_K !== 1) { exagIdx = 0; applyExag(); }" in PHOTO_PATH
    assert "globeOnlyButtons.forEach(b => (b.disabled = true));" in PHOTO_PATH
    assert "globeOnlyButtons.forEach(b => (b.disabled = false));" in PHYSICS_PATH
    # the mode neither rebuilds the imagery skin nor meters a second one
    assert "IonImageryProvider" not in BLOCK and "baseLayer" not in CODE


# --- the disclaimer ---------------------------------------------------------------------


def test_the_visual_only_banner_and_credits_follow_the_mode():
    markup = PAGE[PAGE.index('<div id="visualonly"'):PAGE.index('<div id="status">')]
    assert "hidden" in markup.split(">")[0], "the banner must not be visible in physics mode"
    for slot in ("vo-title", "vo-body", "vo-credit"):
        assert f'id="{slot}"' in markup
    assert "banner.hidden = false;" in PHOTO_PATH and "banner.hidden = true;" in PHYSICS_PATH
    assert PAGE.count("banner.hidden =") == 2, "the banner has exactly one way in and one out"
    # the wording is the server's, so it cannot drift from what /scene reports
    assert "VISUAL.separation_note" in BLOCK
    cfg = imagery.resolve_visual_config("photorealistic", ion_token="a-token")
    assert cfg.separation_note == imagery.PHOTOREALISTIC_EVIDENCE_WARNING
    warning = cfg.separation_note.lower()
    assert "provider" in warning and "not the simulation" in warning
    # the HUD terrain line is replaced while the mode is on, and restored after
    assert "const PHYSICS_TERRAIN_NOTE = terrainNote.textContent;" in BLOCK
    assert "terrainNote.textContent = VISUAL_ONLY_BODY;" in PHOTO_PATH
    assert "terrainNote.textContent = PHYSICS_TERRAIN_NOTE;" in PHYSICS_PATH
    # the provider's credits are never suppressed, and the banner restates them
    assert "creditContainer" not in PAGE and "cesium-widget-credits" not in PAGE
    assert "showCreditsOnScreen: true," in PHOTO_PATH
    assert 'document.getElementById("vo-credit").textContent = VISUAL.attribution' in BLOCK


# --- failure lands on physics -----------------------------------------------------------


def test_a_provider_failure_returns_to_physics_terrain_without_the_network():
    """A rejected key, a quota refusal or tiles failing mid-session must land on
    the modelled surface, and that fallback cannot itself fail."""
    assert "try {" in PHOTO_PATH and "} catch (e) {" in PHOTO_PATH
    assert "showPhysicsTerrain(" in PHOTO_PATH[PHOTO_PATH.index("} catch (e) {"):]
    assert "tileset.tileFailed.addEventListener(" in PHOTO_PATH
    failed = PHOTO_PATH[PHOTO_PATH.index("tileset.tileFailed.addEventListener("):]
    assert "PHOTO_LIMITS.tileFailureBudget" in failed and "showPhysicsTerrain(" in failed
    assert "tileset = null;" in PHYSICS_PATH
    assert "fetch(" not in BLOCK and "removeAll" not in BLOCK
    assert re.findall(r"primitives\.remove\(([^)]*)\)", BLOCK) == ["tileset"]
    # the global request budget is handed back on the way out
    assert "const DEFAULT_REQUESTS_PER_SERVER = Cesium.RequestScheduler.maximumRequestsPerServer;" in BLOCK
    assert "Cesium.RequestScheduler.maximumRequestsPerServer = DEFAULT_REQUESTS_PER_SERVER;" in PHYSICS_PATH


# --- LOD and request budget -------------------------------------------------------------


def test_lod_and_request_limits_are_set_rather_than_inherited():
    """CesiumJS's defaults assume the tileset owns the page: a 1.5 GB cache with
    1 GB of overflow, plus collision geometry. Here it is a backdrop on a page
    that is also holding an SSE stream open and stepping a simulation."""
    limits = PAGE[PAGE.index("const PHOTO_LIMITS = {"):PAGE.index("async function boot()")]
    values = {
        k: int(eval(v, {"__builtins__": {}}))  # noqa: S307 -- our own literal arithmetic
        for k, v in re.findall(r"^\s*(\w+): ([\d *]+),$", limits, re.M)
    }
    assert values["maximumScreenSpaceError"] >= 16, "a lower error refines further, not less"
    assert values["cacheBytes"] < 1536 * 1024 * 1024, "CesiumJS's default cache, uncapped"
    assert values["maximumCacheOverflowBytes"] < 1024 * 1024 * 1024
    assert 0 < values["maximumRequestsPerServer"] <= 18
    assert values["tileFailureBudget"] > 0

    for key in ("maximumScreenSpaceError", "cacheBytes", "maximumCacheOverflowBytes"):
        assert f"{key}: PHOTO_LIMITS.{key}," in PHOTO_PATH
    assert "Cesium.RequestScheduler.maximumRequestsPerServer = PHOTO_LIMITS" in PHOTO_PATH
    # Nothing here picks against the mesh or drives on it.
    assert "enableCollision: false," in PHOTO_PATH


# --- the overlays keep working ----------------------------------------------------------


def test_the_mode_switch_only_changes_the_surface_under_the_overlays():
    for overlay in ("craft", "trailPts", "trails", "losLines", "losPts", "dropLines",
                    "threatEntities", "lethalDomes", "detectRings", "objMarks", "renderCounters"):
        assert re.search(rf"\b{overlay}\b", CODE) is None, f"the mode switch touches {overlay}"
    # ...except depth testing: an occlusion by the provider's mesh was never computed
    formula = PAGE[PAGE.index("const applyDepthTest = () => {"):PAGE.index("const xrayBtn")]
    assert 'visualMode === "photorealistic"' in formula
    assert "Number.POSITIVE_INFINITY" in formula
    assert PAGE.count("minimumDisableDepthTestDistance =") == 2  # the default, and this


# --- credentials ------------------------------------------------------------------------


def test_the_google_key_travels_by_its_own_substitution_point():
    """Same rule as the ion token: one credential, one path, greppable. Which
    routes actually receive it is covered in tests/test_visual_modes.py."""
    assert SERVER.count("/*__GOOGLE_API_KEY__*/null") == 1, "more than one path into the page"
    # What is substituted is the ROUTE-NARROWED value, not the raw key.
    assert '"/*__GOOGLE_API_KEY__*/null", json.dumps(page_google_key)' in SERVER
    assert 'if visual.tileset_route == "google_maps_api" else None' in SERVER
    assert 'VISUAL.tileset_route === "google_maps_api"' in PHOTO_PATH
    assert "Cesium.GoogleMaps.defaultApiKey" not in PAGE, "a global default leaks into ion runs"
