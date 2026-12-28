"""The visual-mode contract: what the globe is showing, and what it costs to say so.

`--visual` chooses between two postures that differ in one load-bearing way:

  * `physics` draws the simulation's own DEM. What occludes on screen occluded
    in the model, so a screenshot is evidence.
  * `photorealistic` draws Google Photorealistic 3D Tiles, which carry their own
    geometry. The picture is better and it is no longer evidence.

Getting that backwards -- defaulting to the pretty mode, or degrading *into* it
when something is missing -- would re-introduce next-steps E-9 with a nicer
texture on it. So the tests below pin four things:

  1. mode resolution: what you ask for is what you get, and a typo raises;
  2. missing credentials: refuse to guess, never silently upgrade;
  3. safe fallback: every failure path lands on physics/OSM, never the reverse;
  4. token non-persistence: a credential enters `resolve_visual_config` and
     leaves no trace in the object, the page blob or the scene payload.

Static and offline on purpose -- no token, no network, no browser -- which is
exactly the condition under which these rules are easiest to break.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from naigos.demo import imagery

# Dotted like a real ion JWT so the "not even a fragment" check below has a
# payload segment to look for -- but deliberately NOT `eyJ`-prefixed, because
# tests/test_imagery_layers.py scans every tracked file for JWT-shaped strings
# and a realistic fixture would trip the repo's own secret scanner.
TOKEN = "fake-ion-token.not-a-real-payload.0123456789abcdef"
GOOGLE_KEY = "AIzaSy-not-a-real-google-key"


# --- mode resolution --------------------------------------------------------------------


def test_physics_is_the_default_mode():
    """The default must be the evidence-grade one. Everything else is decoration."""
    assert imagery.DEFAULT_VISUAL_MODE == "physics"
    cfg = imagery.resolve_visual_config()
    assert cfg.mode == "physics"
    assert cfg.terrain_source == imagery.TERRAIN_SOURCE_SIMULATION
    assert cfg.evidence_grade is True


def test_photorealistic_picks_a_route_from_the_credentials_and_is_never_evidence_grade():
    cfg = imagery.resolve_visual_config("photorealistic", ion_token=TOKEN)
    assert (cfg.mode, cfg.tileset) == ("photorealistic", "google_photorealistic")
    assert (cfg.tileset_route, cfg.tileset_ion_asset) == ("cesium_ion", imagery.GOOGLE_3D_TILES_ION_ASSET)
    assert cfg.evidence_grade is False
    assert cfg.terrain_source == imagery.TERRAIN_SOURCE_PROVIDER
    assert "PRESENTATION MODE" in cfg.separation_note
    google = imagery.resolve_visual_config("photorealistic", google_api_key=GOOGLE_KEY)
    assert (google.mode, google.tileset_route) == ("photorealistic", "google_maps_api")
    assert google.tileset_ion_asset is None     # no ion account on this route
    both = imagery.resolve_visual_config("photorealistic", ion_token=TOKEN, google_api_key=GOOGLE_KEY)
    assert both.tileset_route == "cesium_ion", "the choice must be deterministic"


def test_an_unknown_mode_or_imagery_raises_rather_than_defaulting():
    with pytest.raises(imagery.VisualConfigError):
        imagery.resolve_visual_config("photoreal")
    with pytest.raises(imagery.VisualConfigError):
        imagery.resolve_visual_config("physics", imagery="bing")
    with pytest.raises(imagery.VisualConfigError):
        imagery.validate_cli("photoreal", None)
    with pytest.raises(imagery.VisualConfigError):
        imagery.validate_cli("physics", "bing")


# --- missing credentials ----------------------------------------------------------------


def test_photorealistic_without_a_usable_credential_falls_back_to_physics_and_says_why():
    cfg = imagery.resolve_visual_config("photorealistic")
    assert (cfg.requested_mode, cfg.mode) == ("photorealistic", "physics")
    assert cfg.tileset is None and cfg.evidence_grade is True
    assert cfg.terrain_source == imagery.TERRAIN_SOURCE_SIMULATION
    # a silent downgrade is a support ticket: the reason names every variable
    for name in imagery.TOKEN_ENV_VARS + imagery.GOOGLE_API_KEY_ENV_VARS:
        assert name in cfg.fallback_reason
    # a blank credential counts as missing
    assert imagery.resolve_visual_config("photorealistic", ion_token="   ").mode == "physics"
    assert imagery.resolve_visual_config("photorealistic", google_api_key="").mode == "physics"
    assert imagery.resolve_visual_config("physics", ion_token=" ").base_imagery == "osm"


def test_credentials_are_read_from_named_environment_variables_only():
    assert imagery.resolve_google_api_key({"NAIGOS_GOOGLE_MAPS_API_KEY": "ours"}) == "ours"
    assert imagery.resolve_google_api_key({"GOOGLE_MAPS_API_KEY": "generic"}) == "generic"
    assert imagery.resolve_google_api_key(
        {"NAIGOS_GOOGLE_MAPS_API_KEY": "ours", "GOOGLE_MAPS_API_KEY": "theirs"}
    ) == "ours"
    # Nothing else is a credential source: no dotenv, no config file, no guessing.
    assert imagery.resolve_google_api_key({"GOOGLE_API_KEY": "adjacent"}) is None
    assert imagery.resolve_google_api_key({}) is None


def test_there_is_no_cli_flag_for_the_google_key(capsys):
    """A key passed on argv is a key in the shell history and in every `ps`
    listing on the box. The env var is the only supported path, so the parser
    must reject the flag rather than quietly accept it."""
    from naigos.demo import live

    for flag in ("--google-api-key", "--google-key", "--maps-key"):
        with pytest.raises(SystemExit) as e:
            live.main([flag, GOOGLE_KEY])
        assert e.value.code == 2, f"{flag} was accepted"
    assert "unrecognized arguments" in capsys.readouterr().err


# --- safe fallback ----------------------------------------------------------------------


def test_every_fallback_moves_toward_the_evidence_grade_mode():
    """Degradation has a direction. Nothing may resolve *into* photorealistic.

    urban-presentation is the one mode that does not degrade to physics -- its
    city camera and its disclaimers are the point of asking for it -- so it is
    held to the stricter half of the rule separately: without a credential it
    never resolves into a provider route, and it is never evidence-grade.
    """
    for mode in ("physics", "photorealistic"):
        for kwargs in ({}, {"ion_token": ""}, {"google_api_key": ""}):
            cfg = imagery.resolve_visual_config(mode, **kwargs)
            assert cfg.mode == "physics", f"{mode} {kwargs} did not degrade safely"
            assert cfg.evidence_grade is True
    for kwargs in ({}, {"ion_token": ""}, {"google_api_key": ""}, {"local_urban": True}):
        cfg = imagery.resolve_visual_config("urban-presentation", **kwargs)
        assert cfg.mode == "urban-presentation"
        assert cfg.tileset is None and cfg.tileset_route is None
        assert cfg.evidence_grade is False
        assert cfg.terrain_source == imagery.TERRAIN_SOURCE_SIMULATION


def test_a_photorealistic_run_never_meters_imagery_nobody_can_see():
    """The tileset is opaque where it has coverage; Sentinel-2 under it would be
    billed against the ion quota and never rendered. Refused, not silently dropped."""
    cfg = imagery.resolve_visual_config("photorealistic", ion_token=TOKEN)
    assert cfg.ion_asset is None
    with pytest.raises(imagery.VisualConfigError):
        imagery.validate_cli("photorealistic", "sentinel2")
    # ...but the flag defaults to None, so `--visual photorealistic` alone works.
    imagery.validate_cli("photorealistic", None)
    imagery.validate_cli("physics", "sentinel2")


# --- token non-persistence --------------------------------------------------------------


def _blob(cfg) -> str:
    """Everything the config can be turned into, as one searchable string."""
    return " ".join([
        repr(cfg),
        str(cfg),
        json.dumps(cfg.as_dict()),
        json.dumps(cfg.to_page()),
        json.dumps(dataclasses.asdict(cfg)),
    ])


def test_no_credential_survives_into_the_config_object():
    """The config is printed at startup, served at /scene and pasted into bug
    reports. A secret in it leaks through all three at once."""
    for mode in imagery.VISUAL_MODES:
        cfg = imagery.resolve_visual_config(mode, ion_token=TOKEN, google_api_key=GOOGLE_KEY)
        blob = _blob(cfg)
        assert TOKEN not in blob and GOOGLE_KEY not in blob, mode
        # Not even a fragment: a JWT's payload segment alone is enough to be a leak.
        assert TOKEN.split(".")[1] not in blob and "AIzaSy" not in blob, mode
        assert not any("token" in k or "key" in k for k in cfg.to_page()), mode
    cfg = imagery.resolve_visual_config("physics", ion_token=TOKEN)
    assert cfg.ion_token_present is True and cfg.google_api_key_present is False
    fields = {f.name for f in dataclasses.fields(cfg)}
    assert not (fields & {"ion_token", "token", "google_api_key", "api_key", "secret"})


# --- attribution ------------------------------------------------------------------------


def test_every_resolved_mode_credits_what_it_draws():
    for cfg in (imagery.resolve_visual_config("physics"),
                imagery.resolve_visual_config("physics", ion_token=TOKEN),
                imagery.resolve_visual_config("photorealistic", ion_token=TOKEN)):
        assert cfg.attribution.strip() and cfg.to_page()["attribution"].strip()
    # photorealistic: both providers on screen are credited...
    assert "Google" in cfg.tileset_attribution and "credit display" in cfg.tileset_attribution
    assert "Google" in cfg.attribution and "OpenStreetMap" in cfg.attribution
    assert cfg.base_attribution in cfg.attribution
    # ...while the base-layer line credits only the pixels under it
    page = cfg.to_page()
    assert page["mode"] == "osm" and page["attribution"] == cfg.base_attribution
    assert "Google" not in page["attribution"]


# --- what the served page is allowed to see ---------------------------------------------


@pytest.mark.parametrize(
    "mode,ion,expected_route,key_expected",
    [
        # The default mode never contacts Google, so the key has no business
        # being in a document served to whoever can reach the port.
        ("physics", TOKEN, None, False),
        # Nor does the ion route: CesiumJS reaches the same tileset through ion,
        # which the ion token already covers.
        ("photorealistic", TOKEN, "cesium_ion", False),
        # Only here does the browser talk to Google directly.
        ("photorealistic", None, "google_maps_api", True),
    ],
)
def test_the_google_key_reaches_the_page_only_on_the_route_that_uses_it(
    mode, ion, expected_route, key_expected
):
    """A credential the page cannot use is a credential that should not be in it.

    This is the whole of the server's secret handling in one assertion: render
    the real template, look for the key.
    """
    from naigos.demo import live

    cfg = imagery.resolve_visual_config(mode, ion_token=ion, google_api_key=GOOGLE_KEY)
    assert cfg.tileset_route == expected_route
    html = live.render_page(cfg, ion, GOOGLE_KEY)
    assert html.count(GOOGLE_KEY) == int(key_expected)
    # The placeholder is always consumed, whichever way it resolved.
    assert "/*__GOOGLE_API_KEY__*/" not in html


def test_the_ion_token_reaches_the_page_exactly_once_and_only_when_present():
    from naigos.demo import live

    cfg = imagery.resolve_visual_config("physics", ion_token=TOKEN)
    assert live.render_page(cfg, TOKEN).count(TOKEN) == 1
    # No token, nothing token-shaped in the document.
    keyless = imagery.resolve_visual_config("physics")
    html = live.render_page(keyless, None)
    assert TOKEN not in html and "/*__ION_TOKEN__*/" not in html


def test_the_rendered_page_carries_the_config_but_never_a_credential_inside_it():
    """The config blobs are served, printed and logged. A secret in one leaks
    through all three at once, so they must stay boolean-only."""
    from naigos.demo import live

    cfg = imagery.resolve_visual_config(
        "photorealistic", ion_token=TOKEN, google_api_key=GOOGLE_KEY)
    html = live.render_page(cfg, ion_token=TOKEN, google_api_key=GOOGLE_KEY)
    assert json.dumps(cfg.as_dict()) in html
    assert json.dumps(cfg.to_page()) in html
    for blob in (json.dumps(cfg.as_dict()), json.dumps(cfg.to_page())):
        assert TOKEN not in blob and GOOGLE_KEY not in blob
