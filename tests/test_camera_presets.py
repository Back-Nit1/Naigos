"""The opening camera is oblique, frames the AOI, and starts above its highest ground.

Checked against both packaged AOIs' own bounding boxes and published peak
elevations, so a preset that happens to suit one theatre and not the other
fails here rather than in a screenshot.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from naigos.demo import camera

REPO = Path(__file__).resolve().parents[1]


def _aoi(name):
    d = json.loads((REPO / "components" / "aoi" / name / "env.aoi.json").read_text())
    w, s, e, n = d["parameters"]["bbox_wgs84"]
    return {"west": w, "south": s, "east": e, "north": n}


#: (min, max) relief in metres: basin floor / valley floor to the highest peak
#: in the box, from the AOI DEM components (Tochal ~3960 m in Tehran's box;
#: Owens Valley's box reaches the Sierra crest above 4000 m).
AOIS = {"tehran_basin": (1000.0, 4400.0), "owens_valley": (1100.0, 4420.0)}


def test_the_default_is_an_oblique_overview_from_above_the_highest_ground():
    for name, (lo, hi) in AOIS.items():
        b = _aoi(name)
        p = camera.presets(b, {"min_m": lo, "max_m": hi})
        assert set(camera.PRESETS) <= set(p), name
        assert p["default"] == "terrain_overview", name
        ov = p["terrain_overview"]
        assert -55.0 < ov["pitch_deg"] < -25.0, f"{name}: the opening view must be oblique, not top-down"
        assert p["top_down_analysis"]["pitch_deg"] == -90.0, name
        assert b["west"] < ov["lon"] < b["east"] and b["south"] < ov["lat"] < b["north"], name
        assert lo <= ov["height_m"] <= hi, name
        assert ov["camera_height_m"] > hi + 10_000.0, f"{name}: the camera must not start inside a mountain"
        # far enough to frame the AOI, near enough to see relief
        w, h = camera.extent_m(b)
        assert 0.5 * max(w, h) < ov["camera_ground_offset_m"] < 2.0 * max(w, h), name
        assert ov["camera_height_m"] == pytest.approx(
            ov["height_m"] - ov["range_m"] * math.sin(math.radians(ov["pitch_deg"])), abs=0.2), name


def test_the_follow_preset_is_a_chase_view():
    f = camera.presets(_aoi("tehran_basin"))["follow_aircraft"]
    assert f["heading_from"] == "aircraft"
    assert -40.0 < f["pitch_deg"] < 0.0 and 1_000.0 < f["range_m"] < 20_000.0
