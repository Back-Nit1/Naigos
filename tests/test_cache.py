"""Cache behaviour: idempotent, hashed, and offline after the first run."""

from __future__ import annotations

import json

import pytest

from naigos.research import cache
from naigos.research.aoi import AOIS, get_aoi


@pytest.fixture
def temp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(cache, "MANIFEST_PATH", tmp_path / "manifest.json")
    return tmp_path


def test_produce_records_provenance_and_rebuilds_only_when_forced_or_missing(temp_cache):
    calls = []

    def produce(payload, **kw):
        def build():
            calls.append(payload)
            return payload
        return cache.produce("t/one", "ourairports", "https://ourairports.com/data/", "sub/one.bin", build, **kw)

    art = produce(b"hello")
    assert (temp_cache / "sub/one.bin").read_bytes() == b"hello"
    assert art.sha256 == cache.sha256_bytes(b"hello")
    assert art.license == "Public domain (dedicated to the public domain by OurAirports)"
    assert art.fetched_at.endswith("Z")
    produce(b"ignored")  # offline after the first run: the builder is not invoked again
    assert calls == [b"hello"]
    produce(b"forced", force=True)
    assert calls == [b"hello", b"forced"] and (temp_cache / "sub/one.bin").read_bytes() == b"forced"
    (temp_cache / "sub/one.bin").unlink()  # the manifest still remembers it
    assert cache.get_artifact("t/one") is None
    assert produce(b"again").abs_path.read_bytes() == b"again"


def test_the_manifest_is_stable_json(temp_cache):
    cache.produce("t/b", "ourairports", "https://ourairports.com/data/", "b.bin", lambda: b"b")
    cache.produce("t/a", "ourairports", "https://ourairports.com/data/", "a.bin", lambda: b"a")
    keys = list(json.loads(cache.MANIFEST_PATH.read_text()))
    assert keys == sorted(keys)


# --- AOI fingerprinting ----------------------------------------------------------------


def test_the_aoi_fingerprint_changes_with_the_bounds():
    """The bug this guards: editing an AOI silently reusing the previous box's DEM."""
    import dataclasses

    aoi = get_aoi("owens_valley")
    moved = dataclasses.replace(aoi, north=aoi.north + 0.1)
    assert aoi.fingerprint != moved.fingerprint


def test_every_aoi_box_is_well_formed():
    for name, aoi in AOIS.items():
        assert aoi.west < aoi.east, name
        assert aoi.south < aoi.north, name
        assert aoi.rationale, f"{name} has no stated rationale"
        w, h = aoi.span_km()
        assert 20.0 < w < 400.0 and 20.0 < h < 400.0, name


def test_unknown_aoi_is_rejected():
    with pytest.raises(KeyError):
        get_aoi("atlantis")
