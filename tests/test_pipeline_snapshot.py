"""Snapshots: validated before publication, immutable after, re-verified at use.

Offline: the research build is replaced by a fixture that writes the same tree
shape with small fake bytes.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from _pipeline_fixtures import fake_runner, write_research_tree
from naigos.pipeline import egress, layout, snapshot
from naigos.pipeline import config as pcfg
from naigos.research import roots

REPO = Path(__file__).resolve().parents[1]
SID = "s-20260911-0123456789ab"
SID2 = "s-20260912-0123456789ab"


@pytest.fixture
def tree(tmp_path):
    write_research_tree(tmp_path / "t")
    return tmp_path / "t"


def _build(lay, sid, calls=None, **kw):
    cfg = pcfg.load_default()
    return snapshot.build(lay, sid=sid, attempt=1, cfg=cfg, window=sid.split("-")[1],
                          idempotency_key="k" * 64, config_digest="c", stage_digest="d",
                          code={"commit": "abc", "dirty": False},
                          research_runner=fake_runner(calls, **kw))


def _edit_json(path, mutate):
    doc = json.loads(path.read_text())
    mutate(doc)
    path.write_text(json.dumps(doc))


def _edit_both_copies(tree, name, mutate):
    for d in (tree / "components", tree / "components" / "aoi" / "owens_valley"):
        _edit_json(d / name, mutate)


def test_tree_validation_rejects_every_kind_of_defect(tmp_path):
    def missing_bytes(t):
        next((t / "cache" / "atmosphere").iterdir()).unlink()

    def hash_mismatch(t):
        next((t / "cache" / "flights").iterdir()).write_bytes(b'{"snapshots": [1]}')

    def stray(t):
        (t / "cache" / "stray.bin").write_bytes(b"from nowhere")

    def manifest_disagrees(t):
        _edit_json(t / "components" / "data.flight_envelope.json",
                   lambda d: d["cached_artifacts"][0].update(sha256="0" * 64))

    def stale_aoi_copy(t):
        p = t / "components" / "aoi" / "owens_valley" / "data.atmosphere.json"
        p.write_text(p.read_text().replace('"d"', '"older decision"'))

    def unsafe_path(t):
        _edit_json(t / "cache" / "manifest.json",
                   lambda m: next(iter(m.values())).update(path="../../etc/passwd"))

    uncited = ("uncited", "non-allowlisted", "missing required")
    # label: (damage, aoi, groups of needles; every group needs at least one match)
    cases = {
        "missing bytes": (missing_bytes, "owens_valley", [("bytes missing",)]),
        "hash mismatch": (hash_mismatch, "owens_valley", [("sha256 mismatch",)]),
        "stray bytes": (stray, "owens_valley", [("uncited bytes",)]),
        "no sources": (lambda t: _edit_both_copies(t, "data.atmosphere.json", lambda d: d.update(sources=[])),
                       "owens_valley", [uncited]),
        "bad source": (lambda t: _edit_both_copies(
            t, "data.atmosphere.json", lambda d: d.update(sources=[{"key": "some_random_blog"}])),
            "owens_valley", [uncited]),
        "manifest disagrees": (manifest_disagrees, "owens_valley", [("differs from the manifest",)]),
        "aoi mismatch": (None, "front_range", [("env.aoi names AOI",), ("components/aoi/front_range/ is missing",)]),
        "fingerprint": (lambda t: _edit_both_copies(
            t, "env.aoi.json", lambda d: d["parameters"].update(fingerprint="ffffffffff")),
            "owens_valley", [("fingerprint",)]),
        "stale aoi copy": (stale_aoi_copy, "owens_valley", [("differs from components",)]),
        "guardrail": (lambda t: _edit_both_copies(
            t, "model.detection.json",
            lambda d: d.update(caveats=["free-space model"], invariants=["Blue engages threats."])),
            "owens_valley", [("GUARDRAIL",), ("never acts on a threat",)]),
        "unsafe path": (unsafe_path, "owens_valley", [("unsafe path",)]),
    }
    good = tmp_path / "good"
    write_research_tree(good)
    assert snapshot.validate_tree(good, "owens_valley") == []
    for i, (label, (damage, aoi, groups)) in enumerate(cases.items()):
        tree = tmp_path / str(i)
        write_research_tree(tree)
        if damage:
            damage(tree)
        problems = snapshot.validate_tree(tree, aoi)
        for needles in groups:
            assert any(n in p for p in problems for n in needles), (label, needles, problems)


@pytest.mark.parametrize("path", [r"data\file.json", "C:archive.json", ".", "a\x00b"])
def test_manifest_paths_must_be_portable_relative_files(path):
    assert snapshot._safe_rel(path) is None
    assert snapshot._safe_rel("data/file.json") == "data/file.json"


def test_linked_snapshot_artifacts_are_refused(tmp_path, monkeypatch):
    root = tmp_path / "snapshot"
    root.mkdir()
    target = tmp_path / "outside.json"
    target.write_text("{}")
    link = root / "linked.json"
    try:
        link.symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        # Windows CI may lack permission to create real symbolic links.
        link.touch()
        monkeypatch.setattr(Path, "is_symlink", lambda path: path == link)
    assert any("linked artifact" in p for p in snapshot.validate_tree(root, "owens_valley"))
    with pytest.raises(layout.LayoutError, match="linked artifact"):
        snapshot.content_digest(root)


# --- build, publish, immutability ------------------------------------------------


def test_first_build_publishes_a_complete_snapshot(tmp_path):
    lay = layout.Layout(tmp_path)
    repo_roots = roots.current_roots()
    rec = _build(lay, SID)
    assert roots.current_roots() == repo_roots  # the build leaves the repository roots alone
    d = lay.snapshot_dir(SID)
    assert d.is_dir() and (d / "snapshot.json").exists()
    assert rec["parents"] == {"snapshot_id": None}
    assert rec["code"]["commit"] == "abc" and rec["config_digest"] == "c"
    assert rec["created_utc"].endswith("Z") and rec["aoi"]["name"] == "owens_valley"
    assert rec["content"]["sha256"] and "cache/manifest.json" in rec["content"]["files"]
    assert snapshot.verify_completed(lay, SID) == []
    assert snapshot.latest_completed(lay, aoi_name="owens_valley") == SID
    assert not (tmp_path / "pipeline" / "snapshots" / ".staging" / f"{SID}.1").exists()


def test_a_second_snapshot_seeds_from_the_first_and_refreshes_only_what_is_asked(tmp_path):
    lay = layout.Layout(tmp_path)
    _build(lay, SID)
    before = snapshot.content_digest(lay.snapshot_dir(SID))
    calls: list = []
    rec = _build(lay, SID2, calls=calls, payload=b'{"hourly": {"refreshed": true}}')
    assert rec["parents"] == {"snapshot_id": SID}
    assert calls == ["open_meteo/profile/owens_valley/" + rec["aoi"]["fingerprint"]]
    assert rec["refresh"]["dropped_artifacts"] == calls
    # the parent is untouched, byte for byte
    assert snapshot.content_digest(lay.snapshot_dir(SID)) == before
    assert snapshot.verify_completed(lay, SID) == []
    assert snapshot.latest_completed(lay, aoi_name="owens_valley") == SID2


def test_a_published_snapshot_is_never_rewritten(tmp_path):
    lay = layout.Layout(tmp_path)
    _build(lay, SID)
    before = snapshot.content_digest(lay.snapshot_dir(SID))
    with pytest.raises(layout.ImmutableRecordError):
        _build(lay, SID)
    assert snapshot.content_digest(lay.snapshot_dir(SID)) == before


def test_failed_invalid_or_unrecorded_builds_are_never_snapshots(tmp_path):
    lay = layout.Layout(tmp_path)
    with pytest.raises(RuntimeError, match="503"):
        _build(lay, SID, fail=True)
    assert not lay.snapshot_dir(SID).exists()
    assert snapshot.latest_completed(lay, aoi_name="owens_valley") is None

    def bad_runner(**kw):
        out = write_research_tree(kw["staging"], kw["aoi"])
        (kw["staging"] / "cache" / "stray.bin").write_bytes(b"x")
        return out

    with pytest.raises(snapshot.SnapshotError, match="uncited"):
        snapshot.build(lay, sid=SID2, attempt=1, cfg=pcfg.load_default(), window="20260912",
                       idempotency_key="k" * 64, config_digest="c", stage_digest="d",
                       code={}, research_runner=bad_runner)
    assert not lay.snapshot_dir(SID2).exists()

    write_research_tree(lay.snapshot_dir(SID))  # bytes without a record
    assert "not a completed snapshot" in snapshot.verify_completed(lay, SID)[0]
    assert snapshot.latest_completed(lay, aoi_name="owens_valley") is None


def test_tampering_after_publication_is_caught_at_use(tmp_path):
    lay = layout.Layout(tmp_path)
    _build(lay, SID)
    f = next((lay.snapshot_dir(SID) / "cache" / "terrain").glob("*.npz"))
    os.chmod(f, 0o644)
    f.write_bytes(b"different")
    problems = snapshot.verify_completed(lay, SID)
    assert any("content hash differs" in p for p in problems)
    assert snapshot.latest_completed(lay, aoi_name="owens_valley") is None


# --- egress guard ------------------------------------------------------------------


def test_egress_guard_refuses_unlisted_hosts(monkeypatch):
    # Registered first so teardown puts the REAL resolver back. uninstall()
    # below restores egress._ORIGINAL_GETADDRINFO, which is the stub at that
    # point; without this, every later test in the process that resolves a
    # host (a loopback server included) got an empty address list.
    monkeypatch.setattr(socket, "getaddrinfo", socket.getaddrinfo)
    seen = []
    monkeypatch.setattr(egress, "_ORIGINAL_GETADDRINFO", lambda host, *a, **k: seen.append(host) or [])
    try:
        egress.install(frozenset({"api.open-meteo.com"}))
        assert egress.installed() == frozenset({"api.open-meteo.com"})
        socket.getaddrinfo("API.open-meteo.com.", 443)
        assert seen == ["API.open-meteo.com."]
        for host in ("example.com", "169.254.169.254", "", b"evil.example"):
            with pytest.raises(egress.EgressBlocked):
                socket.getaddrinfo(host, 443)
        assert seen == ["API.open-meteo.com."]
    finally:
        egress.uninstall()
    assert egress.installed() is None


def test_the_guard_covers_every_allowlisted_fetch_host_and_nothing_else():
    hosts = egress.allowlisted_hosts()
    assert "api.open-meteo.com" in hosts and "elevation.nationalmap.gov" in hosts
    assert "api.modal.com" not in hosts and "www.google.com" not in hosts


def test_a_guarded_child_process_cannot_resolve_an_unlisted_host():
    code = ("import socket; from naigos.pipeline import egress; egress.install(); "
            "import urllib.request\n"
            "try:\n urllib.request.urlopen('https://example.com', timeout=5)\n"
            "except Exception as e:\n print(type(e).__name__, 'refused' in str(e))\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                         timeout=60)
    assert "True" in out.stdout, out.stdout + out.stderr


def test_snapshot_build_entry_installs_the_guard_before_research_imports():
    src = (REPO / "naigos" / "pipeline" / "snapshot_build.py").read_text()
    assert src.index("egress.install()") < src.index("from naigos.research import")


# --- native (GDAL) network and the bootstrap seed ---------------------------------------


def test_the_guarded_child_turns_gdal_http_off(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["env"] = kw["env"]
        (tmp_path / ".build_result.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(snapshot.subprocess, "run", fake_run)
    snapshot.run_research_subprocess(staging=tmp_path, aoi="owens_valley", skip_flights=True,
                                     flight_snapshots=1, timeout_s=10)
    assert seen["env"]["GDAL_HTTP_PROXY"] == "127.0.0.1:9"
    assert "NAIGOS_CACHE_DIR" not in seen["env"]


def _two_aoi_local_cache(root):
    write_research_tree(root, "front_range")
    write_research_tree(root, "owens_valley")
    return root / "cache", root / "components"


def test_a_seed_takes_one_aoi_from_a_local_cache_and_validates(tmp_path):
    cache_dir, comp_dir = _two_aoi_local_cache(tmp_path / "local")
    dest = tmp_path / "seed"
    assert snapshot.prepare_seed(cache_dir, comp_dir, "owens_valley", dest) == []
    keys = json.loads((dest / "cache" / "manifest.json").read_text())
    assert keys and not any("front_range" in k for k in keys)
    assert not (dest / "components" / "aoi" / "front_range").exists()


def test_an_invalid_local_cache_is_refused_before_upload(tmp_path):
    cache_dir, comp_dir = _two_aoi_local_cache(tmp_path / "local")
    next((cache_dir / "flights").iterdir()).write_bytes(b"tampered")
    problems = snapshot.prepare_seed(cache_dir, comp_dir, "owens_valley", tmp_path / "seed")
    assert any("sha256 mismatch" in p for p in problems)
    assert snapshot.prepare_seed(cache_dir, comp_dir, "tehran_basin", tmp_path / "x")[0].endswith("first")


def test_a_published_seed_bootstraps_the_chain(tmp_path):
    from _pipeline_fixtures import Harness
    from naigos.pipeline import admin

    h = Harness(tmp_path / "vol")
    cache_dir, comp_dir = _two_aoi_local_cache(tmp_path / "local")
    tree = tmp_path / "seed"
    assert snapshot.prepare_seed(cache_dir, comp_dir, "owens_valley", tree) == []
    sid = snapshot.seed_id(snapshot.content_digest(tree)["sha256"], h.svc.code, now=h.clock())
    shutil.copytree(tree, h.lay.staging_dir(sid, 1))  # what `pipeline.py seed` uploads
    out = admin.handle(h.svc, "publish-seed", {"snapshot_id": sid, "aoi": "owens_valley"})
    assert out["origin"] == "operator-seed"
    assert snapshot.verify_completed(h.lay, sid) == []
    # The seed is a normal parent: the next scheduled snapshot copies its DEM
    # instead of fetching one, and training runs on it.
    h.clock.advance(days=1)
    h.tick("snapshot")
    h.drain()
    new = [s for s in h.lay.snapshot_ids() if s != sid]
    rec = json.loads(h.lay.snapshot_record(new[0]).read_text())
    assert rec["parents"]["snapshot_id"] == sid
    # ...and a second seed is refused once the chain exists.
    shutil.copytree(tree, h.lay.staging_dir(SID, 1))
    with pytest.raises(snapshot.SnapshotError, match="bootstrapping"):
        admin.handle(h.svc, "publish-seed", {"snapshot_id": SID, "aoi": "owens_valley"})
    with pytest.raises(admin.AdminError, match="trains on"):
        admin.handle(h.svc, "publish-seed", {"snapshot_id": SID, "aoi": "front_range"})
