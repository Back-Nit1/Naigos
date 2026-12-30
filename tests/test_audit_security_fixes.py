"""Regression tests for security, SSRF, RCE, XSS, path-traversal, and planner fixes."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from naigos.data import theatre as theatre_mod
from naigos.demo import physics_urban as pu
from naigos.demo import terrain_detail, viewer
from naigos.pipeline import egress
from naigos.planner import assets as planner_assets
from naigos.planner import dataset as planner_dataset
from naigos.planner import intents as planner_intents
from naigos.planner import qwen as planner_qwen
from naigos.research import allowlist, cache, roots, spec
from naigos.research.sources import flights, urban_physics
from naigos.trajectory import TrajectoryWriter
from naigos.trajectory.schema import (
    TERMINATION_CAUSES,
    DatasetMetadata,
    PolicyIdentity,
    Provenance,
    default_trajectory_schema,
)


# ---------------------------------------------------------------------------
# 1. SSRF & Allowlist & Egress Hardening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://evil.com\\@api.open-meteo.com/v1/forecast",
        "https://api.open-meteo.com\\@evil.com/v1/forecast",
        "https://user:pass@api.open-meteo.com/v1/forecast",
        "https://user@api.open-meteo.com/v1/forecast",
        "https://api.open-meteo.com:8443/v1/forecast",
        "https://api.open-meteo.com:80/v1/forecast",
        "https://api.open-meteo.com:notaport/v1/forecast",
        "https://api.open-meteo.com/v1/forecast\r\nX-Injected: 1",
        "https://api.open-meteo.com/v1/forecast?a=1 b=2",
        "http://api.open-meteo.com/v1/forecast",
        "",
    ],
)
def test_check_url_rejects_parser_differentials_userinfo_and_ports(bad_url):
    with pytest.raises(allowlist.SourceNotAllowed):
        allowlist.check_url(bad_url, "open_meteo")


def test_check_url_accepts_canonical_https_and_explicit_443():
    assert allowlist.check_url("https://api.open-meteo.com/v1/forecast", "open_meteo").key == "open_meteo"
    assert allowlist.check_url("https://api.open-meteo.com:443/v1/forecast", "open_meteo").key == "open_meteo"


class _FakeResponse:
    def __init__(self, status_code: int, *, headers=None, content: bytes = b"{}", url: str = ""):
        self.status_code = status_code
        self.headers = headers or {}
        self.content = content
        self.url = url
        self.closed = False

    def close(self):
        self.closed = True

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return json.loads(self.content)


@pytest.mark.parametrize(
    "redirect_target",
    [
        "https://evil.example/steal",
        "http://api.open-meteo.com/v1/forecast",
        "http://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/admin",
        "https://evil.com\\@api.open-meteo.com/v1",
    ],
)
def test_checked_request_and_cache_fetch_block_disallowed_redirects(tmp_path, monkeypatch, redirect_target):
    import requests

    seen_allow_redirects = []

    def fake_get(url, **kwargs):
        seen_allow_redirects.append(kwargs.get("allow_redirects"))
        return _FakeResponse(302, headers={"location": redirect_target}, url=url)

    monkeypatch.setattr(requests, "get", fake_get)
    with roots.research_roots(cache_dir=tmp_path / "cache", components_dir=tmp_path / "comp"):
        with pytest.raises(allowlist.SourceNotAllowed):
            cache.fetch(
                "test/redirect",
                "open_meteo",
                "https://api.open-meteo.com/v1/forecast",
                "atmosphere/test.json",
            )
    assert seen_allow_redirects == [False]


def test_checked_request_follows_allowlisted_https_redirect_and_caps_hops(monkeypatch):
    import requests

    calls = []

    def fake_get(url, **kwargs):
        calls.append(("GET", url, kwargs.get("allow_redirects"), kwargs.get("params")))
        if len(calls) == 1:
            return _FakeResponse(302, headers={"location": "https://api.open-meteo.com/v1/final"}, url=url)
        return _FakeResponse(200, content=b'{"ok":true}', url=url)

    monkeypatch.setattr(requests, "get", fake_get)
    resp = allowlist.checked_request(
        "GET", "https://open-meteo.com/v1/start", "open_meteo", params={"a": "1"}
    )
    assert resp.status_code == 200
    assert calls == [
        ("GET", "https://open-meteo.com/v1/start", False, {"a": "1"}),
        ("GET", "https://api.open-meteo.com/v1/final", False, None),
    ]

    # Infinite redirect loop must terminate with SourceNotAllowed
    monkeypatch.setattr(
        requests,
        "get",
        lambda u, **k: _FakeResponse(302, headers={"location": "https://api.open-meteo.com/loop"}, url=u),
    )
    with pytest.raises(allowlist.SourceNotAllowed, match="too many redirects"):
        allowlist.checked_request("GET", "https://api.open-meteo.com/loop", "open_meteo", max_redirects=2)


def test_flights_and_urban_physics_reject_disallowed_redirects(tmp_path, monkeypatch):
    import requests

    monkeypatch.setattr(
        requests,
        "get",
        lambda u, **k: _FakeResponse(302, headers={"location": "http://169.254.169.254/"}, url=u),
    )
    monkeypatch.setattr(
        requests,
        "head",
        lambda u, **k: _FakeResponse(302, headers={"location": "http://169.254.169.254/"}, url=u),
    )
    with roots.research_roots(cache_dir=tmp_path / "cache", components_dir=tmp_path / "comp"):
        with pytest.raises(allowlist.SourceNotAllowed):
            flights.sample_states(n_snapshots=1, interval_s=0.0, force=True)
        with pytest.raises(allowlist.SourceNotAllowed):
            urban_physics.ept_last_modified("NY_NewYorkCity")


@pytest.mark.parametrize(
    "bad_ip",
    [
        "127.0.0.1",
        "10.0.0.5",
        "172.16.12.3",
        "192.168.1.10",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "::1",
        "fe80::1",
        "fe80::1%eth0",
        "fc00::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
    ],
)
def test_egress_guard_blocks_non_global_resolved_ips(monkeypatch, bad_ip):
    monkeypatch.setattr(socket, "getaddrinfo", socket.getaddrinfo)
    family = socket.AF_INET6 if ":" in bad_ip else socket.AF_INET
    fake_entry = (family, socket.SOCK_STREAM, 6, "", (bad_ip, 443))
    monkeypatch.setattr(egress, "_ORIGINAL_GETADDRINFO", lambda host, *a, **k: [fake_entry])
    try:
        egress.install(frozenset({"api.open-meteo.com"}))
        with pytest.raises(egress.EgressBlocked, match="disallowed non-global IP"):
            socket.getaddrinfo("api.open-meteo.com", 443)
    finally:
        egress.uninstall()


def test_egress_guard_allows_global_resolved_ips(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", socket.getaddrinfo)
    entries = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700:4700::1111", 443, 0, 0)),
    ]
    monkeypatch.setattr(egress, "_ORIGINAL_GETADDRINFO", lambda host, *a, **k: entries)
    try:
        egress.install(frozenset({"api.open-meteo.com"}))
        assert socket.getaddrinfo("api.open-meteo.com", 443) == entries
    finally:
        egress.uninstall()


# ---------------------------------------------------------------------------
# 2. Planner Adapter/Model RCE & Waypoint/Dataset Fixes
# ---------------------------------------------------------------------------


def _write_adapter(root: Path, file_map: dict[str, bytes]) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    spec_doc = planner_assets.load_spec()
    files = []
    for name, payload in sorted(file_map.items()):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        files.append({
            "name": name,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        })
    manifest = {
        "schema": "naigos.qwen-planner-adapter/1",
        "base": {"repo_id": spec_doc["repo_id"], "revision": spec_doc["revision"]},
        "files": files,
        "content_sha256": hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    (root / "naigos_training_manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_verify_adapter_dir_blocks_extra_files_pickle_extensions_and_traversal(tmp_path):
    clean = tmp_path / "clean"
    _write_adapter(clean, {"adapter_config.json": b"{}", "adapter_model.safetensors": b"safe"})
    assert planner_qwen.verify_adapter_dir(clean)["schema"] == "naigos.qwen-planner-adapter/1"

    # Extra unpinned pickle file dropped alongside verified files
    extra = tmp_path / "extra"
    _write_adapter(extra, {"adapter_config.json": b"{}", "adapter_model.safetensors": b"safe"})
    (extra / "adapter_model.bin").write_bytes(b"pickle-payload")
    with pytest.raises(planner_qwen.QwenPlannerError, match="unexpected extra files"):
        planner_qwen.verify_adapter_dir(extra)

    # Unexpected subdirectory
    sub = tmp_path / "subdir"
    _write_adapter(sub, {"adapter_config.json": b"{}", "adapter_model.safetensors": b"safe"})
    (sub / "nested").mkdir()
    with pytest.raises(planner_qwen.QwenPlannerError, match="unexpected extra files"):
        planner_qwen.verify_adapter_dir(sub)

    # Self-rehashed manifest referencing disallowed extensions (.bin, .pt, .pth, .pkl, .py)
    for bad_name in ("adapter_model.bin", "weights.pt", "weights.pth", "evil.pkl", "hook.py"):
        bad_dir = tmp_path / f"bad_{bad_name.replace('.', '_')}"
        _write_adapter(bad_dir, {"adapter_config.json": b"{}", bad_name: b"payload"})
        with pytest.raises(planner_qwen.QwenPlannerError, match="disallowed adapter artifact extension"):
            planner_qwen.verify_adapter_dir(bad_dir)

    # Path traversal in manifest filename
    trav = tmp_path / "trav"
    outside = tmp_path / "outside.json"
    outside.write_bytes(b"{}")
    spec_doc = planner_assets.load_spec()
    trav.mkdir()
    files = [{"name": "../outside.json", "bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}]
    manifest = {
        "schema": "naigos.qwen-planner-adapter/1",
        "base": {"repo_id": spec_doc["repo_id"], "revision": spec_doc["revision"]},
        "files": files,
        "content_sha256": hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    (trav / "naigos_training_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(planner_qwen.QwenPlannerError, match="unsafe adapter artifact filename"):
        planner_qwen.verify_adapter_dir(trav)


def test_verify_model_dir_blocks_extra_files_and_bad_extensions(tmp_path, monkeypatch):
    fake_files = {"config.json": b"{}", "model.safetensors": b"weights", "LICENSE": b"Apache"}
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    rows = []
    for name, payload in fake_files.items():
        (model_dir / name).write_bytes(payload)
        rows.append({"name": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
    fake_spec = {
        "schema": "naigos.planner-model-assets/1",
        "repo_id": "Qwen/Qwen3-0.6B-Base",
        "revision": "0" * 40,
        "files": rows,
    }
    monkeypatch.setattr(planner_assets, "load_spec", lambda: fake_spec)
    assert planner_assets.verify_model_dir(model_dir)["files"] == 3

    # Dropping an unpinned pytorch_model.bin must fail
    (model_dir / "pytorch_model.bin").write_bytes(b"pickle")
    with pytest.raises(planner_assets.ModelAssetError, match="unexpected extra files"):
        planner_assets.verify_model_dir(model_dir)
    (model_dir / "pytorch_model.bin").unlink()

    # Disallowed extension even if listed in spec
    bad_spec = dict(fake_spec, files=[*rows, {"name": "evil.pkl", "bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}])
    (model_dir / "evil.pkl").write_bytes(b"x")
    monkeypatch.setattr(planner_assets, "load_spec", lambda: bad_spec)
    with pytest.raises(planner_assets.ModelAssetError, match="disallowed model asset extension"):
        planner_assets.verify_model_dir(model_dir)


def test_fetch_model_enforces_timeout_and_https_only_redirects(tmp_path, monkeypatch):
    seen_timeouts = []
    fake_payload = b"{}"
    fake_spec = {
        "schema": "naigos.planner-model-assets/1",
        "repo_id": "Qwen/Qwen3-0.6B-Base",
        "revision": "0" * 40,
        "files": [{"name": "config.json", "bytes": len(fake_payload), "sha256": hashlib.sha256(fake_payload).hexdigest()}],
    }
    monkeypatch.setattr(planner_assets, "load_spec", lambda: fake_spec)

    class _FakeResp:
        def __init__(self, data: bytes):
            self._data = data
            self._done = False

        def read(self, _n=-1):
            if self._done:
                return b""
            self._done = True
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeOpener:
        def open(self, url, timeout=None):
            seen_timeouts.append(timeout)
            return _FakeResp(fake_payload)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: _FakeOpener())
    planner_assets.fetch_model(tmp_path / "m")
    assert seen_timeouts == [planner_assets.FETCH_TIMEOUT_S]

    handler = planner_assets._HttpsOnlyRedirectHandler()
    with pytest.raises(planner_assets.ModelAssetError, match="non-HTTPS redirect"):
        handler.redirect_request(None, None, 302, "Found", {}, "http://169.254.169.254/")


def test_route_waypoint_clamps_high_altitude_intents_above_high_terrain():
    pos = np.array([10_000.0, 10_000.0, 4_500.0])
    primary = np.array([50_000.0, 10_000.0, 4_500.0])
    bounds = [0.0, 100_000.0, 0.0, 100_000.0]

    for label in ("C", "F", "I"):
        wp_high = planner_intents.route_waypoint(pos, primary, bounds, label, target_ground_m=4_400.0)
        assert float(wp_high[2]) >= 4_400.0 + planner_intents.MIN_WAYPOINT_CLEARANCE_M

    # Low terrain preserves nominal 4000 m AMSL
    wp_low = planner_intents.route_waypoint(pos, primary, bounds, "F", target_ground_m=600.0)
    assert float(wp_low[2]) == pytest.approx(4_000.0)


def _write_synthetic_trajectory(root: Path, *, agl_m: float, amsl_m: float, end_step: int | None, end_kind: str = "reached") -> Path:
    n_steps = 40
    n_agents = 1
    ceiling_m = 12_000.0
    schema = default_trajectory_schema(
        n_agents=n_agents, ego_features=10, threat_slots=2, threat_features=10,
        friend_slots=1, friend_features=7,
    )
    meta = DatasetMetadata(
        dataset_id="planner-label-test",
        created_at="2026-01-01T00:00:00Z",
        schema=schema,
        provenance=Provenance(
            theatre="tehran_basin",
            route="test",
            scenario="high-ridge",
            seed=1,
            code_commit="0" * 40,
            code_dirty=False,
            environment_configuration={"env": {"airframe": {"ceiling": ceiling_m}}},
            policy=PolicyIdentity("test-pol", "scripted", "numpy"),
        ),
    )

    ego = np.zeros((n_steps, n_agents, 10), dtype=np.float32)
    ego[:, 0, 1] = amsl_m / ceiling_m
    ego[:, 0, 2] = agl_m / 5_000.0

    actions = np.zeros((n_steps, n_agents, 3), dtype=np.float32)
    alive = np.ones((n_steps, n_agents), dtype=bool)
    reached = np.zeros((n_steps, n_agents), dtype=bool)
    causes = np.zeros((n_steps, n_agents), dtype=np.uint8)
    arrived = np.zeros((n_steps, n_agents), dtype=np.float32)
    shotdown = np.zeros((n_steps, n_agents), dtype=np.float32)
    loss_cost = np.zeros((n_steps, n_agents), dtype=np.float32)

    if end_step is not None:
        if end_kind == "reached":
            arrived[end_step, 0] = 1.0
            reached[end_step:, 0] = True
            causes[end_step, 0] = TERMINATION_CAUSES["reached"]
        else:
            shotdown[end_step, 0] = 1.0
            alive[end_step:, 0] = False
            causes[end_step, 0] = TERMINATION_CAUSES["shot_down"]
            loss_cost[end_step, 0] = 1.0

    chunk = {
        "episode/id": np.zeros((n_steps,), dtype=np.uint64),
        "step/index": np.arange(n_steps, dtype=np.uint32),
        "observation/ego": ego,
        "observation/threats": np.zeros((n_steps, n_agents, 2, 10), dtype=np.float32),
        "observation/threat_mask": np.zeros((n_steps, n_agents, 2), dtype=bool),
        "observation/friends": np.zeros((n_steps, n_agents, 1, 7), dtype=np.float32),
        "observation/friend_mask": np.zeros((n_steps, n_agents, 1), dtype=bool),
        "action/requested": actions,
        "action/executed": actions,
        "cbf/feasible": np.ones((n_steps, n_agents), dtype=bool),
        "cbf/intervention_l2": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/progress": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/exposure": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/lock_level": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/envelope_dwell": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/arrived": arrived,
        "reward/shotdown": shotdown,
        "reward/fuel_used": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/g_excess": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/terrain_violation": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/ceiling_violation": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/stall_violation": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/bounds_violation": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/out_of_fuel": np.zeros((n_steps, n_agents), dtype=np.float32),
        "reward/edge_proximity": np.zeros((n_steps, n_agents), dtype=np.float32),
        "constraint_cost/aircraft_loss": loss_cost,
        "status/alive": alive,
        "status/reached": reached,
        "status/reset": np.arange(n_steps) == 0,
        "status/termination_cause": causes,
        "resource/fuel_before": np.full((n_steps, n_agents), 100.0, dtype=np.float32),
        "resource/fuel_after": np.full((n_steps, n_agents), 100.0, dtype=np.float32),
    }
    with TrajectoryWriter(root, meta) as writer:
        writer.append(chunk)
    return root


def test_derive_behavior_labels_fixes_high_terrain_altitude_and_filters_post_termination(tmp_path):
    # 300 m AGL over 3700 m terrain -> 4000 m AMSL; must label as low AGL (D: center, agl_0.2km), NOT F (amsl_4.0km)
    low_high_terrain = _write_synthetic_trajectory(
        tmp_path / "traj_low_ridge", agl_m=300.0, amsl_m=4_000.0, end_step=24, end_kind="reached"
    )
    out_low = tmp_path / "labels_low.jsonl"
    planner_dataset.derive_behavior_labels(
        [low_high_terrain], out_low, split="train", stride=2, horizon=4, successful_only=True
    )
    rows = [json.loads(line) for line in out_low.read_text().splitlines()]
    assert rows, "expected active pre-arrival windows"
    assert all(r["label"] == "D" for r in rows), f"expected low-AGL label 'D', got {[r['label'] for r in rows]}"
    # No post-arrival anchors (end_step=24 with horizon=4 => max anchor is 20)
    assert max(r["step_index"] for r in rows) <= 20

    # High transit (2200 m AGL over 3700 m terrain -> 5900 m AMSL) labels as F (center, amsl_4.0km)
    high_transit = _write_synthetic_trajectory(
        tmp_path / "traj_high_transit", agl_m=2_200.0, amsl_m=5_900.0, end_step=None
    )
    out_high = tmp_path / "labels_high.jsonl"
    planner_dataset.derive_behavior_labels(
        [high_transit], out_high, split="train", stride=4, horizon=4, successful_only=False
    )
    high_rows = [json.loads(line) for line in out_high.read_text().splitlines()]
    assert high_rows and all(r["label"] == "F" for r in high_rows)

    # Early death at step 18: no post-death anchors may be emitted
    dead_traj = _write_synthetic_trajectory(
        tmp_path / "traj_dead", agl_m=300.0, amsl_m=4_000.0, end_step=18, end_kind="shot_down"
    )
    with pytest.raises(planner_dataset.PlannerDatasetError, match="no behavior windows"):
        planner_dataset.derive_behavior_labels(
            [dead_traj], tmp_path / "labels_dead.jsonl", split="train", stride=1, horizon=4, successful_only=False
        )


# ---------------------------------------------------------------------------
# 3. Viewer, Cache, Spec, Theatre & Path Hardening
# ---------------------------------------------------------------------------


def test_viewer_script_json_escapes_script_breakout_sequences():
    payload = {"note": "</script><script>alert(1)</script>&<!--"}
    encoded = viewer._safe_script_json(payload)
    assert "</script>" not in encoded.lower()
    assert "<" not in encoded and ">" not in encoded and "&" not in encoded
    assert json.loads(encoded) == payload


def test_viewer_static_handler_serves_only_target_file_without_directory_listing(tmp_path):
    target = tmp_path / "demo.html"
    sibling = tmp_path / "secret.txt"
    target.write_text("<html>ok</html>", encoding="utf-8")
    sibling.write_text("TOP_SECRET", encoding="utf-8")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), viewer.make_static_handler(target))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/demo.html", timeout=5) as r:
            assert r.status == 200 and r.read() == b"<html>ok</html>"
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            body = r.read()
            assert r.status == 200 and body == b"<html>ok</html>" and b"secret.txt" not in body
        for blocked in ("/secret.txt", "/../secret.txt", "/%2e%2e/secret.txt", "/nonexistent"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(base + blocked, timeout=5)
            assert exc_info.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_cache_and_spec_enforce_path_containment_and_sha256_integrity(tmp_path):
    with roots.research_roots(cache_dir=tmp_path / "cache", components_dir=tmp_path / "comp"):
        with pytest.raises(ValueError, match="unsafe"):
            cache.record("k", "ourairports", "https://ourairports.com/a", "../escape.bin", b"x")
        with pytest.raises(ValueError, match="unsafe"):
            cache.record("k", "ourairports", "https://ourairports.com/a", str(tmp_path / "abs.bin"), b"x")

        art = cache.record("k/ok", "ourairports", "https://ourairports.com/a", "sub/ok.bin", b"good")
        assert cache.get_artifact("k/ok") == art

        # Tampering with cached bytes on disk must fail SHA-256 verification on read
        art.abs_path.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="sha256 verification"):
            cache.get_artifact("k/ok")

        # Component/AOI traversal must be refused
        for bad in ("../escape", "a/b", "..\\escape", "."):
            with pytest.raises(ValueError, match="unsafe"):
                spec.load_component(bad)
            with pytest.raises(ValueError, match="unsafe"):
                spec.component_dir(bad)
            with pytest.raises(ValueError, match="unsafe"):
                spec.snapshot_aoi(bad)


def test_terrain_detail_and_theatre_reject_cache_escape_paths(tmp_path, monkeypatch):
    outside_tif = tmp_path / "outside.tif"
    outside_tif.write_bytes(b"tif")
    outside_npz = tmp_path / "outside.npz"
    outside_npz.write_bytes(b"npz")

    comp_dir = tmp_path / "comp"
    (comp_dir / "aoi" / "demo_aoi").mkdir(parents=True)
    bad_comp = {
        "cached_artifacts": [
            {"path": "../outside.tif"},
            {"path": "../outside.npz"},
        ]
    }
    (comp_dir / "aoi" / "demo_aoi" / "data.terrain_dem.json").write_text(json.dumps(bad_comp))

    with roots.research_roots(cache_dir=tmp_path / "cache", components_dir=comp_dir):
        assert terrain_detail.source_for("demo_aoi") is None
        with pytest.raises(ValueError, match="unsafe"):
            theatre_mod._dem_artifact("demo_aoi")


def test_physics_urban_no_paths_strips_windows_and_posix_paths():
    win_exc = RuntimeError(r"failed to open C:\Users\Alice\Naigos\data_cache\urban\payload.bin")
    unc_exc = RuntimeError(r"missing \\fileserver\share\naigos\payload.bin")
    posix_exc = RuntimeError("failed to open /Users/alice/Naigos/data_cache/payload.bin")

    assert "Users" not in pu._no_paths(win_exc) and "C:" not in pu._no_paths(win_exc)
    assert "<path>" in pu._no_paths(win_exc)
    assert "fileserver" not in pu._no_paths(unc_exc) and "<path>" in pu._no_paths(unc_exc)
    assert "/Users" not in pu._no_paths(posix_exc) and "<path>" in pu._no_paths(posix_exc)
