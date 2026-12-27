"""Windows compatibility regression tests.

Covers:
1. ``FileLeaseStore`` file locking, renewal, release, and thread contention on
   Windows (using ``msvcrt.locking``) as well as POSIX (``fcntl.flock``).
2. ``publish_dynamic_checkpoint`` and ``resolve_dynamic_checkpoint`` both under
   native OS symlink permissions and under simulated ``WinError 1314`` symlink
   denial, plus cross-platform relative path separators in ``latest.json``.
3. ``scripts/run_tehran_live.sh`` Python discovery (``.venv/Scripts/python.exe``
   fallback when ``.venv/bin/python`` is absent) and ``PYTHONUTF8=1`` export.
4. UTF-8 decoding of ``cesium.html`` in ``tests/test_urban_theme_page.py`` even
   when Python runs with ``PYTHONUTF8=0`` (cp1252 on Windows).
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from naigos.pipeline import layout, leases
from naigos.rl import checkpoint as ckpt

REPO = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 12, 27, 8, 0, tzinfo=timezone.utc)


def _make_fake_orbax_ckpt(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "_METADATA").write_text("{}\n", encoding="utf-8")
    return path


def _find_bash() -> str | None:
    bash = shutil.which("bash")
    if bash:
        return bash
    if os.name == "nt":
        for candidate in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if Path(candidate).is_file():
                return candidate
    return None


# --- 1. FileLeaseStore on Windows / POSIX -----------------------------------


def test_file_lease_store_acquire_renew_release_and_token_guards(tmp_path):
    now = [T0]
    store = leases.FileLeaseStore(tmp_path / "locks")
    mgr = leases.LeaseManager(store, now=lambda: now[0])
    key = "candidate:c-20261227-manual-0123456789ab"

    lease = mgr.acquire(key, "win-worker-1")
    assert store.get(key)["token"] == lease.token

    # Second writer cannot acquire while held.
    with pytest.raises(leases.LeaseHeld):
        mgr.acquire(key, "win-worker-2")

    # Renew (heartbeat) updates timestamp and fields under the lock.
    now[0] = T0 + timedelta(seconds=30)
    mgr.heartbeat(lease, call_id="fc-win-1", note="ok")
    rec = store.get(key)
    assert rec["call_id"] == "fc-win-1"
    assert rec["note"] == "ok"
    assert rec["heartbeat_utc"] != lease.acquired_utc

    # Wrong token cannot replace or delete.
    assert store.replace(key, {**rec, "owner": "intruder"}, expected_token="wrong") is False
    store.delete(key, expected_token="wrong")
    assert store.get(key)["token"] == lease.token

    # Release and re-acquire cleanly.
    mgr.release(lease)
    assert store.get(key) is None
    reacquired = mgr.acquire(key, "win-worker-2")
    assert reacquired.token != lease.token
    mgr.release(reacquired)
    assert store.get(key) is None


def test_file_lease_store_locked_mutual_exclusion_under_contention(tmp_path):
    store = leases.FileLeaseStore(tmp_path / "locks")
    key = "candidate:c-20261227-manual-abcdef012345"
    n_threads = 8
    rounds = 6
    barrier = threading.Barrier(n_threads)
    in_cs = 0
    max_in_cs = 0
    completed = 0
    errors: list[Exception] = []

    def worker():
        nonlocal in_cs, max_in_cs, completed
        barrier.wait()
        for _ in range(rounds):
            try:
                with store._locked(key):
                    in_cs += 1
                    if in_cs > max_in_cs:
                        max_in_cs = in_cs
                    time.sleep(0.002)
                    completed += 1
                    in_cs -= 1
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

    t0 = time.monotonic()
    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - t0

    assert errors == []
    assert completed == n_threads * rounds
    assert max_in_cs == 1, "two threads entered _locked() concurrently"
    # With LK_NBLCK retry (vs LK_LOCK's 1 s sleep), 48 short critical sections
    # finish well under 5 seconds even on loaded Windows runners.
    assert elapsed < 5.0, f"_locked contention took too long ({elapsed:.2f}s)"


def test_file_lease_store_concurrent_heartbeat_read_and_clear(tmp_path):
    store = leases.FileLeaseStore(tmp_path / "locks")
    mgr = leases.LeaseManager(store)
    key = "candidate:c-20261227-manual-fedcba987654"
    lease = mgr.acquire(key, "beat-worker")

    stop = threading.Event()
    errors: list[Exception] = []

    def reader():
        while not stop.is_set():
            try:
                rec = store.get(key)
                if rec is not None and rec.get("unreadable"):
                    errors.append(RuntimeError(f"saw unreadable record: {rec}"))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

    t = threading.Thread(target=reader)
    t.start()
    try:
        for i in range(25):
            mgr.heartbeat(lease, note=f"beat-{i}")
        removed = mgr.force_clear(key)
        assert removed is not None and removed["token"] == lease.token
        with pytest.raises(leases.LeaseLost):
            mgr.heartbeat(lease)
    finally:
        stop.set()
        t.join(timeout=5)

    assert errors == []


# --- 2. Dynamic checkpoint symlink fallback & cross-platform paths ----------


def test_publish_dynamic_checkpoint_real_os_roundtrip(tmp_path):
    dest = tmp_path / "checkpoints"
    c1 = _make_fake_orbax_ckpt(dest / "ckpt_000010")
    c2 = _make_fake_orbax_ckpt(dest / "ckpt_000020")
    (dest / "theatre.json").write_text('{"aoi": "tehran_basin"}\n', encoding="utf-8")

    ptr1 = ckpt.publish_dynamic_checkpoint(c1, dest, meta={"iter": 10})
    assert ptr1.exists()
    assert ckpt.resolve_dynamic_checkpoint("auto", search_roots=(dest,)) == c1.resolve()
    assert ckpt.resolve_dynamic_checkpoint("latest", search_roots=(dest,)) == c1.resolve()
    assert ckpt.resolve_dynamic_checkpoint(None, search_roots=(dest,)) == c1.resolve()

    ptr2 = ckpt.publish_dynamic_checkpoint(c2, dest, meta={"iter": 20}, prune_stale=True)
    assert ptr2.exists()
    assert ckpt.resolve_dynamic_checkpoint("auto", search_roots=(dest,)) == c2.resolve()
    assert not c1.exists()
    assert c2.exists()
    assert (dest / "theatre.json").exists()
    assert (dest / "latest.json").is_file()


def test_publish_dynamic_checkpoint_symlink_winerror_1314_fallback(tmp_path, monkeypatch):
    dest = tmp_path / "checkpoints"
    stale_1 = _make_fake_orbax_ckpt(dest / "ckpt_000001")
    nested_1 = _make_fake_orbax_ckpt(dest / "runs" / "ckpt_000010")
    active = _make_fake_orbax_ckpt(dest / "ckpt_000020")
    (dest / "theatre.json").write_text('{"aoi": "tehran_basin"}\n', encoding="utf-8")

    def deny_symlink(*args, **kwargs):
        err = OSError(1314, "A required privilege is not held by the client")
        err.winerror = 1314
        raise err

    monkeypatch.setattr(os, "symlink", deny_symlink)

    # First publish nested checkpoint under simulated WinError 1314.
    ptr = ckpt.publish_dynamic_checkpoint(nested_1, dest, meta={"iter": 10})
    assert ptr == nested_1.resolve()
    assert not (dest / "latest").exists()
    assert not (dest / "latest").is_symlink()
    assert not list(dest.glob(".latest.*.tmp"))

    meta_doc = json.loads((dest / "latest.json").read_text(encoding="utf-8"))
    assert meta_doc["checkpoint"] == "runs/ckpt_000010"
    assert "\\" not in meta_doc["checkpoint"]
    assert ckpt.resolve_dynamic_checkpoint("auto", search_roots=(dest,)) == nested_1.resolve()
    assert ckpt.resolve_dynamic_checkpoint("latest", search_roots=(dest,)) == nested_1.resolve()
    assert ckpt.resolve_dynamic_checkpoint(None, search_roots=(dest,)) == nested_1.resolve()

    # Verify any pre-existing stale `latest` symlink is removed when symlink fails.
    unlinked: list[Path] = []
    orig_is_symlink = Path.is_symlink
    orig_unlink = Path.unlink
    pointer_path = (dest / "latest").resolve()

    def fake_is_symlink(self: Path) -> bool:
        if self.resolve() == pointer_path:
            return True
        return orig_is_symlink(self)

    def fake_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.resolve() == pointer_path:
            unlinked.append(self)
            return
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    monkeypatch.setattr(Path, "unlink", fake_unlink)

    ptr2 = ckpt.publish_dynamic_checkpoint(active, dest, meta={"iter": 20}, prune_stale=True)
    assert ptr2 == active.resolve()
    assert len(unlinked) == 1, "stale `latest` symlink must be unlinked on fallback"

    # Restore Path methods before asserting on disk state.
    monkeypatch.setattr(Path, "is_symlink", orig_is_symlink)
    monkeypatch.setattr(Path, "unlink", orig_unlink)

    assert ckpt.resolve_dynamic_checkpoint("auto", search_roots=(dest,)) == active.resolve()
    assert not stale_1.exists()
    assert active.exists()
    assert (dest / "theatre.json").exists()


def test_resolve_dynamic_checkpoint_accepts_windows_and_posix_separators(tmp_path):
    dest = tmp_path / "checkpoints"
    nested = _make_fake_orbax_ckpt(dest / "nested" / "ckpt_000005")

    for recorded in ("nested\\ckpt_000005", "nested/ckpt_000005"):
        (dest / "latest.json").write_text(
            json.dumps({"checkpoint": recorded}), encoding="utf-8"
        )
        assert ckpt.resolve_dynamic_checkpoint("auto", search_roots=(dest,)) == nested.resolve()
        assert ckpt._resolve_pointer_target(recorded, dest) == nested.resolve()


# --- 3. scripts/run_tehran_live.sh Python discovery & UTF-8 -----------------


def test_run_tehran_live_script_contains_windows_fallback_and_utf8():
    script = (REPO / "scripts" / "run_tehran_live.sh").read_text(encoding="utf-8")
    assert '.venv/bin/python' in script
    assert '.venv/Scripts/python.exe' in script
    assert 'export PYTHONUTF8=1' in script


def test_run_tehran_live_script_python_discovery_fallback(tmp_path):
    bash = _find_bash()
    if bash is None:
        pytest.skip("bash not available on this host")

    src_script = REPO / "scripts" / "run_tehran_live.sh"
    syntax = subprocess.run([bash, "-n", str(src_script)], capture_output=True, text=True, timeout=15)
    assert syntax.returncode == 0, syntax.stderr

    def make_stub(path: Path, tag: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f'#!/usr/bin/env bash\nprintf "TAG={tag}|UTF8=${{PYTHONUTF8:-unset}}|ARGS=%s\\n" "$*"\n',
            encoding="utf-8",
            newline="\n",
        )
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    # Case 1: Only Windows venv layout (.venv/Scripts/python.exe) exists.
    repo1 = tmp_path / "win_venv"
    (repo1 / "scripts").mkdir(parents=True)
    shutil.copyfile(src_script, repo1 / "scripts" / "run_tehran_live.sh")
    make_stub(repo1 / ".venv" / "Scripts" / "python.exe", "win-venv")

    env1 = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
    res1 = subprocess.run(
        [bash, str(repo1 / "scripts" / "run_tehran_live.sh"), "--port", "9876"],
        capture_output=True,
        text=True,
        env=env1,
        timeout=15,
    )
    assert res1.returncode == 0, res1.stderr
    assert "TAG=win-venv|UTF8=1|" in res1.stdout
    assert "--aoi tehran_basin" in res1.stdout
    assert "--checkpoint auto" in res1.stdout
    assert "--port 9876" in res1.stdout

    # Case 2: POSIX venv (.venv/bin/python) takes precedence when present.
    make_stub(repo1 / ".venv" / "bin" / "python", "posix-venv")
    res2 = subprocess.run(
        [bash, str(repo1 / "scripts" / "run_tehran_live.sh")],
        capture_output=True,
        text=True,
        env=env1,
        timeout=15,
    )
    assert res2.returncode == 0, res2.stderr
    assert "TAG=posix-venv|UTF8=1|" in res2.stdout

    # Case 3: Neither venv Python exists -> falls back to `python` on PATH.
    repo3 = tmp_path / "no_venv"
    (repo3 / "scripts").mkdir(parents=True)
    shutil.copyfile(src_script, repo3 / "scripts" / "run_tehran_live.sh")
    fake_bin = tmp_path / "fake_bin"
    make_stub(fake_bin / "python", "path-python")
    env3 = dict(env1)
    env3["PATH"] = str(fake_bin) + os.pathsep + env3.get("PATH", "")
    res3 = subprocess.run(
        [bash, str(repo3 / "scripts" / "run_tehran_live.sh")],
        capture_output=True,
        text=True,
        env=env3,
        timeout=15,
    )
    assert res3.returncode == 0, res3.stderr
    assert "TAG=path-python|UTF8=1|" in res3.stdout


# --- 4. test_urban_theme_page UTF-8 safety under PYTHONUTF8=0 ---------------


def test_urban_theme_page_reads_utf8_without_utf8_mode():
    env = dict(os.environ)
    env["PYTHONUTF8"] = "0"
    res = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8=0",
            "-c",
            "import tests.test_urban_theme_page as m; assert 'Visual only' in m.PAGE",
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr


# --- 5. Pipeline layout Windows PermissionError retries & UTF-8 hygiene -----


def test_layout_atomic_write_retries_transient_permission_error(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(layout.time, "sleep", lambda _: None)

    target = tmp_path / "record.json"
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "transient sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    layout.atomic_write_json(target, {"ok": True, "label": "tehran — 30·m"})
    assert calls["n"] == 3
    assert layout.read_json(target) == {"ok": True, "label": "tehran — 30·m"}
    assert list(tmp_path.glob("*.tmp-*")) == []

    # Non-PermissionError OSError must not be retried.
    os_calls = {"n": 0}

    def hard_os_error(src, dst):
        os_calls["n"] += 1
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", hard_os_error)
    with pytest.raises(OSError, match="disk full"):
        layout.atomic_write_json(target, {"ok": False})
    assert os_calls["n"] == 1
    assert list(tmp_path.glob("*.tmp-*")) == []

    # Persistent PermissionError raises after exhausting attempts.
    perm_calls = {"n": 0}

    def always_denied(src, dst):
        perm_calls["n"] += 1
        raise PermissionError(13, "permanently locked")

    monkeypatch.setattr(os, "replace", always_denied)
    with pytest.raises(PermissionError, match="permanently locked"):
        layout.atomic_write_json(target, {"ok": False})
    assert perm_calls["n"] == 10
    assert list(tmp_path.glob("*.tmp-*")) == []


def test_layout_write_once_read_json_rename_and_temp_dir_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(layout.time, "sleep", lambda _: None)

    # write_once_json fallback path when os.link is unavailable and os.replace is briefly locked.
    wo_path = tmp_path / "decision.json"
    real_replace = os.replace
    rep_calls = {"n": 0}

    def no_link(src, dst):
        raise OSError("hard links unsupported")

    def flaky_replace(src, dst):
        rep_calls["n"] += 1
        if rep_calls["n"] == 1:
            raise PermissionError(13, "transient lock")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "link", no_link)
    monkeypatch.setattr(os, "replace", flaky_replace)
    layout.write_once_json(wo_path, {"outcome": "eligible"})
    assert rep_calls["n"] == 2

    # read_json retries transient PermissionError on Path.read_text.
    real_read_text = Path.read_text
    rd_calls = {"n": 0}

    def flaky_read_text(self, *args, **kwargs):
        if self == wo_path:
            rd_calls["n"] += 1
            if rd_calls["n"] == 1:
                raise PermissionError(13, "transient read lock")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_read_text)
    assert layout.read_json(wo_path) == {"outcome": "eligible"}
    assert rd_calls["n"] == 2
    monkeypatch.setattr(Path, "read_text", real_read_text)

    # rename_path retries transient PermissionError on os.rename.
    src_dir = tmp_path / "staging"
    dst_dir = tmp_path / "published"
    src_dir.mkdir()
    real_rename = os.rename
    ren_calls = {"n": 0}

    def flaky_rename(src, dst):
        ren_calls["n"] += 1
        if ren_calls["n"] == 1:
            raise PermissionError(13, "transient dir lock")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", flaky_rename)
    layout.rename_path(src_dir, dst_dir)
    assert ren_calls["n"] == 2
    assert dst_dir.is_dir() and not src_dir.exists()

    # temp_dir retries transient PermissionError on shutil.rmtree during cleanup.
    real_rmtree = shutil.rmtree
    rm_calls = {"n": 0}

    def flaky_rmtree(path, *args, **kwargs):
        rm_calls["n"] += 1
        if rm_calls["n"] == 1:
            raise PermissionError(13, "transient AV handle")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", flaky_rmtree)
    with layout.temp_dir(prefix="naigos-test-") as td:
        created = td
        (td / "probe.txt").write_text("hi", encoding="utf-8")
    assert rm_calls["n"] == 2
    assert not created.exists()


def test_pipeline_package_uses_explicit_utf8_for_text_io():
    pipeline_dir = REPO / "naigos" / "pipeline"
    offenders: list[str] = []
    for py in sorted(pipeline_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("read_text", "write_text"):
                enc = kw.get("encoding")
                if not (isinstance(enc, ast.Constant) and enc.value == "utf-8"):
                    offenders.append(f"{py.name}:{node.lineno} {node.func.attr}() missing encoding='utf-8'")
            elif isinstance(node.func, ast.Name) and node.func.id == "open":
                mode_node = kw.get("mode") or (node.args[1] if len(node.args) >= 2 else None)
                mode = mode_node.value if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str) else "r"
                if "b" not in mode:
                    enc = kw.get("encoding")
                    if not (isinstance(enc, ast.Constant) and enc.value == "utf-8"):
                        offenders.append(f"{py.name}:{node.lineno} open(..., {mode!r}) missing encoding='utf-8'")
    assert offenders == []


def test_checkpoint_save_pytree_retries_transient_winerror_5(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(ckpt.time, "sleep", lambda _: None)

    target = tmp_path / "ckpt_000002"
    calls = {"n": 0}

    class FlakyCheckpointer:
        def save(self, path, tree, force=False):
            calls["n"] += 1
            path = Path(path)
            if calls["n"] <= 2:
                leftover = path.parent / f"{path.name}.orbax-checkpoint-tmp"
                leftover.mkdir(parents=True, exist_ok=True)
                (leftover / "commit_success.txt").write_text("ok", encoding="utf-8")
                raise PermissionError(13, "Access is denied")
            path.mkdir(parents=True, exist_ok=True)
            (path / "_METADATA").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(ckpt.ocp, "PyTreeCheckpointer", FlakyCheckpointer)
    out = ckpt.save_pytree(target, {"actor": {"quality": 0.8}})
    assert out == target.resolve()
    assert calls["n"] == 3
    assert (target / "_METADATA").is_file()
    assert not list(tmp_path.glob("*.orbax-checkpoint-tmp*"))
