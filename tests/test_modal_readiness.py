"""Local defects found auditing the Modal path before its first remote run (docs/plans/modal-readiness.md).

Offline: nothing here imports a Modal account, authenticates, or deploys. Each test pins a
failure that would otherwise first appear on a paid container.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from naigos.rl import modal_train
from naigos.rl import runmeta as rm

REPO = Path(__file__).resolve().parents[1]
MODAL_FILES = [REPO / "naigos" / "rl" / n for n in ("modal_train.py", "modal_pipeline.py")] + [
    REPO / "scripts" / "modal_runs.py", REPO / "scripts" / "pipeline.py",
    REPO / "naigos" / "rl" / "runmeta.py"]
INSTRUCTION_FILES = MODAL_FILES + [REPO / "README.md", *sorted((REPO / "docs").rglob("*.md"))]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --- deploy: both Modal files use relative imports, so script mode cannot load them ----------


def test_no_instruction_deploys_or_runs_a_modal_file_by_path():
    """`modal deploy naigos/rl/modal_train.py` fails with 'attempted relative import with no
    known parent package' (modal.cli.import_refs); module mode (`-m`) is the one that loads."""
    bad = [f"{p.relative_to(REPO)}: {m.group(0)}" for p in INSTRUCTION_FILES
           for m in re.finditer(r"modal (?:deploy|run) (?!-m)\S*naigos/rl/modal_\w+\.py", p.read_text())]
    assert not bad, bad


def test_the_deploy_hints_name_the_module():
    assert "modal deploy -m naigos.rl.modal_pipeline" in _load_script("pipeline").DEPLOY_HINT


# --- image: everything the real-theatre path imports must be installed ------------------------


def _pip_packages(path: Path, var: str) -> str:
    """The string constants passed to the image expression assigned to `var`."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == var for t in node.targets):
            return " ".join(c.value for c in ast.walk(node.value)
                            if isinstance(c, ast.Constant) and isinstance(c.value, str))
    raise AssertionError(f"{var} not assigned in {path.name}")


def test_training_and_evaluation_images_carry_the_theatre_and_checkpoint_dependencies():
    """`env_from_theatre` imports pyproj (naigos/data/geodetic.py); `checkpoint.py` imports orbax."""
    images = [(REPO / "naigos/rl/modal_train.py", "image"),
              (REPO / "naigos/rl/modal_pipeline.py", "train_image"),
              (REPO / "naigos/rl/modal_pipeline.py", "eval_image")]
    for path, var in images:
        pkgs = _pip_packages(path, var)
        for needed in ("pyproj", "orbax-checkpoint"):
            assert needed in pkgs, f"{path.name}:{var} does not install {needed}"


@pytest.mark.parametrize("name", ["modal_train.py", "modal_pipeline.py"])
def test_no_modal_image_installs_the_vision_stack(name):
    """docs/decisions/0001-no-vision-in-modal-images.md. Every non-docstring string in the file
    is checked, so a shared base image or a package list variable cannot hide an install."""
    tree = ast.parse((REPO / "naigos/rl" / name).read_text())
    docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    found = [n.value for n in ast.walk(tree)
             if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
             and re.search(r"opencv|mediapipe|\bvision\b", n.value, re.I)]
    assert not found, f"{name} puts the vision stack in a Modal image: {found}"


def test_deployed_image_source_is_independent_and_must_match_requested_code():
    env = {
        "NAIGOS_IMAGE_SOURCE_COMMIT": "abc123",
        "NAIGOS_IMAGE_SOURCE_DIRTY": "false",
    }
    assert modal_train.verify_image_source(
        {"commit": "abc123", "dirty": False}, env
    ) == {"commit": "abc123", "dirty": False}
    with pytest.raises(RuntimeError, match="does not match requested code"):
        modal_train.verify_image_source({"commit": "other", "dirty": False}, env)
    with pytest.raises(RuntimeError, match="no verifiable source fingerprint"):
        modal_train.verify_image_source(
            {"commit": "abc123", "dirty": False},
            {"NAIGOS_IMAGE_SOURCE_COMMIT": "", "NAIGOS_IMAGE_SOURCE_DIRTY": "null"},
        )
    reservation = {"gpu_kind": "A10G", "gpu_count": 1, "cpu_cores": 4, "memory_gib": 16}
    assert modal_train.image_resource_reservation({
        "NAIGOS_IMAGE_RESOURCE_RESERVATION": json.dumps(reservation)
    }) == reservation


# --- fetch: `modal volume get` paths are relative to the Volume root, not the mount -----------


def test_fetch_asks_for_the_run_by_its_volume_path_not_its_mount_path(monkeypatch, tmp_path):
    mr = _load_script("modal_runs")
    calls = []
    monkeypatch.setattr(mr, "_modal_cli", lambda *a: calls.append(a) or 0)
    monkeypatch.setattr(mr, "_report", lambda d: 0)
    mr.cmd_fetch(type("A", (), {"run_name": "short-s0-20260101T000000Z", "dest": str(tmp_path)})())
    assert calls[0][:4] == ("volume", "get", "naigos-runs", "/short-s0-20260101T000000Z")


# --- job id: the manifest may carry a task id; only a call id can be asked about --------------


def test_status_uses_the_function_call_id_even_if_the_manifest_holds_a_task_id(monkeypatch, tmp_path):
    mr = _load_script("modal_runs")
    monkeypatch.setattr(mr, "JOBS_DIR", tmp_path)
    mr._write_job_record("short-s0", {"job_id": "fc-123"})
    assert mr._resolve_job_id("short-s0", {"job_id": "ta-456"}) == "fc-123"
    assert mr._resolve_job_id("short-s0", {"job_id": "fc-789"}) == "fc-789"
    assert mr._resolve_job_id("never-submitted-here", {"job_id": "ta-456"}) is None


def test_spawn_does_not_overwrite_a_worker_that_started_before_spawn_returned(monkeypatch):
    """The launcher's second stale manifest upload used to turn RUNNING back into QUEUED."""
    mr = _load_script("modal_runs")
    remote = {}
    records = []

    def put(_path, payload):
        remote.clear()
        remote.update(payload)

    class Call:
        object_id = "fc-new"

    class Function:
        def spawn(self, _spec, _meta):
            # Modal may schedule the worker before spawn() returns to the client.
            remote.update(status=rm.RUNNING, started_utc="2026-10-27T12:00:00Z",
                          attempts=[{"kind": "start"}], job_id="fc-new")
            return Call()

    monkeypatch.setattr(mr, "_put_volume_json", put)
    monkeypatch.setattr(mr, "_deployed_function", lambda _tag: Function())
    monkeypatch.setattr(mr, "_write_job_record", lambda name, record: records.append((name, record)))

    profile = rm.resolve_profile("smoke")
    job_id = mr._spawn(profile, "smoke-race", {"code": {}, "config": {}}, {}, gpu="A10G")

    assert job_id == "fc-new"
    assert remote["status"] == rm.RUNNING
    assert remote["started_utc"] == "2026-10-27T12:00:00Z"
    assert remote["attempts"] == [{"kind": "start"}]
    assert records[0][1]["job_id"] == "fc-new"


def test_atomic_cloud_claim_allows_only_one_spawn_for_a_run(monkeypatch):
    mr = _load_script("modal_runs")
    stored = {}

    class DictHandle:
        def put(self, key, value, *, skip_if_exists=False):
            if skip_if_exists and key in stored:
                return False
            stored[key] = value
            return True

        def get(self, key):
            return stored.get(key)

    class DictType:
        @staticmethod
        def from_name(_name, *, create_if_missing):
            assert create_if_missing
            return DictHandle()

    fake_modal = type("Modal", (), {"Dict": DictType})
    monkeypatch.setattr(mr, "_require_modal", lambda: fake_modal)
    meta = {"run_name": "one-run", "profile": "smoke", "config": {}, "code": {}}

    claim = mr._claim_submission("one-run", meta)
    assert stored["one-run"] == claim
    with pytest.raises(SystemExit, match="already has an atomic cloud submission claim"):
        mr._claim_submission("one-run", meta)


def test_new_submission_names_are_single_use_after_claim_expiry(monkeypatch):
    mr = _load_script("modal_runs")
    manifest = rm.build_manifest(
        run_name="used-run", job_id="fc-old", profile="smoke", gpu="A10G",
        timeout_s=1800, max_retries=0, checkpoint_every=3, code={}, config={},
        status=rm.COMPLETED,
    )
    monkeypatch.setattr(mr, "_read_volume_json", lambda _path: manifest)
    monkeypatch.setattr(mr, "_remote_state", lambda _job_id: rm.COMPLETED)

    with pytest.raises(SystemExit, match="run name is single-use"):
        mr._check_not_live("used-run")
    mr._check_not_live("used-run", allow_terminal=True)


# --- smoke gate: the worker verifies its own run before it can mark itself completed ---------


def _running_run(tmp_path: Path) -> Path:
    d = tmp_path / "r1"
    d.mkdir()
    prof = rm.resolve_profile("smoke", iterations=4)
    code = {"commit": "abc", "dirty": False}
    rm.write_json(d / rm.META_FILENAME, rm.build_metadata(
        prof, run_name="r1", seed=0, synthetic=True, code=code, launcher="modal"))
    rm.write_json(d / rm.HISTORY_FILENAME, [{"iter": 0}, {"iter": 4}])
    rm.write_json(d / rm.PERF_FILENAME, {"device": {"platform": "gpu"}, "steady_iteration_s_median": 0.5})
    (d / "ckpt_000004").write_bytes(b"x")
    man = rm.build_manifest(run_name="r1", job_id="fc-1", profile="smoke", gpu="A10G", timeout_s=1800,
                            max_retries=0, checkpoint_every=4, code=code, config={"iterations": 4},
                            status=rm.RUNNING)
    man["preflight"] = {c: {"ok": True, "detail": "x"} for c in rm.PREFLIGHT_CHECKS}
    rm.write_json(d / rm.MANIFEST_FILENAME, man)
    return d


def test_a_fetched_run_still_marked_running_does_not_verify(tmp_path):
    assert any("status is 'running'" in p for p in rm.verify_run_dir(_running_run(tmp_path)))


def test_the_worker_can_verify_its_own_run_before_finalizing_the_manifest(tmp_path):
    """Otherwise the status check always fails, `artifact_fetch` is always red, and the smoke
    marker that arms `short`/`full` and the pipeline's `require_smoke` is never written."""
    d = _running_run(tmp_path)
    assert rm.verify_run_dir(d, assume_finalizing=True) == []


def test_finalizing_excuses_only_the_running_status(tmp_path):
    d = _running_run(tmp_path)
    (d / "ckpt_000004").unlink()
    problems = rm.verify_run_dir(d, assume_finalizing=True)
    assert problems and not any("status is" in p for p in problems)
