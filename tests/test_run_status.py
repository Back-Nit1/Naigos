"""Remote-run status, manifests, locking and resume rules -- `naigos.rl.runmeta`.

Everything here runs offline: no Modal, no GPU, no network, no JAX. That is the
point. The rules that decide whether a remote run succeeded are exactly the
rules that must not be trusted to a live service to demonstrate, because the
failure they exist to catch -- a job that died without saying so -- is the one
that never reproduces on demand.

The interesting cases are all the ones where the two sources of truth disagree:
the worker's manifest says `running` because the container was killed before it
could say anything else, and Modal says the call is over.
"""
from __future__ import annotations

import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from naigos.rl import runmeta as rm

REPO = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 9, 9, 12, 0, 0, tzinfo=timezone.utc)


def _stamp(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _manifest(**over) -> dict:
    man = rm.build_manifest(
        run_name="short-s0-20260909T101500Z",
        job_id="fc-abc123",
        profile="short",
        gpu="A10G",
        timeout_s=21600,
        max_retries=0,
        checkpoint_every=50,
        code={"commit": "deadbeef", "dirty": False},
        config={"iterations": 200, "seed": 0, "synthetic": False},
        now=NOW - timedelta(minutes=5),
    )
    man.update(over)
    return man


# --- parsing what Modal says -------------------------------------------------


def test_modal_states_parse_to_one_vocabulary_and_unknown_is_never_success():
    """Every spelling Modal uses maps to one state. A client upgrade that renames a
    state must degrade to `unknown`, never to `completed`."""

    class FunctionTimeoutError(Exception):
        """`FunctionCall.get(timeout=0)` reports failure by raising."""

    cases = [
        ("PENDING", rm.QUEUED),
        ("INPUT_STATUS_PENDING", rm.QUEUED),
        ("running", rm.RUNNING),
        ("FUNCTION_CALL_STATUS_SUCCESS", rm.COMPLETED),
        ("Succeeded", rm.COMPLETED),
        ("INPUT_STATUS_TIMEOUT", rm.TIMED_OUT),
        ("timed-out", rm.TIMED_OUT),
        ("TERMINATED", rm.CANCELLED),
        ("app_state_stopped", rm.CANCELLED),
        ("FAILURE", rm.FAILED),
        (None, rm.UNKNOWN),
        ("some_state_modal_invented_last_tuesday", rm.UNKNOWN),
        ("weird", rm.UNKNOWN),
        ("", rm.UNKNOWN),
        ("STATE_", rm.UNKNOWN),
        (object(), rm.UNKNOWN),
        (FunctionTimeoutError, rm.TIMED_OUT),
        (FunctionTimeoutError("6h"), rm.TIMED_OUT),
    ]
    for raw, expected in cases:
        assert rm.parse_modal_state(raw) == expected, repr(raw)


# --- merging the manifest with the call state --------------------------------


def test_status_and_resumability_for_the_ordinary_lifecycle_states():
    """`resumable` is a flag, not a state: a run can be timed out AND resumable."""
    v = rm.classify_status(_manifest(status=rm.QUEUED), modal_state="PENDING", now=NOW)
    assert v["status"] == rm.QUEUED and v["resumable"] is False

    v = rm.classify_status(
        _manifest(status=rm.RUNNING, heartbeat_utc=_stamp(NOW - timedelta(seconds=30))),
        modal_state="running", now=NOW,
    )
    assert v["status"] == rm.RUNNING

    v = rm.classify_status(
        _manifest(status=rm.RUNNING), modal_state="cancelled", checkpoints=[50], now=NOW
    )
    assert v["status"] == rm.CANCELLED and v["resumable"] is True

    v = rm.classify_status(
        _manifest(status=rm.COMPLETED, termination_reason=rm.REASON_COMPLETED,
                  last_iteration=200),
        modal_state="SUCCESS", checkpoints=[50, 100, 150, 200], now=NOW,
    )
    assert v["status"] == rm.COMPLETED and v["resumable"] is False

    v = rm.classify_status(None, now=NOW)
    assert v["status"] == rm.UNKNOWN and v["resumable"] is False

    assert rm.classify_status(_manifest(status=rm.TIMED_OUT), checkpoints=[7])["resumable"]


def test_a_killed_container_leaves_a_running_manifest_and_is_reported_as_timed_out():
    """The core case. A container that hits its timeout never gets to update its
    own manifest, so the manifest says `running` forever. Trusting it alone
    reports a dead job as live; trusting Modal alone loses the iteration count."""
    v = rm.classify_status(
        _manifest(status=rm.RUNNING, last_iteration=137,
                  heartbeat_utc=_stamp(NOW - timedelta(minutes=2))),
        modal_state="INPUT_STATUS_TIMEOUT", checkpoints=[50, 100], now=NOW,
    )
    assert v["status"] == rm.TIMED_OUT
    assert v["termination_reason"] == rm.REASON_TIMEOUT
    assert v["resumable"] is True
    assert v["resume_from_iteration"] == 100
    assert v["last_iteration"] == 137
    assert any("killed without being able to record why" in n for n in v["notes"])


def test_a_worker_recorded_failure_beats_the_upstream_state():
    """The worker was there. If it caught its own exception and wrote it down,
    that is the specific account and the container reaper's is the vague one."""
    v = rm.classify_status(
        _manifest(status=rm.FAILED, termination_reason=rm.REASON_EXCEPTION, last_iteration=12),
        modal_state="TERMINATED", checkpoints=[10], now=NOW,
    )
    assert v["status"] == rm.FAILED
    assert v["termination_reason"] == rm.REASON_EXCEPTION
    assert any("worker wins" in n for n in v["notes"])


def test_a_stale_heartbeat_with_no_upstream_signal_is_unknown_not_running():
    """Reporting `running` for a job nobody has heard from in hours is the same
    mistake as reporting it complete: it is a claim the evidence does not support."""
    v = rm.classify_status(
        _manifest(status=rm.RUNNING, heartbeat_utc=_stamp(NOW - timedelta(hours=9))),
        modal_state=None, checkpoints=[50], now=NOW,
    )
    assert v["status"] == rm.UNKNOWN
    assert v["resumable"] is True
    assert any("cannot be confirmed" in n for n in v["notes"])


def test_a_run_marked_completed_short_of_its_declared_iterations_is_flagged():
    v = rm.classify_status(
        _manifest(status=rm.COMPLETED, last_iteration=100), checkpoints=[100], now=NOW
    )
    assert v["status"] == rm.COMPLETED
    assert v["resumable"] is True
    assert any("truncated" in n for n in v["notes"])


def test_a_failure_before_the_first_checkpoint_is_not_resumable():
    """Resumable means recovery state exists, not that the run ended badly.
    Saying otherwise sends the operator to a `resume` that cannot work."""
    v = rm.classify_status(_manifest(status=rm.RUNNING), modal_state="FAILURE",
                           checkpoints=[], now=NOW)
    assert v["status"] == rm.FAILED
    assert v["resumable"] is False
    assert any("only restarted" in n for n in v["notes"])


# --- the manifest ------------------------------------------------------------


def test_manifest_fields_survive_updates_and_attempts_append(tmp_path):
    man = _manifest()
    for key in ("job_id", "run_name", "submitted_utc", "requested_gpu", "timeout_s",
                "max_retries", "checkpoint_every", "actual_backend", "actual_devices",
                "code", "termination_reason", "status"):
        assert key in man, key
    assert man["code"]["commit"] == "deadbeef"

    rm.write_json(tmp_path / rm.MANIFEST_FILENAME, man)
    rm.update_manifest(tmp_path, status=rm.RUNNING, attempt={"kind": "start"})
    rm.update_manifest(tmp_path, last_iteration=50, attempt={"kind": "resume"})
    man = rm.read_manifest(tmp_path)
    assert man["status"] == rm.RUNNING
    assert man["last_iteration"] == 50
    assert man["job_id"] == "fc-abc123"  # untouched by either update
    assert [a["kind"] for a in man["attempts"]] == ["start", "resume"]


def test_the_manifest_is_separate_from_the_immutable_metadata(tmp_path):
    """`run.json` must keep describing the run even after the run times out.
    Recording the termination reason in it would make the identity record
    mutable, which is the thing `write_metadata` exists to prevent."""
    profile = rm.resolve_profile("smoke")
    meta = rm.build_metadata(profile, run_name="r1", seed=0, synthetic=True,
                             code={"commit": "abc", "dirty": False}, launcher="modal")
    rm.write_metadata(tmp_path, meta)
    rm.write_json(tmp_path / rm.MANIFEST_FILENAME, _manifest())
    rm.update_manifest(tmp_path, status=rm.TIMED_OUT, termination_reason=rm.REASON_TIMEOUT)
    assert rm.read_metadata(tmp_path) == meta
    assert rm.read_manifest(tmp_path)["status"] == rm.TIMED_OUT


def test_a_failed_run_keeps_its_artifacts_and_says_why(tmp_path):
    """The requirement that matters after a six-hour job dies: perf.json,
    history.json, the checkpoints and the reason all survive together."""
    rm.write_json(tmp_path / rm.HISTORY_FILENAME, [{"iter": 0}, {"iter": 50}])
    rm.write_json(tmp_path / rm.PERF_FILENAME, {"device": {"platform": "gpu"},
                                                "steady_iteration_s_median": 0.2})
    (tmp_path / "ckpt_000050").write_bytes(b"x")
    rm.write_json(tmp_path / rm.MANIFEST_FILENAME,
                  _manifest(status=rm.FAILED, termination_reason=rm.REASON_EXCEPTION,
                            last_iteration=50, error="RuntimeError: boom"))
    summary = rm.summarize_run(tmp_path)
    assert summary["status"] == rm.FAILED
    assert summary["termination_reason"] == rm.REASON_EXCEPTION
    assert summary["checkpoints"] == [50]
    problems = rm.verify_run_dir(tmp_path)
    assert any("failed" in p for p in problems)
    assert any("boom" in p for p in problems)


def test_verification_reports_a_modal_run_with_no_manifest(tmp_path):
    profile = rm.resolve_profile("smoke")
    rm.write_metadata(tmp_path, rm.build_metadata(
        profile, run_name=tmp_path.name, seed=0, synthetic=True,
        code={"commit": "abc", "dirty": False}, launcher="modal"))
    assert any("no manifest.json" in p for p in rm.verify_run_dir(tmp_path))


# --- one writer per run directory --------------------------------------------


def test_writer_lock_refuses_a_second_writer_unless_stale_released_or_forced(tmp_path):
    held, stale, refreshed = (tmp_path / n for n in ("held", "stale", "refreshed"))
    for d in (held, stale, refreshed):
        d.mkdir()

    rm.acquire_writer_lock(held, "worker-1", now=NOW)
    with pytest.raises(rm.RunBusy) as e:
        rm.acquire_writer_lock(held, "worker-2", now=NOW)
    assert "worker-1" in str(e.value)
    # force takes a live lock: sometimes the worker really is gone
    assert rm.acquire_writer_lock(held, "worker-2", force=True, now=NOW)["owner"] == "worker-2"
    rm.release_writer_lock(held)
    assert rm.acquire_writer_lock(held, "worker-3", now=NOW)["owner"] == "worker-3"

    rm.acquire_writer_lock(stale, "worker-1", now=NOW - timedelta(hours=5))
    assert rm.acquire_writer_lock(stale, "worker-2", now=NOW)["owner"] == "worker-2"

    rm.acquire_writer_lock(refreshed, "worker-1", now=NOW - timedelta(hours=5))
    rm.refresh_writer_lock(refreshed, now=NOW)
    with pytest.raises(rm.RunBusy):
        rm.acquire_writer_lock(refreshed, "worker-2", now=NOW)


# --- checkpoint selection ----------------------------------------------------


def _ckpt(directory: Path, it: int, body: bytes = b"payload") -> Path:
    p = directory / f"ckpt_{it:06d}"
    p.write_bytes(body)
    return p


def test_checkpoint_selection_orders_by_iteration_and_skips_what_cannot_be_loaded(tmp_path):
    assert rm.select_checkpoint(tmp_path) is None
    assert rm.checkpoint_paths(tmp_path / "does-not-exist") == []

    (tmp_path / "ckpt_notanumber").write_bytes(b"x")
    (tmp_path / "history.json").write_text("[]")
    for it in (200, 1000, 50):
        _ckpt(tmp_path, it)
    assert [p.name for p in rm.checkpoint_paths(tmp_path)] == ["ckpt_000050", "ckpt_000200", "ckpt_001000"]
    assert [rm.checkpoint_iteration(p) for p in rm.checkpoint_paths(tmp_path)] == [50, 200, 1000]
    assert rm.select_checkpoint(tmp_path).name == "ckpt_001000"

    # The newest file is the one a killed process was most likely mid-write on.
    _ckpt(tmp_path, 1500, body=b"")
    assert rm.select_checkpoint(tmp_path).name == "ckpt_001000"

    (tmp_path / "ckpt_001500").unlink()

    def explodes(path: Path) -> bool:
        if path.name.endswith("001000"):
            raise RuntimeError("unpickling blew up")
        return True

    assert rm.select_checkpoint(tmp_path, is_valid=explodes).name == "ckpt_000200"


# --- resume compatibility ----------------------------------------------------


def _meta(**over) -> dict:
    cfg = dict(seed=0, synthetic=False, aoi="owens_valley", use_cbf=False)
    cfg.update(over.pop("config", {}))
    profile = rm.resolve_profile(over.pop("profile", "short"))
    meta = rm.build_metadata(
        profile, run_name="short-s0-20260909T101500Z",
        code=over.pop("code", {"commit": "deadbeef", "dirty": False}),
        launcher="modal", **cfg,
    )
    meta.update(over)
    return meta


def test_resume_is_allowed_only_for_the_same_experiment():
    assert rm.resume_compatibility(_meta(), _meta())["ok"] is True
    assert rm.resume_compatibility(None, _meta())["ok"] is False  # no metadata

    v = rm.resume_compatibility(_meta(), _meta(code={"commit": "cafe", "dirty": False}))
    assert v["ok"] is False
    assert any("code.commit" in b for b in v["blocking"])

    v = rm.resume_compatibility(_meta(), _meta(config={"aoi": "tehran_basin"}))
    assert v["ok"] is False
    assert "config.aoi" in v["changes"]

    assert rm.resume_compatibility(_meta(), _meta(config={"seed": 7}))["ok"] is False
    # Extending a run at resume would shift every RNG split that depends on the final iteration.
    assert rm.resume_compatibility(_meta(), _meta(profile="full"))["ok"] is False

    recurrent = _meta()
    recurrent["config"]["policy_family"] = "recurrent"
    result = rm.resume_compatibility(_meta(), recurrent)
    assert result["ok"] is False
    assert "config.policy_family" in result["changes"]

    legacy = _meta()  # a record without policy keys means deepsets
    for key in ("policy_family", "policy_version", "recurrent_seq_len"):
        legacy["config"].pop(key)
    assert rm.resume_compatibility(legacy, _meta())["ok"] is True


def test_resume_overrides_are_per_key():
    """A blanket `--force` would also accept the theatre change nobody meant to make."""
    v = rm.resume_compatibility(
        _meta(), _meta(code={"commit": "cafe", "dirty": False}), overrides=["code.commit"]
    )
    assert v["ok"] is True
    assert v["overridden"] and "code.commit" in v["overridden"][0]

    v = rm.resume_compatibility(
        _meta(),
        _meta(code={"commit": "cafe", "dirty": False}, config={"aoi": "tehran_basin"}),
        overrides=["code.commit"],
    )
    assert v["ok"] is False
    assert v["blocking"] and all("config.aoi" in b for b in v["blocking"])

    with pytest.raises(ValueError):
        rm.resume_compatibility(_meta(), _meta(), overrides=["config.nonsense"])


# --- credential hygiene ------------------------------------------------------


#: Token-shaped example strings are ASSEMBLED AT RUNTIME rather than written as
#: literals. A test that hard-codes `ak-...` puts a credential-shaped string into
#: a tracked file, which is exactly what the repository-wide scans below and in
#: `test_run_metadata.py` exist to fail on -- and the only way out of that would
#: be to teach both scans to skip this file, which is how a scan stops working.
_ID = "ak-" + "AbCdEf" + "0123456789"
_SECRET = "as-" + "ZyXwVu" + "9876543210"


def test_redaction_masks_credentials_and_leaves_ordinary_output_alone():
    out = rm.redact(f"connecting with {_ID} / {_SECRET}")
    assert _ID not in out and _SECRET not in out
    assert rm.REDACTED in out

    for line in ("MODAL_TOKEN" + "_SECRET=" + "hunter2hunter2",
                 "MODAL_TOKEN" + "_ID: " + "something-opaque",
                 "NAIGOS_MAP_TOKEN=" + "abcdefgh.ijklmnop.qrstuvwx"):
        assert rm.REDACTED in rm.redact(line), line

    line = "[  25] R  1234.5 cost 0.031 lam 1.02 | surv 0.812"
    assert rm.redact(line) == line


def test_no_credential_shaped_string_is_committed_to_the_repository():
    """Broader than `test_run_metadata.py`'s Modal-token scan, and deliberately
    kept beside it: that one looks for `ak-`/`as-` literals, this one runs the
    same `redact` the worker applies to its log, so it also catches `*_TOKEN=`,
    `*_API_KEY=` and JWT-shaped values.

    Neither scan has a file-level exemption. A scan that grows exceptions stops
    being a scan."""
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    offenders = []
    for name in tracked:
        path = REPO / name
        if not path.is_file() or path.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".pkl", ".tif", ".npz", ".ico", ".woff2"
        }:
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if rm.redact(text) != text:
            offenders.append(name)
    assert offenders == [], f"credential-shaped strings in tracked files: {offenders}"


# --- the smoke run's preflight -----------------------------------------------


def test_preflight_requires_every_named_check_to_run_and_pass():
    """The smoke run is the gate in front of every expensive run, so a check that
    stops being reported must be a problem, and the list of checks must not shrink."""
    assert set(rm.PREFLIGHT_CHECKS) == {
        "image", "source_identity", "gpu_backend", "data_cache", "volume_write",
        "resource_reservation", "checkpoint", "artifact_fetch",
    }
    report = {c: {"ok": True, "detail": "fine"} for c in rm.PREFLIGHT_CHECKS}
    assert rm.preflight_problems(report) == []

    missing = {c: v for c, v in report.items() if c != "gpu_backend"}
    assert rm.preflight_problems(missing) == ["preflight check 'gpu_backend' did not run"]

    failed = {**report, "data_cache": {"ok": False, "detail": "/root/data_cache is present but empty"}}
    problems = rm.preflight_problems(failed)
    assert len(problems) == 1
    assert "data_cache" in problems[0] and "empty" in problems[0]

    assert len(rm.preflight_problems(None)) == len(rm.PREFLIGHT_CHECKS)


def test_a_smoke_run_with_a_failed_preflight_does_not_verify(tmp_path):
    rm.write_json(tmp_path / rm.HISTORY_FILENAME, [{"iter": 0}, {"iter": 3}])
    rm.write_json(tmp_path / rm.PERF_FILENAME,
                  {"device": {"platform": "gpu"}, "steady_iteration_s_median": 0.2})
    (tmp_path / "ckpt_000003").write_bytes(b"x")
    man = _manifest(profile="smoke", status=rm.COMPLETED,
                    termination_reason=rm.REASON_COMPLETED, last_iteration=3)
    man["preflight"] = {c: {"ok": True} for c in rm.PREFLIGHT_CHECKS}
    man["preflight"]["gpu_backend"] = {"ok": False, "detail": "JAX resolved backend 'cpu'"}
    rm.write_json(tmp_path / rm.MANIFEST_FILENAME, man)
    assert any("gpu_backend" in p for p in rm.verify_run_dir(tmp_path))
