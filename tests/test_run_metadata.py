"""Run identity, cost profiles and output verification -- `naigos.rl.runmeta`.

These are the rules that decide what a training run *is*, so they are tested
without a GPU, without Modal and without importing the training stack. The
interesting cases are all failure cases: a run name that escapes its directory,
a second run overwriting the first one's metadata, and a truncated or
silently-CPU run reading as a completed GPU run.
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from naigos.rl import runmeta as rm

REPO = Path(__file__).resolve().parents[1]


# --- cost profiles ----------------------------------------------------------


def test_the_profile_table_is_sized_ordered_and_publishable():
    for name, p in rm.PROFILES.items():
        assert p.name == name
        assert p.purpose
        for field in ("iterations", "n_envs", "n_steps", "n_threat", "n_blue",
                      "eval_every", "eval_worlds", "checkpoint_every"):
            assert getattr(p, field) > 0, f"{name}.{field}"
        assert p.cell_m > 0

    # The gate before an expensive run has to be cheap or it is not a gate.
    smoke, short, full = (rm.PROFILES[n] for n in ("smoke", "short", "full"))
    assert smoke.total_env_steps < short.total_env_steps < full.total_env_steps
    assert smoke.iterations <= 5

    # 1500 m cells over-report visibility by ~50% relative at low altitude (DEVLOG).
    for p in (short, full):
        assert p.cell_m == 500.0, p.name


def test_resolve_profile_applies_overrides_counts_work_and_rejects_nonsense():
    p = rm.resolve_profile("smoke", n_envs=16, n_steps=32)
    assert p.env_steps_per_iteration == 512
    assert p.agent_steps_per_iteration == 512 * p.n_blue
    assert p.total_env_steps == 512 * p.iterations

    p = rm.resolve_profile("full", iterations=10, n_envs=None)
    assert p.iterations == 10
    assert p.n_envs == rm.PROFILES["full"].n_envs  # None means "leave it alone"
    assert p.overrides == ("iterations",)
    assert rm.PROFILES["full"].iterations != 10, "the profile table was mutated"

    with pytest.raises(ValueError, match="unknown profile"):
        rm.resolve_profile("enormous")
    with pytest.raises(ValueError, match="cannot override"):
        rm.resolve_profile("smoke", learning_rate=1.0)
    with pytest.raises(ValueError, match="must be positive"):
        rm.resolve_profile("smoke", iterations=0)


def test_profile_kwargs_match_the_dataclasses_they_are_passed_to():
    """The profile is only useful if it can actually be splatted into the
    configs; a renamed field would otherwise fail at launch on a GPU worker."""
    import dataclasses

    from naigos.env.theatre_bridge import env_from_theatre  # noqa: F401  (import check)
    from naigos.rl.ppo import PPOConfig
    from naigos.rl.train import TrainConfig

    p = rm.PROFILES["full"]
    assert set(p.ppo_kwargs()) <= {f.name for f in dataclasses.fields(PPOConfig)}
    assert set(p.train_kwargs()) <= {f.name for f in dataclasses.fields(TrainConfig)}
    PPOConfig(**p.ppo_kwargs())
    TrainConfig(**p.train_kwargs())
    assert set(p.theatre_kwargs()) == {"n_blue", "n_threat", "cell_m"}


# --- run names and isolation -------------------------------------------------


def test_run_names_cannot_escape_or_collide():
    """A run name becomes a directory on a shared Volume. Path traversal and
    shell metacharacters are rejected here, not at the filesystem."""
    for name in ("a", "smoke-s0-20260101T000000Z", "full.2", "A_b-1"):
        assert rm.validate_run_name(name) == name
    for name in ("", "/abs", "a/b", "..", ".", "../escape", ".hidden", "-leading", "x" * 65,
                 "has space", "semi;colon", "quote'", "star*"):
        with pytest.raises(rm.RunNameError):
            rm.validate_run_name(name)
            pytest.fail(f"accepted run name {name!r}")

    assert rm.run_dir("/runs", "abc") == Path("/runs/abc")
    with pytest.raises(rm.RunNameError):
        rm.run_dir("/runs", "../../etc")

    t1 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert rm.default_run_name("full", 7, t1) == "full-s7-20260102T030405Z"
    assert rm.default_run_name("full", 8, t1) != rm.default_run_name("full", 7, t1)
    t2 = datetime(2026, 1, 2, 3, 4, 6, tzinfo=timezone.utc)
    assert rm.default_run_name("full", 7, t2) != rm.default_run_name("full", 7, t1)
    rm.validate_run_name(rm.default_run_name("smoke", 0))


# --- immutable metadata ------------------------------------------------------


def _meta(**kw):
    defaults = dict(run_name="r1", seed=0, synthetic=True, code={"commit": "abc", "dirty": False})
    defaults.update(kw)
    profile = defaults.pop("profile", rm.resolve_profile("smoke"))
    return rm.build_metadata(profile, **defaults)


def test_metadata_records_the_configuration_and_the_commit(tmp_path):
    meta = _meta(aoi="owens_valley", synthetic=False)
    assert meta["schema"] == rm.SCHEMA_VERSION
    assert meta["profile"] == "smoke"
    assert meta["config"]["aoi"] == "owens_valley"
    assert meta["config"]["synthetic"] is False
    assert meta["config"]["total_env_steps"] > 0
    assert meta["config"]["policy_family"] == "deepsets"
    assert meta["config"]["policy_version"] == "1"
    assert meta["code"]["commit"] == "abc"
    assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", meta["created_utc"])


def test_metadata_never_captures_the_process_environment():
    """A machine that has run `modal token set` or exported an ion token would
    otherwise write credentials into files that sit next to results."""
    meta = json.dumps(_meta(synthetic=False, aoi="owens_valley"), default=str)
    manifest = json.dumps(rm.build_manifest(
        run_name="r1", job_id="fc-1", profile="smoke", gpu="A10G", timeout_s=1800, max_retries=0,
        checkpoint_every=3, code={"commit": "abc", "dirty": False}, config={"iterations": 3}))
    assert "environ" not in meta
    for blob in (meta.lower(), manifest.lower()):
        for leak in ("modal_token", "aws_", "cesium_ion", "api_key", "secret", "password"):
            assert leak not in blob, leak


def test_metadata_is_written_once_and_only_the_same_run_may_reopen_the_directory(tmp_path):
    """Two runs sharing a directory interleave their checkpoints and their history."""
    meta = _meta()
    written, fresh = rm.write_metadata(tmp_path, meta)
    assert fresh and written == meta
    again, fresh2 = rm.write_metadata(tmp_path, _meta())
    assert not fresh2 and again["created_utc"] == meta["created_utc"]

    for match, other in (
        ("config", _meta(profile=rm.resolve_profile("smoke", iterations=99))),
        ("config", _meta(seed=1)),
        ("config", _meta(policy_family="recurrent")),
        ("code", _meta(code={"commit": "def", "dirty": False})),
    ):
        with pytest.raises(rm.RunCollision, match=match):
            rm.write_metadata(tmp_path, other)
    assert rm.read_metadata(tmp_path) == meta

    # The same run relaunched onto another GPU is the same run specification.
    other_dir = tmp_path / "device"
    other_dir.mkdir()
    rm.write_metadata(other_dir, {**_meta(), "runtime": {"platform": "cpu"}})
    _, fresh = rm.write_metadata(other_dir, {**_meta(), "runtime": {"platform": "gpu"}})
    assert not fresh


def test_write_json_leaves_no_half_written_file(tmp_path):
    p = tmp_path / "x.json"
    rm.write_json(p, {"a": 1})
    stale = tmp_path / "x.json.tmp"
    stale.write_text("unrelated data")
    rm.write_json(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 2}
    assert stale.read_text() == "unrelated data"
    assert list(tmp_path.glob("*.tmp")) == [stale]


# --- the smoke gate ----------------------------------------------------------


def test_expensive_profiles_need_a_smoke_run_for_this_commit():
    assert rm.smoke_gate("smoke", None, "abc") is None  # never gated
    msg = rm.smoke_gate("full", None, "abc")
    assert "no smoke run is recorded" in msg and "--profile smoke" in msg

    marker = rm.smoke_marker_payload("smoke-s0", {"commit": "aaaa1111", "dirty": False})
    assert rm.smoke_gate("full", marker, "aaaa1111") is None
    msg = rm.smoke_gate("full", marker, "bbbb2222")
    assert "Re-run" in msg and "aaaa1111"[:12] in msg

    unknowable = rm.smoke_marker_payload("smoke-s0", {"commit": None, "dirty": None})
    assert rm.smoke_gate("full", unknowable, None) is None


# --- output verification -----------------------------------------------------


def _good_run(tmp_path: Path, *, iterations=4, launcher="modal", platform="gpu",
              synthetic=True, dirty=False, manifest=True) -> Path:
    d = tmp_path / "r1"
    d.mkdir()
    profile = rm.resolve_profile("smoke", iterations=iterations)
    rm.write_json(d / rm.META_FILENAME, rm.build_metadata(
        profile, run_name="r1", seed=0, synthetic=synthetic,
        code={"commit": "abc", "dirty": dirty}, launcher=launcher))
    rm.write_json(d / rm.HISTORY_FILENAME, [
        {"iter": 0, "phase": "baseline"}, {"iter": 1}, {"iter": iterations},
    ])
    rm.write_json(d / rm.PERF_FILENAME, {
        "device": {"platform": platform}, "steady_iteration_s_median": 0.5,
        "env_steps_per_s": 1000.0,
    })
    (d / f"ckpt_{iterations:06d}").write_bytes(b"x")
    if manifest:
        man = rm.build_manifest(
            run_name="r1", job_id="fc-1", profile="smoke", gpu="A10G", timeout_s=1800,
            max_retries=0, checkpoint_every=iterations, code={"commit": "abc", "dirty": dirty},
            config={"iterations": iterations},
        )
        man.update(status=rm.COMPLETED, termination_reason=rm.REASON_COMPLETED,
                   last_iteration=iterations, actual_backend=platform,
                   preflight={c: {"ok": True, "detail": "fixture"}
                              for c in rm.PREFLIGHT_CHECKS})
        rm.write_json(d / rm.MANIFEST_FILENAME, man)
    if not synthetic:
        rm.write_json(d / rm.THEATRE_FILENAME, {"aoi": "owens_valley"})
    return d


def test_complete_runs_verify_clean_and_summarise(tmp_path):
    d = _good_run(tmp_path)
    assert rm.verify_run_dir(d) == []
    s = rm.summarize_run(d)
    assert s["platform"] == "gpu" and s["checkpoints"] == [4]
    assert rm.summarize_run(tmp_path / "nope")["run_name"] == "nope"

    local = tmp_path / "local"
    local.mkdir()
    assert rm.verify_run_dir(_good_run(local, launcher="local", platform="cpu")) == []


def test_each_defect_in_a_run_directory_is_reported(tmp_path):
    def truncate(d):
        rm.write_json(d / rm.HISTORY_FILENAME, [{"iter": 0}, {"iter": 25}])
        (d / "ckpt_001000").rename(d / "ckpt_000025")

    def rename_run(d):
        meta = json.loads((d / rm.META_FILENAME).read_text())
        meta["run_name"] = "somebody-elses-run"
        rm.write_json(d / rm.META_FILENAME, meta)

    def interleave(d):
        rm.write_json(d / rm.HISTORY_FILENAME, [{"iter": 0}, {"iter": 100}, {"iter": 4}])

    def strip_outputs(d):
        for name in ("ckpt_000004", rm.HISTORY_FILENAME, rm.PERF_FILENAME):
            (d / name).unlink()

    cases = {
        "truncated": (dict(iterations=1000), truncate, ["truncated", "last checkpoint"]),
        # JAX falls back to CPU silently; a CPU number must not be published as a GPU one.
        "cpu": (dict(platform="cpu"), None, ["ran on 'cpu'"]),
        "no-metadata": ({}, lambda d: (d / rm.META_FILENAME).unlink(), ["does not record what produced it"]),
        "other-run": ({}, rename_run, ["does not match"]),
        "interleaved": ({}, interleave, ["not monotonic"]),
        "outputs": ({}, strip_outputs, ["no checkpoints", rm.HISTORY_FILENAME, rm.PERF_FILENAME]),
        "provenance": (dict(synthetic=False), lambda d: (d / rm.THEATRE_FILENAME).unlink(), ["provenance"]),
        "dirty": (dict(dirty=True), None, ["dirty"]),
        "corrupt": ({}, lambda d: (d / rm.HISTORY_FILENAME).write_text("{not json"), ["does not parse"]),
    }
    for label, (kwargs, damage, expected) in cases.items():
        (tmp_path / label).mkdir()
        d = _good_run(tmp_path / label, **kwargs)
        if damage:
            damage(d)
        problems = " | ".join(rm.verify_run_dir(d))
        for needle in expected:
            assert needle in problems, f"{label}: {needle!r} not in {problems!r}"


# --- credentials -------------------------------------------------------------


def _tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True)
    if out.returncode != 0:  # pragma: no cover - not a checkout
        pytest.skip("not a git checkout")
    return [REPO / line for line in out.stdout.split("\n") if line]


def test_no_modal_credential_is_committed():
    """Modal tokens are `ak-...` / `as-...` and `~/.modal.toml` holds them. The
    documented setup keeps both outside the repository; this fails if one ever
    lands in it."""
    token = re.compile(
        r"\b(ak|as)-[A-Za-z0-9]{16,}\b"                       # a literal Modal token
        r"|token_secret\s*[=:]\s*[\"']?[A-Za-z0-9]{8,}"        # one assigned inline
    )
    offenders = []
    for path in _tracked_files():
        if path.name == Path(__file__).name or not path.is_file():
            continue
        if path.suffix.lower() in {".png", ".jpg", ".pkl", ".npz", ".ico"}:
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:  # pragma: no cover
            continue
        if token.search(text.lower()):
            offenders.append(str(path.relative_to(REPO)))
    assert not offenders, f"Modal-shaped credential committed in: {offenders}"


def test_modal_toml_is_ignored():
    out = subprocess.run(["git", "check-ignore", "-q", ".modal.toml"], cwd=REPO)
    assert out.returncode == 0, ".modal.toml must be gitignored"
