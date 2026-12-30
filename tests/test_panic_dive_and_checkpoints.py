"""Tests for panic-dive reward shaping, agent notes in metadata/traces, and dynamic checkpoints."""

from __future__ import annotations

import json
import os
import time
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from naigos.env.config import EnvConfig
from naigos.env.flight_env import NaigosEnv, RewardTerms
from naigos.rl import checkpoint as ckpt
from naigos.rl import runmeta
from naigos.rl import trajectory_recording as trec
from naigos.rl.ppo import PPOConfig, greedy_policy, init_learner
from naigos.rl.reward import RewardCurriculum, RewardWeights, compute
from naigos.trajectory import TrajectoryReader


def _base_terms(**overrides):
    z = jnp.zeros(1, dtype=jnp.float32)
    d = {f: z for f in RewardTerms._fields}
    for k, v in overrides.items():
        if k in d:
            d[k] = jnp.array([v], dtype=jnp.float32)
    return RewardTerms(**d)


def _terms_with_dive(dive_val: float, **overrides):
    base = _base_terms(**overrides)
    data = {f: getattr(base, f) for f in RewardTerms._fields}
    data["low_agl_dive"] = jnp.array([dive_val], dtype=jnp.float32)
    return types.SimpleNamespace(**data)


# --- Task 1: RewardWeights.low_agl_dive -------------------------------------


def test_low_agl_dive_is_penalised_and_scales_with_the_survival_weight():
    w = RewardWeights()
    assert w.low_agl_dive == -2.0

    base_no_field = _base_terms(progress=500.0, exposure=0.2)
    base_zero = _terms_with_dive(0.0, progress=500.0, exposure=0.2)
    diving = _terms_with_dive(1.0, progress=500.0, exposure=0.2)

    r_no_field = float(compute(base_no_field, w)[0])
    r_zero = float(compute(base_zero, w)[0])
    r_diving = float(compute(diving, w)[0])

    assert r_zero == pytest.approx(r_no_field, abs=1e-6)
    assert r_diving == pytest.approx(r_zero - 2.0, abs=1e-6)
    assert r_diving < r_zero

    w = RewardWeights()
    scaled = w.scaled(survival_w=0.6, efficiency_w=1.0)
    assert scaled.low_agl_dive == pytest.approx(-1.2)

    cur = RewardCurriculum()
    hot_w, s_hot, _ = cur.weights_for(w, shootdown_rate=0.9)
    cool_w, s_cool, _ = cur.weights_for(w, shootdown_rate=0.0)
    assert hot_w.low_agl_dive == pytest.approx(w.low_agl_dive * s_hot)
    assert cool_w.low_agl_dive == pytest.approx(w.low_agl_dive * s_cool)
    assert abs(hot_w.low_agl_dive) > abs(cool_w.low_agl_dive)


# --- Task 2: PANIC_DIVE_AGENT_NOTE in runmeta & trajectory recording --------


def test_panic_dive_note_reexported_and_in_runmeta():
    note = runmeta.PANIC_DIVE_AGENT_NOTE
    assert trec.PANIC_DIVE_AGENT_NOTE == note
    assert ckpt.PANIC_DIVE_AGENT_NOTE == note
    assert "low_agl_dive" in note
    assert "CFIT" in note

    prof = runmeta.PROFILES["smoke"]
    meta = runmeta.build_metadata(prof, run_name="smoke-test", seed=0, synthetic=True)
    assert "agent_notes" in meta
    assert note in meta["agent_notes"]
    assert "agent_notes" not in runmeta.IDENTITY_KEYS

    man = runmeta.build_manifest(
        run_name="smoke-test",
        job_id="job-1",
        profile="smoke",
        gpu="T4",
        timeout_s=600,
        max_retries=1,
        checkpoint_every=3,
    )
    assert "agent_notes" in man
    assert note in man["agent_notes"]


def test_panic_dive_note_in_trajectory_recording(tmp_path):
    cfg = EnvConfig(n_blue=2, n_threat=3, n_threat_active=3, max_steps=15)
    env = NaigosEnv(cfg)
    _, obs = env.reset(jax.random.PRNGKey(0))
    ppo = PPOConfig(n_envs=2, n_steps=8, n_minibatches=2)
    learner = init_learner(jax.random.PRNGKey(1), cfg, ppo, obs)
    pol = greedy_policy(learner.actor.params, cfg, family=ppo.policy_family)

    _, traj = jax.jit(jax.vmap(lambda k: env.rollout(k, pol, record=True)))(
        jax.random.split(jax.random.PRNGKey(2), 2)
    )
    ev = traj.pop("evidence")
    pol_id = trec.policy_record("greedy-actor", cfg, family=ppo.policy_family, version=ppo.policy_version)
    assert runmeta.PANIC_DIVE_AGENT_NOTE in pol_id.configuration["agent_notes"]

    env_rec = trec.environment_record(cfg, env.fixed_hmap)
    assert runmeta.PANIC_DIVE_AGENT_NOTE in env_rec["agent_notes"]

    rec = trec.RecordingConfig(enabled=True, root=str(tmp_path / "traj"), description="custom eval")
    entry = trec.record_rollouts(rec, env, ev, label="panic-note-check", seed=2, policy=pol_id)
    reader = TrajectoryReader(entry["path"])
    meta = reader.metadata
    assert "custom eval" in meta.description
    assert runmeta.PANIC_DIVE_AGENT_NOTE in meta.description
    assert meta.description.count(runmeta.PANIC_DIVE_AGENT_NOTE) == 1
    assert runmeta.PANIC_DIVE_AGENT_NOTE in meta.provenance.policy.configuration["agent_notes"]
    assert runmeta.PANIC_DIVE_AGENT_NOTE in meta.provenance.environment_configuration["agent_notes"]


# --- Task 3: Dynamic checkpoints --------------------------------------------


def _make_fake_orbax_ckpt(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "_METADATA").write_text("{}\n")
    return path


def _can_symlink(tmp_path: Path) -> bool:
    """False on Windows without Developer Mode, where publishing uses latest.json alone."""
    probe = tmp_path / ".symlink_probe"
    try:
        os.symlink("target", probe)
    except OSError:
        return False
    else:
        probe.unlink(missing_ok=True)
        return True


def test_publish_and_resolve_dynamic_checkpoint_and_prune(tmp_path):
    symlinks = _can_symlink(tmp_path)
    dest = tmp_path / "checkpoints"
    stale_1 = _make_fake_orbax_ckpt(dest / "theatre_old")
    stale_2 = _make_fake_orbax_ckpt(dest / "ckpt_000010")
    active = _make_fake_orbax_ckpt(dest / "ckpt_000050")
    (dest / "theatre.json").write_text('{"aoi": "tehran"}\n')

    # Publish ckpt_000010 first
    ptr = ckpt.publish_dynamic_checkpoint(stale_2, dest, meta={"iter": 10, "checkpoint": "theatre_old"})
    if symlinks:
        assert ptr == (dest / ckpt.DYNAMIC_POINTER_NAME).resolve().parent / ckpt.DYNAMIC_POINTER_NAME or ptr.name == "latest"
    else:
        assert ptr == stale_2.resolve()
    assert (dest / "latest").is_symlink() == symlinks
    assert ckpt.resolve_dynamic_checkpoint("auto", search_roots=(dest,)) == stale_2.resolve()
    assert ckpt.resolve_dynamic_checkpoint("latest", search_roots=(dest,)) == stale_2.resolve()
    assert ckpt.resolve_dynamic_checkpoint(None, search_roots=(dest,)) == stale_2.resolve()

    meta_doc = json.loads((dest / ckpt.DYNAMIC_POINTER_META).read_text(encoding="utf-8"))
    assert meta_doc["iter"] == 10
    assert meta_doc["checkpoint"] == stale_2.name
    assert runmeta.PANIC_DIVE_AGENT_NOTE in meta_doc["agent_notes"]

    # Republish to ckpt_000050 with prune_stale=True
    ptr2 = ckpt.publish_dynamic_checkpoint(active, dest, meta={"iter": 50}, prune_stale=True)
    if not symlinks:
        assert ptr2 == active.resolve()
    assert ckpt.resolve_dynamic_checkpoint("auto", search_roots=(dest,)) == active.resolve()
    assert active.exists()
    assert not stale_1.exists()
    assert not stale_2.exists()
    assert (dest / "theatre.json").exists()
    assert (dest / "latest").is_symlink() == symlinks
    assert (dest / "latest.json").is_file()


def test_resolve_dynamic_checkpoint_fallbacks_and_errors(tmp_path):
    empty = tmp_path / "empty_ckpts"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="No dynamic checkpoint found"):
        ckpt.resolve_dynamic_checkpoint("auto", search_roots=(empty,))

    # Fallback 2: latest.json without latest symlink
    ckpts_root = tmp_path / "ckpts"
    c1 = _make_fake_orbax_ckpt(ckpts_root / "ckpt_000005")
    (ckpts_root / "latest.json").write_text(json.dumps({"checkpoint": "ckpt_000005"}))
    assert ckpt.resolve_dynamic_checkpoint("auto", search_roots=(ckpts_root,)) == c1.resolve()

    # Fallback 3: mtime scan across nested runs/<run>/ckpt_*
    runs_root = tmp_path / "runs"
    old_c = _make_fake_orbax_ckpt(runs_root / "run_a" / "ckpt_000001")
    new_c = _make_fake_orbax_ckpt(runs_root / "run_b" / "ckpt_000002")
    now = time.time()
    os.utime(old_c, (now - 100, now - 100))
    os.utime(new_c, (now, now))
    assert ckpt.resolve_dynamic_checkpoint("auto", search_roots=(empty, runs_root)) == new_c.resolve()

    # Explicit run directory resolves to highest-iteration ckpt_*
    run_dir = tmp_path / "explicit_run"
    _make_fake_orbax_ckpt(run_dir / "ckpt_000003")
    c9 = _make_fake_orbax_ckpt(run_dir / "ckpt_000009")
    assert ckpt.resolve_dynamic_checkpoint(run_dir) == c9
