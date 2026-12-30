"""Regression tests for RL, PPO, CBF, physics verifier, pipeline, and review-gate audit fixes."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pipeline_fixtures import Harness, fake_measure, metrics_for
from naigos.env.config import (
    MISSION_V1,
    RESOURCE_WORLD_L1,
    WEATHER_AR1,
    DetectionConfig,
    EnvConfig,
    MissionConfig,
    ResourceWorldConfig,
    TerrainConfig,
    WeatherConfig,
)
from naigos.env.flight_env import NaigosEnv, RewardTerms
from naigos.env.threats import red_scales_from_cfg
from naigos.pipeline import config as pcfg
from naigos.pipeline import evaluation, promotion, worker
from naigos.rl import physics_verifier, runmeta
from naigos.rl.cbf import (
    CBF_REASON_AUTHORITY,
    CBFConfig,
    _envelope_constraints,
    filter_action_diagnostics,
    make_policy_filter,
)
from naigos.rl.ppo import (
    PPOConfig,
    _update_cost_accum,
    active_agent_mask,
    init_learner,
    reset_cost_accum,
)
from naigos.rl.red_team import RedCurriculum
from naigos.rl.train import (
    _outcome_metrics,
    _physics_mission_diagnostics,
    _stalled_flights,
    evaluate,
    rollout_metrics,
)


def _zero_terms(w: int, s: int, b: int, **overrides) -> RewardTerms:
    z = np.zeros((w, s, b), dtype=np.float32)
    base = {
        "progress": z,
        "exposure": z,
        "lock_level": z,
        "envelope_dwell": z,
        "arrived": z,
        "diverted": z,
        "shotdown": z,
        "fuel_used": z,
        "g_excess": z,
        "terrain_violation": z,
        "ceiling_violation": z,
        "stall_violation": z,
        "bounds_violation": z,
        "out_of_fuel": z,
        "edge_proximity": z,
        "building_collision": z,
        "low_agl_dive": z,
        "step": np.broadcast_to(np.arange(s, dtype=np.float32)[None, :, None], (w, s, b)),
    }
    if "fuel_rtb" in RewardTerms._fields:
        base["fuel_rtb"] = z
    base.update(overrides)
    return RewardTerms(**base)


# --- Phase 0: Eval red_scales, mean_min_agl, mission survival, stall detection ---


def test_evaluate_tracks_live_red_scales():
    """evaluate() must apply supplied red_scales instead of staying stuck at env.cfg's level 0."""
    cur = RedCurriculum()
    base = EnvConfig(
        n_blue=2, n_threat=10, max_steps=15,
        terrain=TerrainConfig(nx=24, ny=24, cell=2_000.0),
        detection=DetectionConfig(los_samples=8),
    )
    cfg0 = cur.apply(base, 0.0)
    cfg1 = cur.apply(base, 1.0)
    env = NaigosEnv(cfg0, hmap=jnp.zeros((24, 24), dtype=jnp.float32))
    key = jax.random.PRNGKey(0)
    _, obs = env.reset(key)
    learner = init_learner(key, cfg0, PPOConfig(n_envs=2, n_steps=4), obs)

    ev0 = evaluate(env, learner.actor.params, 4, jax.random.PRNGKey(7), red_scales=red_scales_from_cfg(cfg0))
    ev1 = evaluate(env, learner.actor.params, 4, jax.random.PRNGKey(7), red_scales=red_scales_from_cfg(cfg1))
    # Level 1 has ~2x active threats and larger detection reach -> strictly higher exposure.
    assert ev1["exposure_early"] > ev0["exposure_early"]


def test_mean_min_agl_reduces_across_time_not_worlds():
    """alt_agl has shape (W, S, B); mean_min_agl must reduce across axis=1 (time)."""
    alt_agl = np.array([
        [[1000.0], [1000.0], [50.0], [1000.0]],
        [[1000.0], [1000.0], [1000.0], [1000.0]],
    ], dtype=np.float32)
    traj = {
        "terms": _zero_terms(2, 4, 1),
        "alive": np.ones((2, 4, 1), dtype=bool),
        "reached": np.zeros((2, 4, 1), dtype=bool),
        "diverted": np.zeros((2, 4, 1), dtype=bool),
        "outcome": np.zeros((2, 4, 1), dtype=np.uint8),
        "alt_agl": alt_agl,
        "cbf_feasible": np.ones((2, 4, 1), dtype=bool),
        "dt_s": np.ones((2, 4), dtype=np.float32),
        "mission_enabled": np.zeros((2, 4), dtype=bool),
    }
    final = SimpleNamespace(
        alive=np.ones((2, 1), dtype=bool),
        reached=np.zeros((2, 1), dtype=bool),
        resource=SimpleNamespace(
            diversion_active=np.zeros((2, 1, 2), dtype=bool),
            diverted=np.zeros((2, 1), dtype=bool),
            outcome=np.zeros((2, 1), dtype=np.uint8),
        ),
    )
    m = rollout_metrics(final, traj, n_worlds=2, n_blue=1)
    assert m["mean_min_agl"] == pytest.approx(525.0)


def test_mission_survival_rate_never_folds_safe_diversion():
    """Safe diversion in mission mode counts toward recovery_rate, NEVER survival_rate."""
    traj = {
        "terms": _zero_terms(1, 4, 2),
        "dt_s": np.ones((1, 4), dtype=np.float32),
        "mission_enabled": np.ones((1, 4), dtype=bool),
    }
    final = SimpleNamespace(
        alive=np.ones((1, 2), dtype=bool),
        reached=np.zeros((1, 2), dtype=bool),
        resource=SimpleNamespace(
            diversion_active=np.ones((1, 2, 2), dtype=bool),
            diverted=np.ones((1, 2), dtype=bool),
            outcome=np.full((1, 2), 2, dtype=np.uint8),  # OUTCOME_DIVERTED
        ),
        mission=SimpleNamespace(
            completed=np.zeros((1, 2), dtype=bool),
            recovered=np.ones((1, 2), dtype=bool),
        ),
    )
    m = _outcome_metrics(final, traj, n_worlds=1, n_blue=2)
    assert m["survival_rate"] == 0.0
    assert m["joint_mission_survival_rate"] == 0.0
    assert m["recovery_rate"] == 1.0
    assert m["safe_diversion_recovery_rate"] == 1.0
    assert "stalled_timeout_rate" in m


def test_stalled_flights_catches_micro_creep_and_reports_in_l1():
    """0.01 m/s micro-creep over 500 s (5 m total) must be flagged as stalled."""
    prog = np.full((1, 500, 1), 0.01, dtype=np.float32)
    traj = {
        "terms": _zero_terms(1, 500, 1, progress=prog),
        "dt_s": np.ones((1, 500), dtype=np.float32),
        "mission_enabled": np.zeros((1, 500), dtype=bool),
    }
    assert _stalled_flights(traj).tolist() == [[True]]

    final = SimpleNamespace(
        alive=np.ones((1, 1), dtype=bool),
        reached=np.zeros((1, 1), dtype=bool),
        resource=SimpleNamespace(
            diversion_active=np.ones((1, 1, 2), dtype=bool),
            diverted=np.zeros((1, 1), dtype=bool),
            outcome=np.full((1, 1), 7, dtype=np.uint8),  # OUTCOME_TIMEOUT
        ),
    )
    m = _outcome_metrics(final, traj, n_worlds=1, n_blue=1)
    assert m["stalled_timeout_rate"] == 1.0


def test_physics_mission_diagnostics_masks_post_terminal_steps():
    """Frozen post-terminal steps must not dilute CBF intervention metrics."""
    # Step 0 is live with a CBF intervention (diff=1.0); steps 1..9 are frozen (diff=0.0).
    req = np.zeros((1, 10, 1, 3), dtype=np.float32)
    exe = np.zeros((1, 10, 1, 3), dtype=np.float32)
    exe[0, 0, 0, 0] = 1.0
    outcome = np.ones((1, 10, 1), dtype=np.uint8)  # terminal from step 0 onward
    traj = {
        "terms": _zero_terms(1, 10, 1),
        "outcome": outcome,
        "dt_s": np.ones((1, 10), dtype=np.float32),
        "ground_velocity": np.zeros((1, 10, 1, 3), dtype=np.float32),
        "action_requested": req,
        "action_executed": exe,
        "cbf_reason_bits": np.zeros((1, 10, 1), dtype=np.uint16),
        "gust_enu": np.zeros((1, 10, 1, 3), dtype=np.float32),
        "mission_enabled": np.ones((1, 10), dtype=bool),
    }
    final = SimpleNamespace(
        resource=SimpleNamespace(initial_fuel=np.full((1, 1), 1000.0)),
        air=SimpleNamespace(fuel=np.full((1, 1), 990.0)),
    )
    live = np.zeros((1, 10, 1), dtype=np.float32)
    live[0, 0, 0] = 1.0
    diag = _physics_mission_diagnostics(final, traj, 1, 1, live=live)
    assert diag["cbf_intervention_rate"] == pytest.approx(1.0)
    assert diag["cbf_correction_mean"] == pytest.approx(1.0)


# --- Phase 0/1: PPO active mask & CMDP windowing ---


def test_active_agent_mask_excludes_mission_failed():
    cfg = EnvConfig(
        n_blue=2, n_threat=2, n_threat_active=0, max_steps=10,
        terrain=TerrainConfig(nx=16, ny=16, cell=1_000.0),
        detection=DetectionConfig(los_samples=8),
        mission=MissionConfig(model=MISSION_V1, family="transit", deadline_s=5.0),
    )
    env = NaigosEnv(cfg, hmap=jnp.zeros((16, 16)))
    state, _ = env.reset(jax.random.PRNGKey(0))
    marked = state._replace(
        mission=state.mission._replace(failed=jnp.array([True, False]))
    )
    np.testing.assert_array_equal(np.asarray(active_agent_mask(marked)), [False, True])


def test_cmdp_cost_window_caps_effective_memory_and_resets():
    cfg = EnvConfig(
        n_blue=2, n_threat=2, n_threat_active=0,
        terrain=TerrainConfig(nx=16, ny=16, cell=1_000.0),
        detection=DetectionConfig(los_samples=8),
    )
    env = NaigosEnv(cfg, hmap=jnp.zeros((16, 16)))
    key = jax.random.PRNGKey(0)
    _, obs = env.reset(key)
    learner = init_learner(key, cfg, PPOConfig(n_envs=2, n_steps=4, cost_window_episodes=100.0), obs)

    # Below window (50 episodes): exact accumulation.
    c, e = _update_cost_accum(learner, jnp.float32(5.0), jnp.float32(50.0), 100.0)
    assert float(c) == pytest.approx(5.0) and float(e) == pytest.approx(50.0)

    # Bank 10,000 zero-loss easy episodes; window caps effective memory at 100.
    learner = learner._replace(cost_accum=jnp.float32(0.0), episode_accum=jnp.float32(100.0))
    # Then 100 hard episodes with 50% loss -> rate rapidly jumps to 0.25 (> 0.10 budget) instead of 50/10100.
    c, e = _update_cost_accum(learner, jnp.float32(50.0), jnp.float32(100.0), 100.0)
    assert float(e) == pytest.approx(100.0)
    assert float(c / e) == pytest.approx(0.25)

    reset_l = reset_cost_accum(learner._replace(cost_accum=c, episode_accum=e), decay=0.0)
    assert float(reset_l.cost_accum) == 0.0 and float(reset_l.episode_accum) == 0.0


# --- Phase 2: CBF terrain CFIT & horizontal safety fixes ---


def test_cbf_terrain_commands_full_climb_and_reports_infeasible_on_cfit_dive():
    cfg = EnvConfig(n_blue=1, n_threat=2, n_threat_active=0, max_steps=5)
    env = NaigosEnv(cfg, hmap=jnp.zeros((cfg.terrain.ny, cfg.terrain.nx), dtype=jnp.float32))
    st, _ = env.reset(jax.random.PRNGKey(0))
    st_dive = st._replace(air=st.air._replace(
        pos=st.air.pos.at[0, 2].set(50.0),
        gamma=jnp.array([-0.35]),
        speed=jnp.array([280.0]),
    ))
    ob_dive = env.observe(st_dive)
    filt = make_policy_filter(CBFConfig(), cfg)
    safe, feas = filt(st_dive, ob_dive, jnp.array([[0.0, -1.0, 1.0]]))
    assert float(safe[0, 1]) == pytest.approx(1.0, abs=1e-4), "must command full max climb in CFIT dive"
    assert bool(feas[0]) is False, "unrecoverable CFIT dive must report feasible=False"

    # Weather diagnostics path must also set CBF_REASON_AUTHORITY and respect downdraft.
    cfg_w = cfg.replace(weather=WeatherConfig(model=WEATHER_AR1))
    safe_w, feas_w, bits_w = filter_action_diagnostics(
        CBFConfig(), cfg_w, jnp.zeros((cfg.terrain.ny, cfg.terrain.nx), dtype=jnp.float32),
        jnp.array([0.0, -1.0, 1.0]), st_dive.air.pos[0],
        jnp.float32(0.0), jnp.float32(-0.35), jnp.float32(0.0), jnp.float32(280.0),
        jnp.zeros((1, 3)), jnp.zeros(1), jnp.zeros(1, dtype=bool),
        jnp.array([0.0, 0.0, -15.0]), jnp.float32(0.6), st_dive.bounds,
    )
    assert float(safe_w[1]) == pytest.approx(1.0, abs=1e-4)
    assert bool(feas_w) is False
    assert int(bits_w) & CBF_REASON_AUTHORITY


def test_cbf_terrain_lookahead_pulls_up_for_approaching_ridge():
    """Level flight over flat valley floor approaching a cliff 400 m ahead must pull up early."""
    cfg = EnvConfig(
        n_blue=1, n_threat=1, n_threat_active=0,
        terrain=TerrainConfig(nx=64, ny=64, cell=100.0),
    )
    hmap = jnp.zeros((64, 64), dtype=jnp.float32)
    # Cliff of 500 m starting at x >= 2400 m (400 m ahead of x = 2000 m)
    hmap = hmap.at[:, 24:].set(500.0)
    env = NaigosEnv(cfg, hmap=hmap)
    st, _ = env.reset(jax.random.PRNGKey(0))
    st_ridge = st._replace(air=st.air._replace(
        pos=jnp.array([[2_000.0, 3_200.0, 450.0]]),
        psi=jnp.array([0.0]),
        gamma=jnp.array([0.0]),
        speed=jnp.array([250.0]),
    ))
    ob_ridge = env.observe(st_ridge)
    filt = make_policy_filter(CBFConfig(enable_bounds=False), cfg)
    safe, _ = filt(st_ridge, ob_ridge, jnp.array([[0.0, 0.0, 0.5]]))
    assert float(safe[0, 1]) > 0.2, "lookahead must command climb before hitting approaching ridge"


def test_cbf_horizontal_protects_randomized_bounds_and_moving_threats():
    cfg_mr = EnvConfig(n_blue=1, n_threat=2, n_threat_active=0, map_randomize=True, max_steps=5)
    env_mr = NaigosEnv(cfg_mr)
    st_mr, _ = env_mr.reset(jax.random.PRNGKey(42))
    x0, x1, y0, y1 = [float(v) for v in st_mr.bounds]
    assert x1 < cfg_mr.terrain.extent_x - 5_000.0
    st_edge = st_mr._replace(air=st_mr.air._replace(
        pos=jnp.array([[x1 - 100.0, 0.5 * (y0 + y1), 3_000.0]]),
        psi=jnp.array([0.0]),
        speed=jnp.array([250.0]),
    ))
    ob_edge = env_mr.observe(st_edge)
    filt = make_policy_filter(CBFConfig(), cfg_mr)
    safe, feas = filt(st_edge, ob_edge, jnp.array([[0.0, 0.0, 1.0]]))
    # Heading straight into the randomized east edge 100 m away must either intervene or report infeasible.
    assert (not bool(feas[0])) or float(safe[0, 2]) < 0.0 or abs(float(safe[0, 0])) > 0.1

    # Moving threat closing head-on increases required barrier RHS b vs stationary threat.
    cbf = CBFConfig()
    pos = jnp.array([50_000.0, 50_000.0, 4_000.0])
    vel = jnp.array([200.0, 0.0, 0.0])
    centers = jnp.array([[80_000.0, 50_000.0, 4_000.0]])
    radii = jnp.array([15_000.0])
    active = jnp.array([True])
    _, b_static = _envelope_constraints(cbf, pos, vel, centers, radii, active, threat_vel=jnp.zeros((1, 2)), psi=0.0)
    _, b_closing = _envelope_constraints(cbf, pos, vel, centers, radii, active, threat_vel=jnp.array([[-170.0, 0.0]]), psi=0.0)
    assert float(b_closing[0]) > float(b_static[0])


# --- Phase 3: Physics verifier, pipeline auto_promote/gates, modal_runs review gate ---


def test_physics_verifier_does_not_skip_stationary_live_aircraft():
    """A live aircraft erroneously frozen (pos == p0) must fail vehicle verification."""
    cfg = EnvConfig(
        n_blue=1, n_threat=2, n_threat_active=0, k_friend_obs=0, max_steps=3,
        terrain=TerrainConfig(nx=32, ny=32, cell=1_000.0),
        detection=DetectionConfig(los_samples=8),
        weather=WeatherConfig(model=WEATHER_AR1, estimate_noise_scale=0.0),
    )
    hmap = jnp.zeros((32, 32), dtype=jnp.float32)
    env = NaigosEnv(cfg, hmap=hmap)
    _, trace = env.rollout(jax.random.PRNGKey(1), lambda obs, k: jnp.zeros((1, 3)), n_steps=2)
    bad = jax.tree.map(lambda x: copy.deepcopy(np.asarray(x)), trace)
    # Tamper step 1 so live aircraft appears stationary (pos == pos_before).
    bad["pos"][1] = bad["pos_before"][1]
    rep = physics_verifier.verify_physics_trace(cfg, np.asarray(hmap), bad)
    assert not rep.ok and any("vehicle/fuel mismatch" in m for m in rep.mismatches)


class _MemDict:
    def __init__(self):
        self._data: dict = {}

    def put(self, key, value, *, skip_if_exists: bool = False) -> bool:
        if skip_if_exists and key in self._data:
            return False
        self._data[key] = copy.deepcopy(value)
        return True

    def get(self, key):
        v = self._data.get(key)
        return copy.deepcopy(v) if v is not None else None

    def pop(self, key):
        return self._data.pop(key)


def _with_mem_leases(h: Harness) -> Harness:
    from naigos.pipeline import leases

    h.leases = leases.LeaseManager(
        leases.DictLeaseStore(_MemDict()),
        now=h.clock,
        remote_state=h.modal.remote_state,
    )
    h.svc.leases = h.leases
    return h


def test_auto_promote_refuses_stale_champion_and_rechecks_reproduction(tmp_path):
    """Concurrent auto-promote evaluated against an older champion generation must not overwrite newer champion."""
    from test_pipeline_flow import _first_candidate, _new_day_candidate

    h = _with_mem_leases(Harness(tmp_path, config_changes={"auto_promote": False}))
    first = _first_candidate(h)
    worker.promote(h.svc, first, actor="op", rerun_measure=h.measure)

    # Evaluate second against Gen 1 (shadow), then advance champion to Gen 2 (third).
    second = _new_day_candidate(h, 0.85)
    third = _new_day_candidate(h, 0.95)
    worker.promote(h.svc, third, actor="op", rerun_measure=h.measure)
    assert promotion.read_champion(h.lay)["generation"] == 2
    before = h.champion_bytes()

    # Calling promote(..., rerun_measure=None) on second must fail CAS because it was evaluated against Gen 1.
    with pytest.raises(promotion.ChampionConflict):
        worker.promote(h.svc, second, actor="auto-promote", mode="auto", rerun_measure=None)
    assert h.champion_bytes() == before

    # Auto-promote with non-reproducing jitter must be refused before publishing.
    h2 = _with_mem_leases(Harness(tmp_path / "jitter", config_changes={"auto_promote": True}))
    calls = {"n": 0}
    base_m = fake_measure()

    def flaky(**kw):
        calls["n"] += 1
        out = base_m(**kw)
        if calls["n"] > 1:
            out["candidate"]["survival_rate"] -= 0.05
        return out

    h2.measure = flaky
    _first_candidate(h2)
    assert promotion.read_champion(h2.lay) is None


def test_pipeline_evaluation_runs_physics_verifier_for_weather_mission():
    cfg = EnvConfig(
        n_blue=1, n_threat=2, n_threat_active=0, k_friend_obs=1, max_steps=4,
        terrain=TerrainConfig(nx=24, ny=24, cell=1_000.0),
        detection=DetectionConfig(los_samples=8),
        weather=WeatherConfig(model=WEATHER_AR1, estimate_noise_scale=0.0),
        mission=MissionConfig(model=MISSION_V1, family="transit", deadline_s=20.0),
    )
    env = NaigosEnv(cfg, hmap=jnp.zeros((24, 24), dtype=jnp.float32))
    key = jax.random.PRNGKey(0)
    _, obs = env.reset(key)
    learner = init_learner(key, cfg, PPOConfig(n_envs=2, n_steps=4), obs)
    plan = {
        "seeds": [900001], "worlds_per_seed": 1, "red_level": 0.0,
        "use_cbf": False, "verifier_episodes": 1, "training_seeds": [0, 1],
    }
    res = evaluation.run_evaluation(env, plan, learner.actor.params)
    assert res["verifier"]["ok"] is True
    assert res["verifier"]["reports"][0]["physics_ok"] is True


def test_promotion_gates_enforce_stall_timeout_cbf_and_optional_champion_regressions():
    default_cfg = pcfg.load_default()
    assert default_cfg["evaluation"]["red_level"] > 0.0
    gates = default_cfg["gates"]

    base_ev = {
        "snapshot_id": "s-20260911-0123456789ab",
        "heldout": {"seeds": [900001, 900002], "worlds_per_seed": 8, "training_seeds": [0, 1], "use_cbf": True},
        "verifier": {"episodes": 4, "ok": True, "mismatches": []},
        "candidate": {
            **metrics_for(0.85),
            "stalled_timeout_rate": 0.0,
            "timeout_rate": 0.05,
            "cbf_infeasible_rate": 0.05,
            "fuel_loss_rate": 0.0,
            "building_collision_rate": 0.0,
        },
        "baselines": {"avoid_nap": metrics_for(0.55), "direct": metrics_for(0.3)},
        "champion": None,
    }
    assert promotion.decide(base_ev, gates, provenance_problems=[])["outcome"] == promotion.ELIGIBLE

    # Excessive stalled timeout rejected
    bad_stall = copy.deepcopy(base_ev)
    bad_stall["candidate"]["stalled_timeout_rate"] = 0.25
    assert promotion.decide(bad_stall, gates, provenance_problems=[])["outcome"] == promotion.REJECTED

    # Excessive CBF infeasibility under use_cbf=True rejected
    bad_cbf = copy.deepcopy(base_ev)
    bad_cbf["candidate"]["cbf_infeasible_rate"] = 0.40
    assert promotion.decide(bad_cbf, gates, provenance_problems=[])["outcome"] == promotion.REJECTED

    # Fuel / building regression against champion rejected
    bad_fuel = copy.deepcopy(base_ev)
    bad_fuel["champion"] = {"candidate_id": "c-prev", "metrics": dict(base_ev["candidate"])}
    bad_fuel["candidate"]["fuel_loss_rate"] = 0.15
    out = promotion.decide(bad_fuel, gates, provenance_problems=[])
    assert out["outcome"] == promotion.REJECTED
    assert any(c["gate"] == "vs_champion.fuel_loss_rate" and c["status"] == promotion.FAIL for c in out["checks"])


def test_modal_runs_blocks_full_scale_short_override_review_bypass(monkeypatch):
    import sys
    from pathlib import Path

    repo = str(Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from scripts import modal_runs as mr

    # Default short is not full-scale; overriding short past 200 iters IS full-scale.
    p_short = runmeta.resolve_profile("short")
    p_bypass = runmeta.resolve_profile("short", iterations=3000, n_envs=256)
    assert not mr._is_full_scale_run(p_short.name, p_short.iterations, p_short.total_env_steps)
    assert mr._is_full_scale_run(p_bypass.name, p_bypass.iterations, p_bypass.total_env_steps)

    code = {"commit": "a" * 40, "dirty": False}
    meta = runmeta.build_metadata(p_bypass, run_name="short-s0-20260909T000000Z", seed=0, synthetic=True, code=code)
    spec = {"profile": p_bypass.as_dict(), "run_name": meta["run_name"], "seed": 0, "synthetic": True, "aoi": None, "use_cbf": False}
    # No smoke marker -> even with skip_smoke_gate=True, full-scale run MUST be refused by verified_smoke_gate.
    monkeypatch.setattr(mr, "_read_volume_json", lambda _path: None)
    monkeypatch.setattr(mr, "_check_not_live", lambda _name: None)
    with pytest.raises(SystemExit):
        mr.submit_prepared(p_bypass, meta["run_name"], meta, spec, skip_smoke_gate=True)
