"""Regression tests for environment, physics, detection, timeout, and RTB audit fixes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from naigos.env import (
    airframe as af_mod,
    decision as d_mod,
    decision_env as de_mod,
    detection as det_mod,
    mission as mission_mod,
    resource as resource_mod,
    terrain as terrain_mod,
    threats as threats_mod,
)
from naigos.env.config import (
    MISSION_V1,
    RESOURCE_WORLD_L1,
    THREAT_INTERCEPTOR,
    THREAT_MOBILE,
    THREAT_STATIC_SAM,
    WEATHER_AR1,
    EnvConfig,
    MissionConfig,
    ResourceWorldConfig,
    TerrainConfig,
    ThreatKindConfig,
    WeatherConfig,
)
from naigos.env.flight_env import NaigosEnv
from naigos.env.threats import RedScales


def _zero_policy(n_blue: int):
    return lambda obs, key: jnp.zeros((n_blue, 3), dtype=jnp.float32)


def test_rollout_forwards_red_scales_stateless_and_recurrent():
    cfg = EnvConfig(n_blue=2, n_threat=10, n_threat_active=5, max_steps=4)
    env = NaigosEnv(cfg)
    hard_scales = RedScales(
        detect=jnp.float32(1.15),
        lethal=jnp.float32(1.0),
        latency=jnp.float32(0.8),
        speed=jnp.float32(1.15),
        n_active=jnp.float32(10.0),
    )

    final_default, _ = env.rollout(jax.random.PRNGKey(0), _zero_policy(2))
    final_hard, _ = env.rollout(jax.random.PRNGKey(0), _zero_policy(2), red_scales=hard_scales)
    assert int(final_default.threats.active.sum()) == 5
    assert int(final_hard.threats.active.sum()) == 10
    assert float(final_hard.red_scales.detect) == pytest.approx(1.15)

    class _RecPolicy:
        initial_memory = jnp.zeros((2, 4), dtype=jnp.float32)

        def __call__(self, obs, key, mem):
            return jnp.zeros((2, 3), dtype=jnp.float32), mem

    final_rec, _ = env.rollout(
        jax.random.PRNGKey(0), _RecPolicy(), route=jnp.array([0.0, 0.0]), red_scales=hard_scales
    )
    assert int(final_rec.threats.active.sum()) == 10
    assert float(final_rec.red_scales.detect) == pytest.approx(1.15)


def test_mission_timeout_freezes_live_mask_no_post_timeout_kills_or_exposure():
    cfg = EnvConfig(
        n_blue=1,
        max_steps=10,
        dt=2.0,
        resource=ResourceWorldConfig(model=RESOURCE_WORLD_L1),
        mission=MissionConfig(model=MISSION_V1, family="transit", deadline_s=6.0),
    )
    env = NaigosEnv(cfg)
    st, _ = env.reset(jax.random.PRNGKey(1))
    # Place an active static SAM right beside aircraft 0.
    tpos = st.threats.pos.at[0].set(st.air.pos[0] + jnp.array([1000.0, 0.0, -2495.0]))
    tkind = st.threats.kind.at[0].set(THREAT_STATIC_SAM)
    tact = st.threats.active.at[0].set(True)
    st = st._replace(threats=st.threats._replace(pos=tpos, kind=tkind, active=tact))

    timed_out_step = None
    for i in range(10):
        st, _, terms, done, _ = env.step(st, jnp.zeros((1, 3)))
        if timed_out_step is None and bool(st.mission.failed[0]):
            timed_out_step = i + 1
            assert timed_out_step == 3
            assert bool(done)
            assert bool(st.alive[0])
        elif timed_out_step is not None:
            # Post-timeout steps must stay completely frozen with zero exposure/lock/kills.
            assert bool(st.alive[0])
            assert float(terms.exposure[0]) == 0.0
            assert float(terms.lock_level[0]) == 0.0
            assert float(terms.envelope_dwell[0]) == 0.0
            assert float(terms.shotdown[0]) == 0.0


def test_respawn_shifts_mission_deadline_by_current_step():
    cfg = EnvConfig(
        n_blue=2,
        max_steps=30,
        dt=2.0,
        resource=ResourceWorldConfig(model=RESOURCE_WORLD_L1),
        mission=MissionConfig(model=MISSION_V1, family="transit", deadline_s=10.0),
    )
    env = NaigosEnv(cfg)
    st, _ = env.reset(jax.random.PRNGKey(2))
    # Advance past the initial deadline_step=5.
    for _ in range(6):
        st, *_ = env.step(st, jnp.zeros((2, 3)))
    assert int(st.t) == 6
    assert bool(jnp.all(st.mission.failed))

    st_r = env.respawn(st, jax.random.PRNGKey(99), jnp.array([True, False]))
    assert int(st_r.mission.deadline_step[0]) == 6 + 5
    assert not bool(st_r.mission.failed[0])
    st_after, *_ = env.step(st_r, jnp.zeros((2, 3)))
    assert not bool(st_after.mission.failed[0])


def test_baseline_v0_simultaneous_crash_and_arrival_does_not_grant_arrival():
    cfg = EnvConfig(n_blue=1, n_threat_active=0)
    env = NaigosEnv(cfg)
    st, _ = env.reset(jax.random.PRNGKey(3))
    obj_xy = st.objective[0, :2]
    g = terrain_mod.sample_height(st.hmap, cfg.terrain, obj_xy[0:1], obj_xy[1:2])[0]
    crash_pos = jnp.array([[obj_xy[0], obj_xy[1], g + 5.0]])
    st = st._replace(air=st.air._replace(pos=crash_pos))
    st2, _, terms, done, _ = env.step(st, jnp.array([[0.0, -1.0, -1.0]]))
    assert not bool(st2.alive[0])
    assert not bool(st2.reached[0])
    assert float(terms.arrived[0]) == 0.0
    assert float(terms.terrain_violation[0]) == 1.0
    assert bool(done)


def test_high_water_mark_progress_blocks_yoyo_farming():
    cfg = EnvConfig(n_blue=1, n_threat_active=0, max_steps=50)
    env = NaigosEnv(cfg)
    st, _ = env.reset(jax.random.PRNGKey(5))
    init_dist = float(st.best_dist[0])

    # Advance toward objective for 5 steps.
    prog_fwd = 0.0
    for _ in range(5):
        st, _, terms, _, _ = env.step(st, jnp.array([[0.0, 0.0, 1.0]]))
        prog_fwd += float(terms.progress[0])
    assert prog_fwd > 1_000.0
    best_after_fwd = float(st.best_dist[0])
    assert best_after_fwd == pytest.approx(init_dist - prog_fwd, abs=5.0)

    # Retreat away from objective by flipping heading 180 deg, then turn back.
    st = st._replace(air=st.air._replace(psi=st.air.psi + jnp.pi))
    for _ in range(5):
        st, _, terms, _, _ = env.step(st, jnp.array([[0.0, 0.0, 1.0]]))
        assert float(terms.progress[0]) == 0.0

    # Fly back toward the objective across already-visited ground: must earn 0 until beating best_dist.
    st = st._replace(air=st.air._replace(psi=st.air.psi - jnp.pi))
    reapproach_prog = 0.0
    for _ in range(4):
        st, _, terms, _, _ = env.step(st, jnp.array([[0.0, 0.0, 1.0]]))
        reapproach_prog += float(terms.progress[0])
    assert reapproach_prog == 0.0


def test_stall_timeout_triggers_on_circling_or_micro_creep_and_respects_progress():
    cfg = EnvConfig(
        n_blue=1, n_threat_active=0, max_steps=100, dt=2.0,
        stall_timeout_s=10.0, stall_min_progress_mps=5.0,
    )
    env = NaigosEnv(cfg)
    st, _ = env.reset(jax.random.PRNGKey(7))
    # Fly perpendicular/away (zero progress): must stall-timeout at 5 steps (10 s).
    st = st._replace(air=st.air._replace(psi=st.air.psi + jnp.pi))
    for i in range(6):
        st, _, terms, done, info = env.step(st, jnp.array([[0.0, 0.0, 0.0]]))
        if i < 4:
            assert not bool(st.timed_out[0])
        elif i == 4:
            assert bool(st.timed_out[0])
            assert bool(info["stall_timeout"][0])
            assert int(st.resource.outcome[0]) == resource_mod.OUTCOME_TIMEOUT
            assert bool(done)

    # Normal forward flight must NOT stall-timeout.
    st_ok, _ = env.reset(jax.random.PRNGKey(7))
    for _ in range(8):
        st_ok, _, _, done_ok, _ = env.step(st_ok, jnp.array([[0.0, 0.0, 0.5]]))
    assert not bool(st_ok.timed_out[0])
    assert not bool(done_ok)


def test_fuel_exhaustion_baseline_rtb_reroutes_and_stops_dry_thrust():
    # 1. Baseline-v0: exhausting fuel latches fuel_rtb, reroutes objective->start_pos,
    # emits terms.fuel_rtb=1.0, terms.out_of_fuel=0.0, and prevents dry acceleration/climb.
    cfg = EnvConfig(n_blue=1, n_threat_active=0, max_steps=40)
    env = NaigosEnv(cfg)
    st, _ = env.reset(jax.random.PRNGKey(11))
    start_pos = np.asarray(st.start_pos[0])
    # Move aircraft 20 km east, nearly empty fuel, cruising at 180 m/s.
    st = st._replace(
        air=st.air._replace(
            pos=st.air.pos.at[0, 0].add(20_000.0),
            fuel=jnp.array([0.05], dtype=jnp.float32),
            speed=jnp.array([180.0], dtype=jnp.float32),
        )
    )
    st1, _, terms1, _, info1 = env.step(st, jnp.array([[0.0, 1.0, 1.0]]))
    assert bool(st1.alive[0])
    assert bool(st1.fuel_rtb[0])
    assert bool(info1["fuel_rtb"][0])
    assert float(terms1.fuel_rtb[0]) == 1.0
    assert float(terms1.out_of_fuel[0]) == 0.0
    assert float(terms1.progress[0]) == 0.0
    np.testing.assert_allclose(np.asarray(st1.objective[0]), start_pos, atol=1e-4)

    # Subsequent steps while dry: full throttle & climb command must NOT accelerate or climb!
    z_dry0 = float(st1.air.pos[0, 2])
    v_dry0 = float(st1.air.speed[0])
    st_cur = st1
    for _ in range(10):
        st_cur, _, t_cur, _, _ = env.step(st_cur, jnp.array([[0.0, 1.0, 1.0]]))
        assert float(t_cur.fuel_rtb[0]) == 1.0
        assert float(t_cur.out_of_fuel[0]) == 0.0
    assert float(st_cur.air.speed[0]) < v_dry0
    assert float(st_cur.air.speed[0]) <= cfg.airframe.v_stall + 1e-2 + max(0.0, v_dry0 - 100.0)
    assert float(st_cur.air.pos[0, 2]) <= z_dry0 + 1e-2

    # 2. L1 endurance mode: fuel exhaustion remains terminal with fuel_rtb == 0.0.
    cfg_l1 = EnvConfig(
        n_blue=1, n_threat_active=0, max_steps=20,
        resource=ResourceWorldConfig(model=RESOURCE_WORLD_L1),
    )
    env_l1 = NaigosEnv(cfg_l1)
    st_l1, _ = env_l1.reset(jax.random.PRNGKey(11))
    st_l1 = st_l1._replace(air=st_l1.air._replace(fuel=jnp.array([0.05], dtype=jnp.float32)))
    st_l1_2, _, terms_l1, _, _ = env_l1.step(st_l1, jnp.array([[0.0, 0.0, 1.0]]))
    assert not bool(st_l1_2.alive[0])
    assert float(terms_l1.out_of_fuel[0]) == 1.0
    assert float(terms_l1.fuel_rtb[0]) == 0.0


def test_flat_terrain_sam_locks_and_closes_low_agl_invulnerability_band():
    cfg = EnvConfig()
    hmap = jnp.zeros((cfg.terrain.ny, cfg.terrain.nx), dtype=jnp.float32)
    tparams = threats_mod.per_threat_params(cfg, jnp.array([THREAT_STATIC_SAM], dtype=jnp.int32))
    tpos = jnp.array([[50_000.0, 50_000.0, 5.0]])
    tact = jnp.array([True])

    for alt in (35.0, 55.0, 80.0, 100.0):
        bpos = jnp.array([[54_000.0, 50_000.0, alt]])
        res = det_mod.detection_probability(
            hmap, cfg.terrain, cfg.detection, bpos, jnp.array([0.0]), tpos, tparams, tact
        )
        assert float(res["vis"][0, 0]) > 0.95, f"flat-ground vis too low at {alt} m AGL"
        pd = float(res["pd"][0, 0])
        # Static SAM equilibrium lock must clear lock_threshold=0.60 at 80-100m AGL!
        if alt >= 80.0:
            lock_eq = (tparams["lock_gain"][0] * pd) / max(tparams["lock_decay"][0] * (1.0 - pd), 1e-6)
            assert float(lock_eq) > cfg.detection.lock_threshold

    # Even with an explicit alt_min=60m threat (e.g. theatre medium_sam_acquisition),
    # 35-59 m AGL must still have positive engagement hazard (no 0.0 cliff).
    high_floor_cfg = EnvConfig(threat_kinds=(ThreatKindConfig(alt_min=60.0, lethal_range=18_000.0),))
    tp2 = threats_mod.per_threat_params(high_floor_cfg, jnp.array([0], dtype=jnp.int32))
    in_env, firing, haz = det_mod.engagement(
        high_floor_cfg.detection,
        jnp.array([[0.9]]),
        jnp.array([[20.0]]),
        jnp.array([[4_000.0]]),
        jnp.array([40.0]),
        jnp.array([40.0]),
        tp2,
        dt=2.0,
    )
    assert float(in_env[0, 0]) > 0.2
    assert float(haz[0]) > 0.0


def test_harder_runs_elevate_ground_sam_radar_emitter_and_alt_max():
    cfg = EnvConfig()
    easy = RedScales(
        detect=jnp.float32(0.55), lethal=jnp.float32(0.45),
        latency=jnp.float32(2.0), speed=jnp.float32(0.6), n_active=jnp.float32(5.0),
    )
    hard = RedScales(
        detect=jnp.float32(1.15), lethal=jnp.float32(1.0),
        latency=jnp.float32(0.8), speed=jnp.float32(1.15), n_active=jnp.float32(16.0),
    )
    kinds = jnp.array([THREAT_STATIC_SAM, THREAT_MOBILE, THREAT_INTERCEPTOR], dtype=jnp.int32)
    p_easy = threats_mod.per_threat_params(cfg, kinds, easy)
    p_hard = threats_mod.per_threat_params(cfg, kinds, hard)

    # Ground threats scale alt_max and emitter_offset upward in harder runs.
    assert float(p_easy["alt_max"][1]) == pytest.approx(4_500.0)
    assert float(p_hard["alt_max"][1]) == pytest.approx(9_000.0)
    assert float(p_hard["emitter_offset"][0]) > float(p_easy["emitter_offset"][0]) + 100.0
    assert float(p_hard["emitter_offset"][1]) > float(p_easy["emitter_offset"][1]) + 100.0
    # Airborne interceptor keeps its own alt_max and base emitter offset.
    assert float(p_hard["alt_max"][2]) == pytest.approx(float(p_easy["alt_max"][2]))
    assert float(p_hard["emitter_offset"][2]) == pytest.approx(cfg.detection.emitter_height_m)

    # At 7,500 m AMSL, mobile_ground cannot engage at easy (alt_max=4500) but DOES at hard (alt_max=9000).
    _, _, haz_easy = det_mod.engagement(
        cfg.detection, jnp.ones((3, 1)), jnp.full((3, 1), 20.0),
        jnp.full((3, 1), 3_000.0), jnp.array([7_500.0]), jnp.array([7_500.0]),
        {k: v[1:2] for k, v in p_easy.items()}, dt=2.0,
    )
    _, _, haz_hard = det_mod.engagement(
        cfg.detection, jnp.ones((1, 1)), jnp.full((1, 1), 20.0),
        jnp.full((1, 1), 3_000.0), jnp.array([7_500.0]), jnp.array([7_500.0]),
        {k: v[1:2] for k, v in p_hard.items()}, dt=2.0,
    )
    assert float(haz_easy[0]) == 0.0
    assert float(haz_hard[0]) > 0.05


def test_exponential_track_integration_prevents_one_step_wipeout():
    cfg = EnvConfig(dt=2.0)
    kinds = jnp.array([THREAT_STATIC_SAM, THREAT_MOBILE, THREAT_INTERCEPTOR], dtype=jnp.int32)
    tparams = threats_mod.per_threat_params(cfg, kinds)
    lock0 = jnp.ones((3, 1), dtype=jnp.float32)

    lock_zero = det_mod.update_track(lock0, jnp.zeros((3, 1)), tparams, cfg.dt)
    # Exact exp(-decay*dt): SAM/mobile ~0.449, interceptor ~0.333 (well above CONTACT_THRESHOLD=0.05).
    assert float(lock_zero[0, 0]) == pytest.approx(np.exp(-0.40 * 2.0), abs=1e-4)
    assert float(lock_zero[2, 0]) == pytest.approx(np.exp(-0.55 * 2.0), abs=1e-4)
    assert float(lock_zero[2, 0]) > threats_mod.CONTACT_THRESHOLD * 5.0

    # Brief dip to pd=0.2 keeps SAM/mobile above lock_threshold=0.60.
    lock_dip = det_mod.update_track(lock0, jnp.full((3, 1), 0.2), tparams, cfg.dt)
    assert float(lock_dip[0, 0]) >= cfg.detection.lock_threshold
    assert float(lock_dip[1, 0]) >= cfg.detection.lock_threshold


def test_weather_low_density_true_stall_and_propulsive_throttle():
    wcfg = WeatherConfig(
        model=WEATHER_AR1,
        altitude_knots_m=(0.0, 12_000.0),
        wind_enu_mps=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        density_ratio=(0.5, 0.5),
        temperature_k=(288.15, 216.65),
        sensing_attenuation=(1.0, 1.0),
        turbulence_intensity_mps=(0.0, 0.0),
    )
    cfg = EnvConfig(weather=wcfg, n_blue=1, n_threat_active=0)
    env = NaigosEnv(cfg)
    st, _ = env.reset(jax.random.PRNGKey(0))
    for _ in range(15):
        st, _, terms, _, _ = env.step(st, jnp.array([[0.0, 0.0, -1.0]]))
    true_stall = cfg.airframe.v_stall / np.sqrt(0.5)
    assert float(st.air.speed[0]) == pytest.approx(true_stall, abs=0.5)
    assert float(terms.stall_violation[0]) == 1.0
    # Propulsive burn at true_stall > v_stall must exceed pure base burn.
    assert float(terms.fuel_used[0]) > cfg.airframe.burn_base * cfg.dt + 0.1


def test_mission_recovery_all_families_and_waypoints_above_terrain_in_bounds():
    for family in ("transit", "multi_leg", "time_on_station", "survey_corridor"):
        cfg = EnvConfig(
            n_blue=1, n_threat_active=0, max_steps=10,
            resource=ResourceWorldConfig(model=RESOURCE_WORLD_L1),
            mission=MissionConfig(model=MISSION_V1, family=family, deadline_s=20.0),
        )
        env = NaigosEnv(cfg)
        st, _ = env.reset(jax.random.PRNGKey(13))
        gate0 = st.resource.diversion_pos[0, 0]
        st = st._replace(air=st.air._replace(pos=gate0[None, :]))
        st2, _, terms, done, _ = env.step(st, jnp.array([[0.0, 0.0, -1.0]]))
        assert bool(done), family
        assert float(terms.diverted[0]) == 1.0, family
        assert bool(st2.mission.recovered[0]), family
        assert int(st2.mission.outcome[0]) == mission_mod.OUTCOME_RECOVERED, family

    # Mountainous terrain + narrow play box: intermediate waypoints stay above terrain & inside bounds.
    tcfg = TerrainConfig(nx=32, ny=32, cell=1_000.0)
    hmap = jnp.full((32, 32), 3_800.0, dtype=jnp.float32)
    bounds = jnp.array([2_000.0, 28_000.0, 2_000.0, 12_000.0], dtype=jnp.float32)
    start = jnp.array([[4_000.0, 3_500.0, 1_500.0]])
    obj = jnp.array([[26_000.0, 3_500.0, 1_000.0]])
    rec = jnp.zeros((1, 2, 3))
    act = jnp.ones((1, 2), dtype=bool)
    ms = mission_mod.initial_state(
        MissionConfig(model=MISSION_V1, family="survey_corridor"),
        jax.random.PRNGKey(0), start, obj, rec, act, 2.0,
        hmap=hmap, terrain_cfg=tcfg, bounds=bounds,
    )
    pts = ms.stage_pos[0]
    assert bool(jnp.all(pts[:, 0] >= bounds[0])) and bool(jnp.all(pts[:, 0] <= bounds[1]))
    assert bool(jnp.all(pts[:, 1] >= bounds[2])) and bool(jnp.all(pts[:, 1] <= bounds[3]))
    assert bool(jnp.all(pts[:, 2] >= 3_800.0 + 200.0 - 1e-3))


def test_decision_env_leaving_progress_is_zero_not_minus_billion():
    cfg = EnvConfig(
        n_blue=2, n_threat_active=0,
        resource=ResourceWorldConfig(model=RESOURCE_WORLD_L1),
    )
    env = NaigosEnv(cfg)
    denv = de_mod.DecisionEnv(env, card=d_mod.MissionCard(min_team=2), decider=d_mod.always(d_mod.ABORT))
    ds = denv.reset(jax.random.PRNGKey(0))
    _, _, terms, _, _ = denv.step(ds, jnp.zeros((2, 3)))
    assert bool(jnp.all(terms.progress == 0.0))


def test_nan_and_inf_actions_are_sanitized():
    cfg = EnvConfig(n_blue=2, n_threat_active=2, max_steps=10)
    env = NaigosEnv(cfg)
    st, _ = env.reset(jax.random.PRNGKey(0))
    bad_act = jnp.array([[jnp.nan, jnp.inf, -jnp.inf], [jnp.nan, jnp.nan, jnp.nan]])
    st2, obs2, terms, _, _ = env.step(st, bad_act)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(st2.air))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(obs2))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(terms))
