"""Audit regression tests for reward.py, verifier.py, and trajectory_recording.py."""

from __future__ import annotations

import dataclasses
import types

import jax.numpy as jnp
import numpy as np
import pytest

from naigos.env.config import (
    RESOURCE_WORLD_L1,
    DetectionConfig,
    EnvConfig,
    ResourceWorldConfig,
    TerrainConfig,
)
from naigos.env.flight_env import RewardTerms
from naigos.env.resource import OUTCOME_DIVERTED, OUTCOME_ONGOING, OUTCOME_TIMEOUT
from naigos.env.threats import RedScales
from naigos.rl import reward as rew
from naigos.rl import trajectory_recording as trec
from naigos.rl import verifier
from naigos.rl.reward import (
    RewardCurriculum,
    RewardWeights,
    compute,
    constraint_cost,
)

W = RewardWeights()


def _terms(**kw):
    """Build a single-agent RewardTerms (or namespace when extra fields are tested)."""
    z = jnp.zeros(1, dtype=jnp.float32)
    data = {f: z for f in RewardTerms._fields}
    extra = {}
    for k, v in kw.items():
        arr = jnp.array([v], dtype=jnp.float32)
        if k in data:
            data[k] = arr
        else:
            extra[k] = arr
    if extra:
        data.update(extra)
        return types.SimpleNamespace(**data)
    return RewardTerms(**data)


# --- 1. Uncapped loss/timeout PV & anti-loitering step_cost floor -------------


def test_advance_and_timeout_is_strictly_negative_across_curriculum():
    """Advancing 80-145 km in safe airspace then stalling to timeout must lose."""
    g = W.gamma
    for rate in (1.0, 0.35, 0.15, 0.0):
        w, _, _ = RewardCurriculum().weights_for(W, rate)
        for adv_steps in (133, 242):
            pv_adv = sum(
                float(compute(_terms(progress=600.0, step=t), w)[0]) * (g**t)
                for t in range(adv_steps)
            )
            pv_wait = sum(
                float(compute(_terms(step=t), w)[0]) * (g**t)
                for t in range(adv_steps, 499)
            )
            pv_timeout = float(compute(_terms(step=499), w, timed_out=True)[0]) * (g**499)
            total_pv = pv_adv + pv_wait + pv_timeout
            assert total_pv < -100.0, (rate, adv_steps, total_pv)


def test_late_loss_and_timeout_preserve_full_present_value_at_horizon():
    """With loss_discount_cap >= gamma**-499, PV does not decay past step 277."""
    g = W.gamma
    for step in (0, 150, 300, 499):
        loss_pv = float(compute(_terms(shotdown=1.0, step=step), W)[0]) * (g**step)
        to_pv = float(compute(_terms(step=step), W, timed_out=True)[0]) * (g**step)
        assert loss_pv == pytest.approx(-W.aircraft_loss - W.step_cost * (g**step), rel=1e-4)
        assert to_pv == pytest.approx(-W.timeout_penalty - W.step_cost * (g**step), rel=1e-4)


def test_step_cost_floor_keeps_loitering_negative_when_efficiency_is_zero():
    hot_w, s_hot, e_hot = RewardCurriculum().weights_for(W, shootdown_rate=0.9)
    assert e_hot == 0.0
    assert s_hot == 1.0
    assert hot_w.step_cost == pytest.approx(W.step_cost * W.step_cost_floor)
    assert hot_w.step_cost > 0.0
    assert float(compute(_terms(), hot_w)[0]) < 0.0


# --- 2. Horizon-equalized safe diversion -------------------------------------


def test_diverted_horizon_equalization_eliminates_early_divert_dominance():
    g = W.gamma
    pvs = []
    for step in (0, 86, 200, 450, 499):
        div_only = float(compute(_terms(diverted=1.0, step=step), W)[0]) + W.step_cost
        pvs.append(div_only * (g**step))
    # Present value of safe diversion is constant across all steps <= horizon.
    for pv in pvs[1:]:
        assert pv == pytest.approx(pvs[0], rel=1e-4)

    # Near-gate diversion (step 86, ~18.4 km progress) must lose to late primary
    # arrival (step 350, ~150 km progress), even with lock=0.5 on arrival.
    near_div_pv = (
        sum((g**t) * (18.4 / 86.0 * W.progress - W.step_cost) for t in range(86))
        + float(compute(_terms(diverted=1.0, step=86), W)[0]) * (g**86)
    )
    arr_350_pv = (
        sum((g**t) * (150.0 / 350.0 * W.progress - W.step_cost) for t in range(350))
        + float(compute(_terms(arrived=1.0, lock_level=0.5, step=350), W)[0]) * (g**350)
    )
    assert near_div_pv < arr_350_pv
    assert pvs[0] < float(compute(_terms(arrived=1.0, lock_level=1.0, step=350), W)[0]) * (g**350)

    # Disabling divert_horizon_steps=0 restores raw legacy diverted payout.
    legacy_w = dataclasses.replace(W, divert_horizon_steps=0.0)
    assert float(compute(_terms(diverted=1.0, step=86), legacy_w)[0]) == pytest.approx(
        W.diverted - W.step_cost
    )


# --- 3. RewardCurriculum loss_rate & objective_rate gating -------------------


def test_reward_curriculum_blocks_crash_shifting_and_corner_stalling():
    cur = RewardCurriculum()
    # Crash-shifting: zero shootdowns, high terrain/bounds loss rate.
    w_crash, s_crash, e_crash = cur.weights_for(W, shootdown_rate=0.0, loss_rate=0.8)
    assert e_crash == 0.0
    assert s_crash == 1.0
    assert w_crash.exposure == pytest.approx(W.exposure)

    # Corner-stalling: zero losses, zero objective completion -> full efficiency
    # penalties active (e=1), but survival shaping does NOT relax (s=1).
    w_stall, s_stall, e_stall = cur.weights_for(
        W, shootdown_rate=0.0, loss_rate=0.0, objective_rate=0.0
    )
    assert e_stall == 1.0
    assert s_stall == 1.0
    assert w_stall.step_cost == pytest.approx(W.step_cost)
    assert w_stall.exposure == pytest.approx(W.exposure)

    # Genuine competence: low loss + high objective -> survival relaxes to floor.
    w_good, s_good, e_good = cur.weights_for(
        W, shootdown_rate=0.02, loss_rate=0.05, objective_rate=0.8
    )
    assert e_good == 1.0
    assert s_good == pytest.approx(cur.survival_floor)
    assert w_good.exposure == pytest.approx(W.exposure * cur.survival_floor)


# --- 4. Temporary fuel_rtb reward & CMDP cost freeze -------------------------


def test_fuel_rtb_freezes_reward_and_constraint_cost_to_zero():
    flagged = _terms(
        progress=500.0,
        exposure=0.9,
        lock_level=1.0,
        envelope_dwell=2.0,
        shotdown=1.0,
        out_of_fuel=1.0,
        low_agl_dive=1.2,
        step=250.0,
        fuel_rtb=1.0,
    )
    assert float(compute(flagged, W, timed_out=True)[0]) == 0.0
    assert float(constraint_cost(flagged)[0]) == 0.0

    # Unflagged aircraft still pays full reward & cost normally.
    unflagged = _terms(shotdown=1.0, step=10.0, fuel_rtb=0.0)
    assert float(compute(unflagged, W)[0]) < -700.0
    assert float(constraint_cost(unflagged)[0]) == 1.0


# --- 5. Verifier fixes: low_agl_dive, fuel_rtb, building_collision, red_scales


def test_verifier_reward_cost_problems_checks_low_agl_dive_divert_and_fuel_rtb():
    zeros = np.zeros((3, 2), dtype=np.float32)
    step = np.broadcast_to(np.arange(3, dtype=np.float32)[:, None], (3, 2))
    low_dive = np.array([[0.0, 1.2], [0.5, 0.0], [0.0, 0.0]], dtype=np.float32)
    diverted = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    fuel_rtb = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    out_of_fuel = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    fields = {k: zeros for k in RewardTerms._fields}
    fields.update(
        step=step,
        low_agl_dive=low_dive,
        diverted=diverted,
        out_of_fuel=out_of_fuel,
    )
    fields["fuel_rtb"] = fuel_rtb
    terms = types.SimpleNamespace(**fields)
    outcomes = np.array(
        [
            [OUTCOME_ONGOING, OUTCOME_ONGOING],
            [OUTCOME_DIVERTED, OUTCOME_ONGOING],
            [OUTCOME_DIVERTED, OUTCOME_ONGOING],
        ],
        dtype=np.uint8,
    )

    r = np.asarray(compute(terms, W))
    c = np.asarray(constraint_cost(terms))
    assert r[2, 1] == 0.0 and c[2, 1] == 0.0
    assert verifier._reward_cost_problems(terms, outcomes, dataclasses.asdict(W), r, c) == []

    # Tampering reward by omitting low_agl_dive must be caught.
    r_bad = r.copy()
    r_bad[0, 1] -= W.low_agl_dive * 1.2
    probs = verifier._reward_cost_problems(terms, outcomes, dataclasses.asdict(W), r_bad, c)
    assert any("reward does not match" in p for p in probs)

    # Tampering cost by charging fuel_rtb step must be caught.
    c_bad = c.copy()
    c_bad[2, 1] = 1.0
    probs_c = verifier._reward_cost_problems(terms, outcomes, dataclasses.asdict(W), r, c_bad)
    assert any("CMDP cost" in p for p in probs_c)


def test_verifier_trace_handles_building_collision_without_phantom_shootdown():
    cfg = EnvConfig(
        n_blue=1,
        n_threat=1,
        n_threat_active=0,
        max_steps=2,
        terrain=TerrainConfig(nx=16, ny=16, cell=1_000.0),
        detection=DetectionConfig(los_samples=8),
    )
    hmap = np.zeros((16, 16), dtype=np.float32)
    z = np.zeros((2, 1), dtype=np.float32)
    bldg = np.array([[1.0], [0.0]], dtype=np.float32)
    terms_dict = {f: z for f in RewardTerms._fields}
    terms_dict["building_collision"] = bldg
    terms = RewardTerms(**terms_dict)
    traj = {
        "pos": np.array([[[5_000.0, 5_000.0, 150.0]], [[5_000.0, 5_000.0, 150.0]]], dtype=np.float32),
        "psi": z,
        "speed": np.full((2, 1), 180.0, dtype=np.float32),
        "alive": np.array([[False], [False]], dtype=bool),
        "reached": np.zeros((2, 1), dtype=bool),
        "threat_pos": np.array([[[12_000.0, 12_000.0, 0.0]], [[12_000.0, 12_000.0, 0.0]]], dtype=np.float32),
        "lock": np.zeros((2, 1, 1), dtype=np.float32),
        "terms": terms,
    }
    rep = verifier.verify_trace(cfg, hmap, traj, np.array([0]), np.array([False]))
    assert rep.ok, rep.mismatches
    assert rep.shootdowns == 0
    assert rep.total_cost == 1.0


def test_verifier_kind_params_respects_red_scales_and_ground_boost():
    cfg = EnvConfig(n_blue=1, n_threat=3, n_threat_active=3)
    kinds = np.array([0, 1, 2], dtype=np.int32)  # static_sam, mobile_ground, interceptor(airborne)
    easy = RedScales(
        detect=jnp.float32(0.55),
        lethal=jnp.float32(0.55),
        latency=jnp.float32(1.5),
        speed=jnp.float32(0.6),
        n_active=jnp.int32(3),
    )
    hard = RedScales(
        detect=jnp.float32(1.15),
        lethal=jnp.float32(1.10),
        latency=jnp.float32(0.8),
        speed=jnp.float32(1.1),
        n_active=jnp.int32(3),
    )
    kp_easy = verifier.kind_params_numpy(cfg, kinds, red_scales=easy)
    kp_hard = verifier.kind_params_numpy(cfg, kinds, red_scales=hard)
    assert kp_hard["detect_range"][0] > kp_easy["detect_range"][0]
    assert kp_hard["lethal_range"][0] > kp_easy["lethal_range"][0]
    assert kp_hard["reaction_latency"][0] < kp_easy["reaction_latency"][0]
    assert kp_hard["speed"][2] > kp_easy["speed"][2]
    # Airborne interceptor alt_max is not ground-boosted.
    assert kp_hard["alt_max"][2] == pytest.approx(kp_easy["alt_max"][2])
    if getattr(cfg, "red_ground_alt_boost", 0.0) > 0.0:
        assert kp_hard["alt_max"][0] > kp_easy["alt_max"][0]
        assert kp_hard["alt_max"][1] > kp_easy["alt_max"][1]
    if getattr(cfg.detection, "ground_emitter_boost_m", 0.0) > 0.0:
        assert kp_hard["emitter_height"][0] > kp_easy["emitter_height"][0]
        assert kp_hard["emitter_height"][2] == pytest.approx(kp_easy["emitter_height"][2])


# --- 6. Trajectory recording includes low_agl_dive, step, fuel_rtb -----------


def test_trajectory_recording_records_dive_step_and_fuel_rtb_freeze():
    cfg = EnvConfig(n_blue=2, n_threat=2, n_threat_active=0, k_threat_obs=2, k_friend_obs=1)
    t, b = 3, 2
    z = np.zeros((t, b), dtype=np.float32)
    terms_dict = {name: z.copy() for name in trec._REWARD_TERMS}
    terms_dict["diverted"] = z.copy()
    terms_dict["building_collision"] = z.copy()
    terms_dict["low_agl_dive"] = np.full((t, b), 0.75, dtype=np.float32)
    terms_dict["step"] = np.broadcast_to(np.arange(t, dtype=np.float32)[:, None], (t, b))
    terms_dict["fuel_rtb"] = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    terms_dict["out_of_fuel"] = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    ev = {
        "obs_ego": np.zeros((t, b, 10), dtype=np.float32),
        "obs_threats": np.zeros((t, b, 2, cfg.threat_feat_dim), dtype=np.float32),
        "obs_threat_mask": np.zeros((t, b, 2), dtype=bool),
        "obs_friends": np.zeros((t, b, 1, cfg.friend_feat_dim), dtype=np.float32),
        "obs_friend_mask": np.zeros((t, b, 1), dtype=bool),
        "action_requested": np.zeros((t, b, 3), dtype=np.float32),
        "action_executed": np.zeros((t, b, 3), dtype=np.float32),
        "cbf_feasible": np.ones((t, b), dtype=bool),
        "terms": terms_dict,
        "fuel_before": np.full((t, b), 100.0, dtype=np.float32),
        "fuel_after": np.full((t, b), 90.0, dtype=np.float32),
        "alive": np.ones((t, b), dtype=bool),
        "reached": np.zeros((t, b), dtype=bool),
        "diverted": np.zeros((t, b), dtype=bool),
        "outcome": np.zeros((t, b), dtype=np.uint8),
        "done": np.array([False, False, True], dtype=bool),
        "route": np.zeros((t, 3), dtype=np.float32),
    }
    schema = trec.build_schema(cfg, ev)
    assert {"reward/low_agl_dive", "reward/step", "reward/fuel_rtb"} <= set(schema.field_map)
    ep, st, rst, _ = trec.episode_layout(ev["done"], True, -1, 0)
    chunk = trec.to_chunk(cfg, ev, episode=ep, step=st, reset=rst, iteration=0)
    np.testing.assert_array_equal(chunk["reward/low_agl_dive"], terms_dict["low_agl_dive"])
    np.testing.assert_array_equal(chunk["reward/step"], terms_dict["step"])
    np.testing.assert_array_equal(chunk["reward/fuel_rtb"], terms_dict["fuel_rtb"])
    # fuel_rtb step has constraint_cost zeroed!
    assert float(chunk["constraint_cost/aircraft_loss"][1, 0]) == 0.0
