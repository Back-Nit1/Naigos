"""Tests for threat-spawn separation, safe respawn, and low_agl_dive CFIT risk."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from naigos.env import flight_env, terrain as terrain_mod, threats as threats_mod
from naigos.env.config import EnvConfig
from naigos.env.flight_env import NaigosEnv, RewardTerms
from naigos.env.theatre_bridge import env_from_theatre


def _assert_no_blue_in_lethal_envelope(cfg: EnvConfig, state: flight_env.EnvState, label: str) -> None:
    params = threats_mod.per_threat_params(cfg, state.threats.kind, state.red_scales)
    eff_lethal = np.asarray(params["lethal_range"])
    active = np.asarray(state.threats.active)
    tpos = np.asarray(state.threats.pos)  # (T, 3)
    bpos = np.asarray(state.air.pos)      # (B, 3)

    lethal_mask = active & (eff_lethal > 0.0)
    if not np.any(lethal_mask):
        return

    diff_3d = tpos[lethal_mask, None, :] - bpos[None, :, :]
    dist_2d = np.linalg.norm(diff_3d[..., :2], axis=-1)
    dist_3d = np.linalg.norm(diff_3d, axis=-1)
    min_2d = dist_2d - eff_lethal[lethal_mask, None]
    min_3d = dist_3d - eff_lethal[lethal_mask, None]

    assert np.all(min_2d > 0.0), (
        f"{label}: active threat spawned with blue inside 2D lethal_range "
        f"(min margin = {float(np.min(min_2d)):.1f} m)"
    )
    assert np.all(min_3d > 0.0), (
        f"{label}: active threat spawned with blue inside 3D slant lethal_range "
        f"(min margin = {float(np.min(min_3d)):.1f} m)"
    )


@pytest.mark.parametrize("route_mode", ["legacy", "diverse"])
def test_synthetic_spawn_separation_multi_seed(route_mode: str):
    cfg = EnvConfig(route_mode=route_mode)
    env = NaigosEnv(cfg)
    reset_jit = jax.jit(env.reset)
    for seed in range(25):
        state, _ = reset_jit(jax.random.PRNGKey(seed))
        _assert_no_blue_in_lethal_envelope(cfg, state, f"synthetic/{route_mode}/seed={seed}")


@pytest.mark.parametrize("route_mode", ["legacy", "diverse"])
def test_tehran_spawn_separation_multi_seed(route_mode: str):
    cfg_base, hmap, _ = env_from_theatre(aoi="tehran_basin")
    cfg = cfg_base.replace(route_mode=route_mode)
    env = NaigosEnv(cfg, hmap=hmap)
    reset_jit = jax.jit(env.reset)
    for seed in range(25):
        state, _ = reset_jit(jax.random.PRNGKey(100 + seed))
        _assert_no_blue_in_lethal_envelope(cfg, state, f"tehran/{route_mode}/seed={seed}")


def test_reroll_threats_and_reset_route_preserve_separation():
    cfg_base, hmap, _ = env_from_theatre(aoi="tehran_basin")
    env = NaigosEnv(cfg_base, hmap=hmap)
    route = jnp.array([jnp.deg2rad(135.0), 6.0], dtype=jnp.float32)
    state, _ = jax.jit(env.reset_route)(jax.random.PRNGKey(7), route)
    _assert_no_blue_in_lethal_envelope(cfg_base, state, "tehran/reset_route")

    state2 = jax.jit(env.reroll_threats)(state, jax.random.PRNGKey(99))
    _assert_no_blue_in_lethal_envelope(cfg_base, state2, "tehran/reroll_threats")


@pytest.mark.parametrize("route_mode", ["legacy", "diverse"])
def test_respawn_avoids_threat_near_default_spawn(route_mode: str):
    cfg = EnvConfig(route_mode=route_mode)
    env = NaigosEnv(cfg)
    state, _ = env.reset(jax.random.PRNGKey(0))

    # Place threat 0 (a static SAM with 18 km lethal range) right on top of
    # where respawn(key=42) would normally place aircraft 0, while disabling
    # all other threats so the far end of the spawn line is clearly safe.
    respawn_key = jax.random.PRNGKey(42)
    no_threats_state = state._replace(
        threats=state.threats._replace(active=jnp.zeros_like(state.threats.active))
    )
    baseline_respawn = env.respawn(
        no_threats_state, respawn_key, jnp.array([True, False, False, False])
    )
    default_xy = baseline_respawn.air.pos[0, :2]
    g_def = terrain_mod.sample_height(state.hmap, cfg.terrain, default_xy[0:1], default_xy[1:2])[0]

    threat_pos = state.threats.pos.at[0].set(jnp.array([default_xy[0], default_xy[1], g_def + 5.0]))
    threat_kind = state.threats.kind.at[0].set(jnp.int32(0))  # static_sam, lethal=18km
    threat_active = jnp.zeros_like(state.threats.active).at[0].set(True)
    hazard_state = state._replace(
        threats=state.threats._replace(pos=threat_pos, kind=threat_kind, active=threat_active)
    )

    safe_respawn = jax.jit(env.respawn)(
        hazard_state, respawn_key, jnp.array([True, False, False, False])
    )
    new_pos = safe_respawn.air.pos[0]
    slant = float(jnp.linalg.norm(new_pos - threat_pos[0]))
    eff_lethal = float(cfg.threat_kinds[0].lethal_range * cfg.red_lethal_scale)
    assert slant > eff_lethal + cfg.spawn_threat_clearance_m, (
        f"respawn({route_mode}) did not escape threat envelope: slant={slant:.1f} m, "
        f"required>{eff_lethal + cfg.spawn_threat_clearance_m:.1f} m"
    )


def test_low_agl_dive_signal():
    cfg = EnvConfig(n_threat_active=0)
    env = NaigosEnv(cfg)
    state, _ = env.reset(jax.random.PRNGKey(3))

    ground = terrain_mod.sample_height(
        state.hmap, cfg.terrain, state.air.pos[:, 0], state.air.pos[:, 1]
    )
    # Place aircraft at 300 m AGL:
    #   0: level flight (gamma = 0)
    #   1: climbing (gamma = +0.25)
    #   2: steep low-AGL dive (gamma = -0.30, speed = 200 m/s -> dive_rate ~ 59 m/s)
    #   3: steep low-AGL dive, but already dead (frozen)
    pos = state.air.pos.at[:, 2].set(ground + 300.0)
    gamma = jnp.array([0.0, 0.25, -0.30, -0.30], dtype=jnp.float32)
    speed = jnp.full((cfg.n_blue,), 200.0, dtype=jnp.float32)
    alive = jnp.array([True, True, True, False])
    test_state = state._replace(
        air=state.air._replace(pos=pos, gamma=gamma, speed=speed),
        alive=alive,
    )

    # Command each aircraft to hold its respective flight-path angle
    action = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.7, 0.5],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    _, _, terms, _, _ = env.step(test_state, action)

    assert float(terms.low_agl_dive[0]) == 0.0, "level flight should have zero low_agl_dive"
    assert float(terms.low_agl_dive[1]) == 0.0, "climbing flight should have zero low_agl_dive"
    assert float(terms.low_agl_dive[2]) > 0.0, "steep low-AGL dive should have positive low_agl_dive"
    assert float(terms.low_agl_dive[3]) == 0.0, "dead/frozen aircraft should have zero low_agl_dive"


def test_reward_terms_backward_compatible():
    z = jnp.zeros((2,), dtype=jnp.float32)
    # 16 positional args (legacy callers) should still succeed with default low_agl_dive=0.0
    t = RewardTerms(*([z] * 16))
    assert float(t.low_agl_dive) == 0.0
