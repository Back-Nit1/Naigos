"""Edge-distance ego features: behind a flag, appended, body frame, absolute metres."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from naigos.env.config import EnvConfig
from naigos.env.flight_env import NaigosEnv
from naigos.env.obs import POS_SCALE, edge_distances
from naigos.rl import checkpoint as ck
from naigos.rl.checkpoint import (
    load as load_checkpoint,
    obs_config_from_blob,
    require_actor_ego_dim,
    resolve_dynamic_checkpoint,
)
from naigos.rl.networks import Actor
from naigos.rl.ppo import PPOConfig, init_learner
from naigos.rl.red_team import RedCurriculum
from naigos.rl.reward import RewardCurriculum, RewardWeights

CFG = EnvConfig(n_blue=3, n_threat=8, n_threat_active=6, max_steps=40)

# a 100 x 40 km box
X_MIN, X_MAX, Y_MIN, Y_MAX = 0.0, 100_000.0, 0.0, 40_000.0


def _obs(cfg):
    return NaigosEnv(cfg).reset(jax.random.PRNGKey(0))[1]


def test_flag_off_is_the_old_ten_wide_ego():
    assert CFG.ego_dim == 10
    off = _obs(CFG)
    on = _obs(CFG.replace(obs_edge_features=True))
    assert off.ego.shape == (CFG.n_blue, 10)
    np.testing.assert_array_equal(np.asarray(off.ego), np.asarray(on.ego[:, :10]))


def test_flag_on_appends_four():
    cfg = CFG.replace(obs_edge_features=True)
    assert cfg.ego_dim == 14
    o = _obs(cfg)
    assert o.ego.shape == (cfg.n_blue, 14)
    assert bool(jnp.all(jnp.isfinite(o.ego)))
    assert bool(jnp.all((o.ego[:, 10:] >= 0.0) & (o.ego[:, 10:] <= 2.0)))


def test_heading_east_and_north():
    x, y = 20_000.0, 15_000.0
    pos = jnp.array([[x, y]])
    east = edge_distances(pos, jnp.array([0.0]), X_MIN, X_MAX, Y_MIN, Y_MAX)[0]
    want = np.clip(np.array([X_MAX - x, Y_MAX - y, y - Y_MIN, x - X_MIN]) / POS_SCALE, 0.0, 2.0)
    np.testing.assert_allclose(np.asarray(east), want, rtol=1e-5)

    # +90 deg: forward is north, left is west, right is east, back is south
    north = edge_distances(pos, jnp.array([jnp.pi / 2]), X_MIN, X_MAX, Y_MIN, Y_MAX)[0]
    f, l, r, b = want
    np.testing.assert_allclose(np.asarray(north), [l, b, f, r], rtol=1e-5)


def test_clipped_to_two():
    # on the west edge facing east, 100 km of room = exactly 2.0; a wider box clips
    pos = jnp.array([[0.0, 20_000.0]])
    d = edge_distances(pos, jnp.array([0.0]), X_MIN, X_MAX, Y_MIN, Y_MAX)[0]
    assert float(d[0]) == pytest.approx(2.0)
    assert float(d[3]) == 0.0
    wide = edge_distances(pos, jnp.array([0.0]), X_MIN, 300_000.0, Y_MIN, Y_MAX)[0]
    assert float(wide[0]) == 2.0


def test_outside_the_box_is_zero():
    pos = jnp.array([[-1_000.0, 20_000.0], [50_000.0, 41_000.0], [101_000.0, -5.0]])
    d = edge_distances(pos, jnp.array([0.0, 1.0, -2.0]), X_MIN, X_MAX, Y_MIN, Y_MAX)
    np.testing.assert_array_equal(np.asarray(d), np.zeros((3, 4)))


def test_actor_width_mismatch_is_refused():
    o = _obs(CFG)
    params = Actor(CFG).init(jax.random.PRNGKey(1), o.ego, o.threats, o.threat_mask, o.friends, o.friend_mask)
    require_actor_ego_dim(params, CFG, "ten-wide")
    with pytest.raises(SystemExit, match="10-wide ego observation but this env builds 14"):
        require_actor_ego_dim(params, CFG.replace(obs_edge_features=True), "ten-wide")


def test_checkpoint_obs_config_round_trip_and_dynamic_resolution(tmp_path):
    # A 10-wide (no edge features) checkpoint round-trips with obs_edge_features=False.
    ppo = PPOConfig(n_envs=1, n_steps=2, n_epochs=1, n_minibatches=1)
    key = jax.random.PRNGKey(0)
    learner = init_learner(key, CFG, ppo, _obs(CFG))
    ten_wide_path = ck.save(
        tmp_path / "ckpt_000001",
        learner=learner,
        key=key,
        iteration=1,
        red_level=0.0,
        shootdown_rate=0.0,
        survival_rate=1.0,
        survival_w=1.0,
        efficiency_w=0.0,
        history=[{"iter": 0}],
        env_cfg=CFG,
        ppo_cfg=ppo,
        red_curriculum=RedCurriculum(),
        reward_curriculum=RewardCurriculum(),
        reward_weights_base=RewardWeights(),
        wall_s=0.0,
    )
    ten_blob = load_checkpoint(ten_wide_path)
    ten_obs_cfg = obs_config_from_blob(ten_blob)
    assert ten_obs_cfg["obs_edge_features"] is False
    require_actor_ego_dim(ten_blob["actor"], CFG.replace(**ten_obs_cfg), ten_wide_path)

    # Legacy metadata-free blobs default to obs_edge_features=False; explicit True is preserved.
    assert obs_config_from_blob({"actor": {}}) == {"obs_edge_features": False}
    assert obs_config_from_blob({"env_cfg": {"obs_edge_features": True}}) == {"obs_edge_features": True}

    # If a dynamic checkpoint is available in checkpoints/ or runs/, its obs_config matches its actor.
    try:
        dyn = resolve_dynamic_checkpoint("auto")
    except FileNotFoundError:
        return
    dyn_blob = load_checkpoint(dyn)
    dyn_obs_cfg = obs_config_from_blob(dyn_blob)
    require_actor_ego_dim(dyn_blob["actor"], CFG.replace(**dyn_obs_cfg), dyn)
