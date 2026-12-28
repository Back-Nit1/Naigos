"""The env contract: pure reset/step, jit-able, vmap-able, fixed shapes."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from naigos.env.config import EnvConfig
from naigos.env.flight_env import NaigosEnv

CFG = EnvConfig(n_blue=3, n_threat=8, n_threat_active=6, max_steps=40)


def straight(obs, key):
    h = jnp.arctan2(obs.ego[:, 4], obs.ego[:, 5])
    return jnp.stack([jnp.clip(h * 2.0, -1, 1), jnp.zeros_like(h), jnp.full_like(h, 0.6)], -1)


def test_shapes_are_fixed_under_jit_at_any_active_threat_count():
    for n_threat_active in (0, 3, CFG.n_threat_active, 8):
        cfg = EnvConfig(n_blue=3, n_threat=8, n_threat_active=n_threat_active, max_steps=10)
        env = NaigosEnv(cfg)
        st, o = env.reset(jax.random.PRNGKey(0))
        assert st.air.pos.shape == (cfg.n_blue, 3)
        assert st.lock.shape == (cfg.n_threat, cfg.n_blue)
        assert o.ego.shape == (cfg.n_blue, cfg.ego_dim)
        assert o.threats.shape == (cfg.n_blue, cfg.k_threat_obs, cfg.threat_feat_dim)
        assert o.threat_mask.shape == (cfg.n_blue, cfg.k_threat_obs)
        assert o.friends.shape == (cfg.n_blue, cfg.k_friend_obs, cfg.friend_feat_dim)
        s2, o2, terms, done, info = jax.jit(env.step)(st, jnp.zeros((cfg.n_blue, 3)))
        assert s2.air.pos.shape == st.air.pos.shape and o2.threats.shape == o.threats.shape, n_threat_active
        assert done.dtype == jnp.bool_


def test_reset_is_deterministic_in_the_key():
    env = NaigosEnv(CFG)
    a, _ = env.reset(jax.random.PRNGKey(3))
    b, _ = env.reset(jax.random.PRNGKey(3))
    c, _ = env.reset(jax.random.PRNGKey(4))
    assert jnp.allclose(a.air.pos, b.air.pos)
    assert not jnp.allclose(a.air.pos, c.air.pos)


def test_vmapped_rollout_and_observations_are_finite_and_padded_with_zeros():
    env = NaigosEnv(CFG)
    n = 4
    final, traj = jax.jit(jax.vmap(lambda k: env.rollout(k, straight)))(jax.random.split(jax.random.PRNGKey(0), n))
    assert traj["pos"].shape == (n, CFG.max_steps, CFG.n_blue, 3)
    assert final.alive.shape == (n, CFG.n_blue)
    assert jnp.all(jnp.isfinite(traj["pos"]))
    st, o = env.reset(jax.random.PRNGKey(2))
    for arr in (o.ego, o.threats, o.friends):
        assert jnp.all(jnp.isfinite(arr))
    # masked slots must be exactly zero so pooling cannot read padding
    assert jnp.all(o.threats[~o.threat_mask] == 0.0)
    assert jnp.all(o.friends[~o.friend_mask] == 0.0)


def test_masked_neighbour_slots_never_include_self():
    env = NaigosEnv(CFG)
    st, o = env.reset(jax.random.PRNGKey(0))
    # a friendly slot at exactly zero relative position would be self
    rel = o.friends[..., :3]
    is_self = (jnp.linalg.norm(rel, axis=-1) < 1e-9) & o.friend_mask
    assert not bool(jnp.any(is_self))


def test_dead_aircraft_stop_moving():
    env = NaigosEnv(CFG)
    st, _ = env.reset(jax.random.PRNGKey(0))
    st = st._replace(alive=jnp.array([True, False, False]))
    s2, *_ = env.step(st, jnp.full((CFG.n_blue, 3), 0.5))
    assert not jnp.allclose(s2.air.pos[0], st.air.pos[0])
    assert jnp.allclose(s2.air.pos[1:], st.air.pos[1:])


def test_no_threats_means_no_detections():
    cfg = EnvConfig(n_blue=3, n_threat=8, n_threat_active=0, max_steps=30)
    env = NaigosEnv(cfg)
    final, traj = env.rollout(jax.random.PRNGKey(0), straight)
    assert float(traj["terms"].exposure.max()) == 0.0
    assert float(traj["terms"].shotdown.sum()) == 0.0
