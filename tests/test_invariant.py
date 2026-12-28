"""The hard invariant: blue is purely evasive and has no weapon.

prompt.md s0 calls this non-negotiable, so it is enforced by a test rather than
by a comment. If someone adds an "engage" axis to the action space, or a head to
the actor, or a target-selection field to the observation, this file fails.
"""

from __future__ import annotations

import ast
import inspect

import jax
import jax.numpy as jnp
import pytest

from naigos.env import flight_env, obs
from naigos.env.config import BLUE_ACTION_NAMES, EnvConfig
from naigos.rl import cbf, networks, policies, ppo, red_team, reward

OFFENSIVE_WORDS = ("fire", "engage", "shoot", "attack", "strike", "weapon", "missile_launch",
                   "suppress", "retaliate", "target_select", "munition")


def test_action_space_and_actor_output_are_exactly_three_flight_controls():
    assert BLUE_ACTION_NAMES == ("bank_cmd", "gamma_cmd", "throttle_cmd")
    assert EnvConfig().action_dim == 3

    cfg = EnvConfig()
    env = flight_env.NaigosEnv(cfg)
    _, o = env.reset(jax.random.PRNGKey(0))
    actor = networks.Actor(cfg)
    p = actor.init(jax.random.PRNGKey(1), o.ego, o.threats, o.threat_mask, o.friends, o.friend_mask)
    mean, _ = actor.apply(p, o.ego, o.threats, o.threat_mask, o.friends, o.friend_mask)
    assert mean.shape == (cfg.n_blue, 3), "blue gained an action dimension"


def test_env_ignores_any_extra_action_dimension():
    """Even if a caller passes a 4th channel, the env must not read it."""
    cfg = EnvConfig()
    env = flight_env.NaigosEnv(cfg)
    st, _ = env.reset(jax.random.PRNGKey(0))
    a3 = jnp.zeros((cfg.n_blue, 3)).at[:, 0].set(0.3)
    a4 = jnp.concatenate([a3, jnp.ones((cfg.n_blue, 1))], axis=-1)
    s1, *_ = env.step(st, a3)
    s2, *_ = env.step(st, a4)
    assert jnp.allclose(s1.air.pos, s2.air.pos)


def test_no_offensive_capability_in_blue_facing_modules():
    """No module, function, class or class member a blue agent runs through may
    be named for an offensive capability, and no source in them may define one as
    an identifier, argument, keyword or string key."""
    offenders = []
    for mod in (flight_env, obs, networks, policies, ppo, reward, cbf, red_team):
        names = set(dir(mod))
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__.startswith("naigos."):
                names |= {f"{cls.__name__}.{m}" for m in vars(cls)}
                names |= {f"{cls.__name__}.{m}" for m in vars(cls).get("__annotations__", {})}
        offenders += [f"{mod.__name__}.{n}" for n in sorted(names)
                      if any(w in n.lower() for w in OFFENSIVE_WORDS)]
        # exact matches in the syntax tree catch locals, arguments and dict keys,
        # which `dir` cannot see; prose that merely mentions a word does not match
        for node in ast.walk(ast.parse(inspect.getsource(mod))):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                ident = node.name
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                ident = node.id
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                ident = node.attr
            elif isinstance(node, (ast.arg, ast.keyword)):
                ident = node.arg
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                ident = node.value
            else:
                continue
            if ident is not None and ident.lower() in OFFENSIVE_WORDS:
                offenders.append(f"{mod.__name__}:{node.lineno} {ident!r}")
    assert not offenders, offenders


def test_threats_are_environment_not_controlled_by_blue():
    """The red policy signature must not accept a blue action."""
    sig = inspect.signature(red_team.scripted_red)
    assert "action" not in sig.parameters
    assert "blue_action" not in sig.parameters


def test_learned_red_refuses_rather_than_silently_stubbing():
    with pytest.raises(NotImplementedError):
        red_team.LearnedRedStub()(None, None, None, None, None, None, None)
