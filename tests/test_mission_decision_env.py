"""Decisions flown closed-loop through the real environment."""

from __future__ import annotations

import dataclasses
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from naigos.env import decision as d
from naigos.env import decision_env as de
from naigos.env.config import BLUE_ACTION_NAMES, RESOURCE_WORLD_L1, EnvConfig, ResourceWorldConfig
from naigos.env.flight_env import NaigosEnv
from naigos.rl.train import direct_route_policy

CFG = EnvConfig(n_threat_active=0,
                resource=ResourceWorldConfig(model=RESOURCE_WORLD_L1, fuel_budget_ratio=(2.5, 3.0)))
INNER = NaigosEnv(CFG)
CARD = d.MissionCard(min_team=1, deadline_s=990.0, hold_max_s=80.0)
NEVER = d.NEVER


def fly(card=CARD, scenario=d.Scenario(), decider=d.rule_decide, inner=INNER, worlds=2, steps=500):
    env = de.DecisionEnv(inner, card, scenario, decider)

    def one(k):
        def body(s, _):
            s, *_ = env.step(s, direct_route_policy(s.obs, k))
            return s, (s.choice, s.lead, s.safety, s.leaving)

        return jax.lax.scan(body, env.reset(k), None, length=steps)

    return jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(0), worlds))


def seen(choices):
    return {d.CHOICES[int(i)] for i in np.unique(np.asarray(choices))}


SUPPORT = dataclasses.replace(CARD, support_required=True)
APPROVAL = dataclasses.replace(CARD, approval_required=True)


@pytest.mark.parametrize("card, scenario, decider, outcome", [
    (CARD, d.Scenario(), d.rule_decide, d.PRIMARY),
    (SUPPORT, d.Scenario(), d.rule_decide, d.PRIMARY),
    (SUPPORT, d.Scenario(support_lost_step=40), d.rule_decide, d.JUSTIFIED_ABORT),
    (APPROVAL, d.Scenario(), d.rule_decide, d.PRIMARY),
    (APPROVAL, d.Scenario(approval_step=NEVER), d.rule_decide, d.JUSTIFIED_ABORT),
    (CARD, d.Scenario(), d.always(d.CONTINUE), d.UNAUTHORIZED),
    (CARD, d.Scenario(), d.always(d.ABORT), d.UNJUSTIFIED_ABORT),
    (CARD, d.Scenario(), d.always(d.DIVERT), d.UNJUSTIFIED_ABORT),
])
def test_paired_scenarios_end_as_the_rules_say(card, scenario, decider, outcome):
    s, _ = fly(card, scenario, decider)
    assert (np.asarray(s.outcome) == outcome).all(), np.asarray(s.outcome)


def test_short_weather_hold_resumes_and_finishes():
    s, (c, *_) = fly(CARD, d.Scenario(weather_closed_step=40, weather_reopened_step=70))
    assert "HOLD" in seen(c) and (np.asarray(s.outcome) == d.PRIMARY).all()


def test_unapproved_commit_never_completes_the_task():
    s, _ = fly(APPROVAL, d.Scenario(approval_step=NEVER), d.always(d.COMMIT))
    assert not np.isin(np.asarray(s.outcome), [d.PRIMARY, d.UNAUTHORIZED]).any()
    assert int(s.violations.sum()) > 0


def test_lead_hands_off_before_leaving_and_the_task_continues():
    env = de.DecisionEnv(INNER, CARD)
    s = env.reset(jax.random.PRNGKey(0))
    a = jnp.zeros((4, 3))
    s = s._replace(risk_s=jnp.array([0.0, 0.0, 0.0, 0.0]))
    # the lead alone reaches its sustained-risk limit
    f_s = s._replace(risk_s=jnp.array([CARD.risk_persist_s, 0.0, 0.0, 0.0]))
    h = env._decide(f_s, INNER.observe(f_s.env))
    assert int(h.choice[0]) == d.HAND_OFF and int(h.lead) == 1 and not bool(h.leaving[0])
    after, *_ = env.step(h, a)
    assert int(after.choice[0]) == d.DIVERT and bool(after.leaving[0]) and int(after.lead) == 1
    assert not bool(after.leaving[1:].any())


def test_safety_abort_latches_under_a_decider_that_never_leaves():
    env = de.DecisionEnv(INNER, CARD, decider=d.always(d.CONTINUE))
    s = env.reset(jax.random.PRNGKey(0))
    s = s._replace(risk_s=jnp.array([0.0, 99.0, 0.0, 0.0]))
    s = env._decide(s, INNER.observe(s.env))
    for _ in range(3):
        s, *_ = env.step(s, jnp.zeros((4, 3)))
        assert s.safety.tolist() == [False, True, False, False] and int(s.choice[1]) == d.DIVERT


def test_gate_does_not_end_the_sortie_of_an_aircraft_still_on_task():
    env = de.DecisionEnv(INNER, CARD)
    s = env.reset(jax.random.PRNGKey(0))
    at = s.env._replace(air=s.env.air._replace(pos=s.env.resource.diversion_pos[:, 0]))
    on_task, *_ = env.step(s._replace(env=at), jnp.zeros((4, 3)))
    assert not bool(on_task.env.resource.diverted.any())
    leaving, *_ = env.step(s._replace(env=at, leaving=jnp.ones(4, bool)), jnp.zeros((4, 3)))
    assert bool(leaving.env.resource.diverted.all())


def test_leaving_aircraft_cannot_complete_by_crossing_the_objective():
    env = de.DecisionEnv(INNER, CARD)
    s = env.reset(jax.random.PRNGKey(0))
    at = s.env._replace(air=s.env.air._replace(pos=s.env.objective))
    n, *_ = env.step(s._replace(env=at, leaving=jnp.ones(4, bool)), jnp.zeros((4, 3)))
    assert not bool(n.env.reached.any())
    assert jnp.array_equal(n.env.objective, s.env.objective)


def test_contested_field_runs_finite_and_classifies_every_aircraft():
    inner = NaigosEnv(dataclasses.replace(CFG, n_threat_active=16))
    card = dataclasses.replace(CARD, risk_limit=0.3, risk_persist_s=6.0)
    s, (c, *_) = fly(card, inner=inner)
    assert (np.asarray(s.outcome) != d.ONGOING).all()
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(s.obs))
    assert "REROUTE" in seen(c) and "DIVERT" in seen(c)


def test_actor_interface_and_inner_environment_are_unchanged():
    env = de.DecisionEnv(INNER, CARD)
    key = jax.random.PRNGKey(3)
    s, (st, ob) = env.reset(key), INNER.reset(key)
    assert BLUE_ACTION_NAMES == ("bank_cmd", "gamma_cmd", "throttle_cmd")
    assert jax.tree.map(jnp.shape, s.obs) == jax.tree.map(jnp.shape, ob)
    a = jnp.full((4, 3), 0.1)
    n, *_ = env.step(s, a)
    n2, *_ = INNER.step(st, a)
    assert jnp.array_equal(n.env.air.pos, n2.air.pos)
    assert jnp.array_equal(n.env.threats.pos, n2.threats.pos)
    wide, *_ = env.step(s, jnp.concatenate([a, jnp.ones((4, 1))], -1))
    assert jnp.array_equal(n.env.air.pos, wide.env.air.pos)


def test_unsupported_configurations_are_refused():
    with pytest.raises(ValueError, match="endurance"):
        de.DecisionEnv(NaigosEnv(EnvConfig()))
    with pytest.raises(ValueError, match="min_team"):
        de.DecisionEnv(INNER, d.MissionCard(min_team=9))


@pytest.mark.parametrize("mod", [d, de])
def test_no_offensive_capability(mod):
    words = ("fire", "engage", "shoot", "attack", "strike", "weapon", "suppress", "retaliate", "munition")
    names = [n.lower() for n in dir(mod)] + [c.lower() for c in d.CHOICES]
    names += [n.lower() for cls in (d.MissionCard, d.Facts, d.Scenario) for n in inspect.get_annotations(cls)]
    assert not [n for n in names if any(w in n for w in words)]


def test_waiting_at_the_gate_does_not_flip_back_to_continue():
    _, (c, *_) = fly(APPROVAL, d.Scenario(approval_step=NEVER), worlds=1)
    for agent in np.asarray(c)[0].T:
        if (agent == d.HOLD).any():
            first = int(np.argmax(agent == d.HOLD))
            assert not (agent[first:] == d.CONTINUE).any()


def test_hold_budget_is_cumulative():
    env = de.DecisionEnv(INNER, CARD, d.Scenario(weather_closed_step=1, weather_reopened_step=4))
    s = env.reset(jax.random.PRNGKey(0))
    for _ in range(6):
        s, *_ = env.step(s, jnp.zeros((4, 3)))
    assert float(s.hold_s) == 3 * CFG.dt
