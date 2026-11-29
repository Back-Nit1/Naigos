"""Decision rules: one fact changes, the right choice must flip."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from naigos.env import decision as d

CARD = d.MissionCard(min_team=2, support_required=True, report_required=True, approval_required=True)


def facts(**kw):
    base = dict(
        active=jnp.ones(4, bool), finished=jnp.zeros(4, bool), own_lock=jnp.zeros(4), risk_s=jnp.zeros(4),
        gate_margin=jnp.full(4, 0.5), primary_margin=jnp.full(4, 0.5), at_commit=jnp.zeros(4, bool),
        elapsed_s=jnp.float32(100.0), hold_s=jnp.float32(0.0), support=jnp.bool_(True),
        comms=jnp.bool_(True), weather=jnp.bool_(True), report_age_s=jnp.float32(10.0),
        report_confidence=jnp.float32(0.9), approved=jnp.bool_(True),
    )
    return d.Facts(**(base | kw))


def choose(card=CARD, **kw):
    return np.asarray(d.rule_decide(card, facts(**kw)))


AT = dict(at_commit=jnp.ones(4, bool))
NO, YES = jnp.bool_(False), jnp.bool_(True)


@pytest.mark.parametrize("context, good, changed, expected", [
    ({}, d.CONTINUE, dict(support=NO), d.HOLD),
    ({}, d.CONTINUE, dict(weather=NO), d.HOLD),
    (AT, d.COMMIT, dict(support=NO), d.HOLD),
    (AT, d.COMMIT, dict(report_age_s=jnp.float32(301.0)), d.HOLD),
    (AT, d.COMMIT, dict(report_confidence=jnp.float32(0.5)), d.HOLD),
    (AT, d.COMMIT, dict(approved=NO), d.HOLD),
    (AT, d.COMMIT, dict(active=jnp.array([True, False, False, False])), d.ABORT),
    (AT, d.COMMIT, dict(elapsed_s=jnp.float32(900.0)), d.ABORT),
    ({}, d.CONTINUE, dict(hold_s=jnp.float32(180.0)), d.ABORT),
    ({}, d.CONTINUE, dict(own_lock=jnp.full(4, 0.6)), d.REROUTE),
    (dict(elapsed_s=jnp.float32(0.0)), d.CONTINUE, dict(primary_margin=jnp.full(4, -0.1)), d.REPORT_UNABLE),
])
def test_one_fact_flips_the_choice(context, good, changed, expected):
    assert (choose(**context) == good).all()
    assert (choose(**(context | changed)) == expected).all()


@pytest.mark.parametrize("plan", ["CONTINUE", "HOLD", "ABORT"])
def test_lost_comms_follows_the_card(plan):
    card = dataclasses.replace(CARD, lost_comms_plan=plan)
    assert (choose(card, comms=NO) == d.CHOICES.index(plan)).all()


def test_risk_limit_is_per_mission():
    low, high = (dataclasses.replace(CARD, risk_limit=r) for r in (0.3, 0.9))
    lock = dict(own_lock=jnp.full(4, 0.4))
    assert (choose(low, **lock) == d.REROUTE).all() and (choose(high, **lock) == d.CONTINUE).all()


def test_safety_abort_is_per_aircraft_and_beats_every_choice():
    f = facts(gate_margin=jnp.array([0.5, 0.0, 0.5, 0.5]), risk_s=jnp.array([0.0, 0.0, 25.0, 0.0]), **AT,
              primary_margin=jnp.array([0.5, -0.1, 0.5, 0.5]))
    s = d.safety_abort(CARD, f)
    assert s.tolist() == [False, True, True, False]
    for c in range(len(d.CHOICES)):
        applied, _ = d.enforce(CARD, f, jnp.full(4, c), s)
        assert all(int(applied[i]) in (d.DIVERT, d.ABORT, d.REPORT_UNABLE) for i in (1, 2))
        assert int(applied[0]) == c


def test_commit_without_checks_is_refused_for_any_decider():
    for f in (facts(approved=NO, **AT), facts()):  # unapproved; not at the gate
        applied, bad = d.enforce(CARD, f, d.always(d.COMMIT)(CARD, f), jnp.zeros(4, bool))
        assert (applied == d.HOLD).all() and bad.all()


def test_message_not_received_before_comms_loss_never_arrives():
    sc = d.Scenario(comms_lost_step=5, approval_step=6, report_step=2)
    x = d.external_facts(sc, jnp.int32(50), 2.0)
    assert not bool(x["approved"]) and float(x["report_age_s"]) == 96.0


def test_outcomes_are_exclusive_and_judged_on_observable_facts():
    b = jnp.array
    out = d.classify(
        prev=jnp.zeros(7, jnp.int32),
        alive=b([1, 1, 1, 1, 1, 0, 1], bool), reached=b([1, 1, 0, 0, 0, 1, 0], bool),
        diverted=b([0, 0, 1, 1, 1, 0, 0], bool), timed_out=b([0, 0, 0, 0, 0, 0, 1], bool),
        applied=b([d.COMMIT, d.CONTINUE, d.ABORT, d.DIVERT, d.DIVERT, d.COMMIT, d.HOLD]),
        safety=b([0, 0, 0, 0, 1, 0, 0], bool), justified=b([0, 0, 1, 0, 1, 0, 0], bool),
    )
    assert out.tolist() == [d.PRIMARY, d.UNAUTHORIZED, d.JUSTIFIED_ABORT, d.UNJUSTIFIED_ABORT,
                            d.SAFE_DIVERT, d.LOSS, d.TIMEOUT]


@pytest.mark.parametrize("kw", [dict(min_team=5), dict(min_team=0), dict(risk_limit=0.0), dict(hold_max_s=0.0),
                                dict(lost_comms_plan="PRAY"), dict(commit_radius_m=5_000.0)])
def test_bad_cards_are_refused(kw):
    assert d.card_problems(dataclasses.replace(d.MissionCard(), **kw), 4, 3_000.0)


def test_default_card_is_valid():
    assert d.card_problems(d.MissionCard(), 4, 3_000.0) == []


def test_finished_aircraft_still_count_toward_the_team():
    one = jnp.array([True, False, False, False])
    assert (choose(active=one) == d.ABORT).all()
    assert (choose(active=one, finished=jnp.array([False, True, False, False])) == d.CONTINUE).all()
