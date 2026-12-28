"""The mission trace score and the training reward that pays it."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from naigos.env import decision as d
from naigos.env.flight_env import RewardTerms
from naigos.rl.decision_reward import DecisionRewardConfig, MissionTally, score_parts, step_reward, trace_score
from naigos.rl.ppo import PPOConfig, gae
from naigos.rl.reward import aircraft_lost, constraint_cost

CFG = DecisionRewardConfig()
B, FLOWN, GAMMA = 4, 500, PPOConfig().gamma


def tally(saved=10, goal=10, available=20, lost=(), tracked=0, envelope=None, flown=FLOWN, outcome=d.PRIMARY):
    full = lambda x: jnp.broadcast_to(jnp.asarray(x, jnp.int32), (B,))  # noqa: E731
    return MissionTally(
        jnp.int32(saved), jnp.int32(goal), jnp.int32(available),
        jnp.zeros(B, bool).at[jnp.array(lost, jnp.int32)].set(True),
        full(tracked), full(tracked if envelope is None else envelope), full(flown), full(outcome))


def score(*a, **k):
    return float(trace_score(tally(*a, **k), CFG))


DIRTY = dict(tracked=FLOWN)
IDLE = dict(saved=0, outcome=d.JUSTIFIED_ABORT)  # the best that saving nobody can do


# --- the worked table in docs/DECISION_REWARD.md --------------------------------
def test_documented_table():
    for saved, clean, dirty in [(0, 0.309, 0.301), (1, 0.358, 0.341), (8, 0.702, 0.625), (10, 0.900, 0.806),
                                (11, 0.920, 0.826), (15, 1.000, 0.906)]:
        assert score(saved) == pytest.approx(clean, abs=6e-4), saved
        assert score(saved, **DIRTY) == pytest.approx(dirty, abs=6e-4), saved
        assert score(saved, lost=[2]) == 0.0, saved


# --- losses ----------------------------------------------------------------------
def test_one_loss_is_exactly_zero_whatever_was_achieved():
    for saved in (0, 8, 10, 20):
        for who in range(B):
            assert score(saved, lost=[who]) == 0.0, (saved, who)
            parts = score_parts(tally(saved, lost=[who]), CFG)
            assert all(float(parts[k]) == 0.0 for k in ("survival", "people", "goal_met", "quality", "overrun")), (
                saved, who)


def test_loss_outcome_is_a_loss_even_if_the_latch_was_missed():
    t = tally(10)
    assert float(trace_score(t._replace(outcome=t.outcome.at[3].set(d.LOSS)), CFG)) == 0.0


def test_every_cause_of_loss_scores_zero():
    """Crashing must never be cheaper than being seen (naigos/rl/reward.py)."""
    for cause in ("shotdown", "terrain_violation", "building_collision", "bounds_violation", "out_of_fuel"):
        terms = RewardTerms(*[jnp.zeros(B)] * len(RewardTerms._fields))
        terms = terms._replace(**{cause: jnp.zeros(B).at[1].set(1.0)})
        assert float(trace_score(tally(15)._replace(lost=aircraft_lost(terms) > 0), CFG)) == 0.0, cause
        assert constraint_cost(terms).tolist() == [0.0, 1.0, 0.0, 0.0], cause  # still its own channel


# --- people ----------------------------------------------------------------------
def test_strictly_rises_with_people_to_the_cap_then_stays():
    for goal in (1, 2, 3, 7, 10, 50):
        for steps in (0, 20, FLOWN):
            cap = goal + int(np.ceil(CFG.overrun_cap_frac * goal))
            s = [score(n, goal=goal, available=cap + 5, tracked=steps) for n in range(cap + 4)]
            assert all(b > a for a, b in zip(s[:cap], s[1:cap + 1])), (goal, steps)
            assert s[cap] == s[cap + 1] == s[cap + 3], (goal, steps)
            assert s[0] > 0.0 and s[-1] <= 1.0, (goal, steps)


def test_goal_missed_met_and_exceeded_are_ordered_with_a_jump_at_the_goal():
    assert score(8) < score(9) < score(10) < score(11)
    # the goal reward is withheld at 9/10, so the last person is worth more than the one before
    assert score(10) - score(9) > 0.09 + (score(9) - score(8))
    assert float(score_parts(tally(8), CFG)["goal_met"]) == 0.0
    assert score(10, **DIRTY) > score(9)  # met and fully exposed beats missed and unseen


def test_people_not_in_the_scenario_earn_nothing():
    assert score(50, available=10) == score(10, available=10)
    assert score(3, available=0) == score(0, available=0) and score(-5) == score(0)


def test_any_survived_rescue_beats_the_best_idle_at_any_exposure_or_ending():
    for goal in (1, 2, 10, 50, 200):
        for outcome in (d.PRIMARY, d.SAFE_DIVERT, d.UNJUSTIFIED_ABORT, d.TIMEOUT):
            rescue = score(1, goal=goal, available=goal, outcome=outcome, flown=10**6, tracked=10**6)
            assert rescue > score(goal=goal, **IDLE), (goal, outcome)


def test_alive_with_nobody_saved_beats_every_loss():
    for o in range(len(d.OUTCOMES)):
        if o != d.LOSS:
            assert score(0, outcome=o, **DIRTY) > score(20, lost=[0])


# --- how it ended -----------------------------------------------------------------
def test_endings_are_ordered():
    just, unjust, unauth = (score(0, outcome=o) for o in (d.JUSTIFIED_ABORT, d.UNJUSTIFIED_ABORT, d.UNAUTHORIZED))
    assert just > unjust > unauth > 0.0
    assert score(0, outcome=d.SAFE_DIVERT) == just
    assert score(0, outcome=d.TIMEOUT) == score(0, outcome=d.ONGOING) == unjust
    assert (just, unjust, unauth) == pytest.approx((0.30909, 0.30, 0.15), abs=1e-4)


def test_one_unauthorized_completion_forfeits_the_mission_credit():
    t = tally(15)
    s = float(trace_score(t._replace(outcome=t.outcome.at[2].set(d.UNAUTHORIZED)), CFG))
    assert 0.0 < s < score(**IDLE) and s == pytest.approx(0.15)


def test_one_improper_ending_costs_a_quarter_of_quality():
    t = tally(10)
    for o in (d.TIMEOUT, d.UNJUSTIFIED_ABORT):
        s = float(trace_score(t._replace(outcome=t.outcome.at[0].set(o)), CFG))
        assert score(10) - s == pytest.approx(CFG.quality / 4, abs=1e-5)


# --- exposure ---------------------------------------------------------------------
def test_each_exposure_count_lowers_the_score_and_dodging_never_pays():
    assert score(10) > score(10, tracked=10, envelope=0) > score(10, tracked=10, envelope=10)
    assert score(10) > score(10, tracked=0, envelope=10)
    assert score(10, tracked=20) > score(10, tracked=40)  # each extra dodged exposure costs


def test_exposure_cannot_be_diluted_by_loitering_or_by_parked_aircraft():
    assert score(10, tracked=50, flown=100) == score(10, tracked=50, flown=100_000)
    flying, parked = tally(10, tracked=40), tally(10)
    one = flying._replace(tracked_steps=flying.tracked_steps.at[1:].set(0),
                          envelope_steps=flying.envelope_steps.at[1:].set(0))
    idle_three = one._replace(flown_steps=parked.flown_steps.at[1:].set(0))
    assert float(trace_score(one, CFG)) == float(trace_score(idle_three, CFG))


def test_reference_exposure_halves_quality():
    q = score_parts(tally(10, tracked=int(CFG.exposure_ref_steps) // B), CFG)["quality"]
    assert float(q) == pytest.approx(CFG.quality / 2)


def test_miscounted_exposure_is_bounded_by_flight_time():
    assert score(10, tracked=9999, flown=50) == score(10, tracked=50, flown=50)
    assert score(10, tracked=-9999) == score(10)


# --- safety of the function itself --------------------------------------------------
def test_random_tallies_stay_in_range_finite_and_explained_under_jit_vmap():
    rng = np.random.default_rng(0)
    n = 4000
    ints = lambda lo, hi, shape=(n,): jnp.asarray(rng.integers(lo, hi, shape), jnp.int32)  # noqa: E731
    t = MissionTally(ints(-2, 40), ints(-1, 30), ints(-1, 40), jnp.asarray(rng.random((n, B)) < 0.1),
                     ints(-5, 800, (n, B)), ints(-5, 800, (n, B)), ints(0, 600, (n, B)),
                     ints(0, len(d.OUTCOMES), (n, B)))
    p = jax.jit(jax.vmap(lambda x: score_parts(x, CFG)))(t)
    s = np.asarray(p["score"])
    assert np.isfinite(s).all() and (s >= 0).all() and (s <= 1).all()
    total = sum(np.asarray(p[k]) for k in ("survival", "people", "goal_met", "quality", "overrun"))
    np.testing.assert_allclose(s, total, atol=1e-6)
    lost = np.asarray(t.lost.any(1) | (t.outcome == d.LOSS).any(1))
    assert ((s == 0) == lost).all()  # zero exactly when an aircraft was lost
    assert np.array_equal(s, np.asarray(jax.vmap(lambda x: trace_score(x, CFG))(t)))


def test_degenerate_tallies():
    assert np.isfinite(score(0, flown=0)) and score(0, goal=0) == pytest.approx(0.30 + 0.1 / 2)
    assert float(score_parts(tally(0, goal=0), CFG)["goal_met"]) == 0.0  # no goal is not a goal met


def test_bad_configs_are_refused():
    for change in (
        dict(survival=0.5), dict(survival=0.0, people=0.7), dict(exposure_ref_steps=0.0), dict(overrun_cap_frac=0.0),
        dict(unauthorized_factor=1.0), dict(exposure_ref_steps=float("nan")), dict(overrun_cap_frac=float("inf")),
        dict(quality=0.2, survival=0.2), dict(people=0.05, quality=0.1, survival=0.65),
        dict(people=-0.1, survival=0.8),
    ):
        try:
            dataclasses.replace(CFG, **change)
        except ValueError:
            continue
        pytest.fail(f"bad config accepted: {change}")


# --- training reward ---------------------------------------------------------------
def episode(phi, end, steps_left, gamma=GAMMA):
    """Rewards of an episode with potentials phi[0..T] and terminal score `end`."""
    n = len(phi) - 1
    return jax.vmap(lambda i, a, b: step_reward(a, b, end, i == n - 1, gamma, steps_left=steps_left))(
        jnp.arange(n), jnp.asarray(phi[:-1]), jnp.asarray(phi[1:]))


def discounted(r, gamma=GAMMA):
    return float(jnp.sum(r * gamma ** jnp.arange(len(r))))


def test_discounted_sum_is_the_discounted_score_less_the_initial_potential():
    """t counts rewards from 0, so the last of n rewards carries gamma^(n-1)."""
    for n in (1, 2, 128, 500):
        phi = np.random.default_rng(n).random(n + 1).astype(np.float32)  # any potential, non-zero last one too
        for end in (0.0, 0.625, 1.0):
            got = discounted(episode(phi, end, 0))
            assert got == pytest.approx(GAMMA ** (n - 1) * end - phi[0], abs=2e-5), (n, end)


def test_horizon_factor_makes_the_return_independent_of_when_the_episode_ended():
    horizon = 500
    for end in (0.4, 1.0):
        got = [discounted(episode(np.zeros(n + 1, np.float32), end, horizon - n)) for n in (1, 50, 300, 500)]
        np.testing.assert_allclose(got, GAMMA ** (horizon - 1) * end, rtol=1e-3, err_msg=f"end={end}")


def test_without_the_horizon_factor_a_quick_abort_beats_a_slow_perfect_rescue():
    """Why steps_left is required. This is the failure, demonstrated."""
    zeros = lambda n: np.zeros(n + 1, np.float32)  # noqa: E731
    abort, rescue = score(**IDLE), score(15)
    assert discounted(episode(zeros(50), abort, 0)) > discounted(episode(zeros(500), rescue, 0))
    assert discounted(episode(zeros(50), abort, 450)) < discounted(episode(zeros(500), rescue, 0))


def test_early_rescue_then_late_loss_is_worth_no_more_than_an_early_loss():
    """The clawback exploit: paid deltas would leave a profit here."""
    horizon, when = 500, 100
    phi = np.where(np.arange(horizon + 1) >= when, score(10), score(**IDLE)).astype(np.float32)
    rescue_then_loss = discounted(episode(phi, 0.0, 0))
    immediate_loss = discounted(episode(phi[:2], 0.0, horizon - 1))
    assert rescue_then_loss == pytest.approx(immediate_loss, abs=1e-5)
    # the rejected design: pay deltas, claw back the total at the end
    clawback = GAMMA ** (when - 1) * score(10) - GAMMA ** (horizon - 1) * score(10)
    assert clawback > 0.4


def test_truncated_rollouts_bootstrap_and_reproduce_the_whole_episode():
    """The trainer's own gae at lambda 1: cutting at a segment boundary changes nothing."""
    n, end = 400, 0.9
    phi = np.random.default_rng(3).random(n + 1).astype(np.float32)
    r, done = episode(phi, end, 0), jnp.zeros(n).at[-1].set(1.0)
    v = jnp.zeros(n)
    _, whole = gae(r, v, done, jnp.float32(0.0), GAMMA, 1.0)
    np.testing.assert_allclose(whole[0], GAMMA ** (n - 1) * end - phi[0], atol=2e-5)
    for cut in (1, 128, 256):
        _, tail = gae(r[cut:], v[cut:], done[cut:], jnp.float32(0.0), GAMMA, 1.0)
        _, head = gae(r[:cut], v[:cut], done[:cut], tail[0], GAMMA, 1.0)
        np.testing.assert_allclose(jnp.concatenate([head, tail]), whole, atol=2e-5, err_msg=f"cut={cut}")


def test_a_rollout_boundary_pays_no_score_and_keeps_the_next_potential():
    r = step_reward(0.3, 0.5, 1.0, False, GAMMA, steps_left=0)
    assert float(r) == pytest.approx(GAMMA * 0.5 - 0.3)
    assert float(step_reward(0.3, 0.5, 1.0, True, GAMMA, steps_left=0)) == pytest.approx(0.7)
