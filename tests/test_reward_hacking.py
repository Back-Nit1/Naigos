"""Reward hacking: charging the objective into a radar lock must lose to surviving."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from naigos.env.flight_env import RewardTerms
from naigos.rl.reward import RewardCurriculum, RewardWeights, compute

BASE = RewardWeights()
STEP_M = 360.0  # 180 m/s at dt=2 s
N_ROUTE = int(154_000 / STEP_M)
HORIZON = 500
GAMMA = BASE.gamma


def _terms(**kw):
    z = jnp.zeros(1)
    d = {f: z for f in RewardTerms._fields}
    d.update({k: jnp.array([v], dtype=jnp.float32) for k, v in kw.items()})
    return RewardTerms(**d)


def _ret(w, steps, gamma):
    return sum(float(compute(t, w)[0]) * gamma**i for i, t in enumerate(steps))


def _charge_and_die(frac, locked_tail=8, locked_whole=False):
    """Fly at the objective; lock builds over the last `locked_tail` steps, then shot."""
    n = int(N_ROUTE * frac)
    steps = []
    for i in range(n):
        tail = i >= n - locked_tail
        lk = 1.0 if (tail or locked_whole) else 0.0
        steps.append(_terms(progress=STEP_M, lock_level=lk, envelope_dwell=lk,
                            exposure=lk, step=i))
    steps.append(_terms(shotdown=1.0, lock_level=1.0, step=n))
    return steps


def _evade(exposure=0.3):
    return [_terms(exposure=exposure, step=i) for i in range(HORIZON)]


def _weight_sets():
    out = [("default", BASE)]
    for rate in (0.35, 0.2, 0.1, 0.0):
        w, _, _ = RewardCurriculum().weights_for(BASE, rate)
        out.append((f"curriculum@{rate}", w))
    return out


@pytest.mark.parametrize("name,w", _weight_sets())
@pytest.mark.parametrize("frac", [0.5, 0.7, 0.9])
@pytest.mark.parametrize("gamma", [GAMMA, 1.0])
@pytest.mark.parametrize("locked_whole", [False, True])
def test_charge_and_die_loses_to_evading(name, w, frac, gamma, locked_whole):
    die = _ret(w, _charge_and_die(frac, locked_whole=locked_whole), gamma)
    live = _ret(w, _evade(), gamma)
    assert die < live, (name, frac, gamma, die, live)


def test_timeout_is_worse_than_finishing_but_cheaper_than_losing_the_aircraft():
    for _, weights in _weight_sets():
        step = HORIZON - 1
        timeout = float(compute(_terms(step=step), weights, timed_out=True)[0])
        loss = float(compute(_terms(step=step, shotdown=1), weights)[0])
        reached = float(compute(_terms(step=step, arrived=1, lock_level=1), weights)[0])
        assert loss < timeout < reached
        assert timeout * GAMMA**step < -90.0
        assert float(compute(_terms(step=step), weights, alive_mask=jnp.zeros(1), timed_out=True)[0]) == 0


def test_loss_not_scaled_by_curriculum():
    w, s, _ = RewardCurriculum().weights_for(BASE, 0.0)
    assert s < 1.0 and w.aircraft_loss == BASE.aircraft_loss


@pytest.mark.parametrize("lock,dwell", [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0)])
def test_progress_paid_per_metre_under_lock(lock, dwell):
    def score(metres):
        return float(compute(_terms(progress=metres, lock_level=lock, envelope_dwell=dwell), BASE)[0])

    # Hold exposure fixed to isolate the reward for closing distance.
    assert score(0) < float(compute(_terms(), BASE)[0])
    for metres in (-STEP_M, STEP_M, 2 * STEP_M):
        assert score(metres) - score(0) == pytest.approx(BASE.progress * metres / 1000)


def test_lock_penalty_escalates_nonlinearly():
    p = lambda l: -float(compute(_terms(lock_level=l), BASE)[0]) + BASE.step_cost
    assert p(1.0) > 2 * p(0.5)


def test_arrival_bonus_reduced_while_locked():
    clean = float(compute(_terms(arrived=1.0), BASE)[0])
    hot = float(compute(_terms(arrived=1.0, lock_level=1.0), BASE)[0])
    assert hot < clean - 100


def test_dead_aircraft_lock_masked_in_env():
    import jax
    from naigos.env.config import EnvConfig
    from naigos.env.flight_env import NaigosEnv
    env = NaigosEnv(EnvConfig())
    st, _ = env.reset(jax.random.PRNGKey(0))
    st = st._replace(alive=jnp.zeros_like(st.alive), lock=jnp.ones_like(st.lock))
    _, _, terms, _, _ = env.step(st, jnp.zeros((env.cfg.n_blue, 3)))
    assert float(jnp.abs(terms.lock_level).max()) == 0.0
