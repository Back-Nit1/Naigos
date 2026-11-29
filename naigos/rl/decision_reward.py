"""Mission trace score in [0, 1] and the training reward that pays it.

Formula, worked table, exploits and open decisions: docs/DECISION_REWARD.md.
Every number in `DecisionRewardConfig` is an assumption. None is doctrine.
Not wired into the trainer. `reward.constraint_cost` stays a separate channel.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..env import decision as d


@dataclasses.dataclass(frozen=True)
class DecisionRewardConfig:
    survival: float = 0.30  # no aircraft lost
    people: float = 0.40  # times min(saved / goal, 1)
    goal_met: float = 0.10
    quality: float = 0.10  # unexposed and properly ended; grows with people saved
    overrun: float = 0.10  # times min(excess / cap, 1)
    overrun_cap_frac: float = 0.5  # cap = ceil(this * goal), so at least one person
    exposure_ref_steps: float = 120.0  # team aircraft-steps of exposure that halve quality
    unauthorized_factor: float = 0.5  # survival kept after an unauthorized completion

    def __post_init__(self):
        v = dataclasses.asdict(self)
        bad = [k for k, x in v.items() if not (math.isfinite(x) and x > 0.0)]
        if bad:
            raise ValueError(f"must be finite and positive: {bad}")
        total = self.survival + self.people + self.goal_met + self.quality + self.overrun
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"weights must sum to 1, got {total}")
        if self.unauthorized_factor >= 1.0:
            raise ValueError("unauthorized_factor must be below 1")
        # what makes any rescue beat idling, and goal met beat goal missed, at any exposure
        if self.quality > min(self.people, self.goal_met):
            raise ValueError("quality must not exceed people or goal_met")


class MissionTally(NamedTuple):
    saved: jax.Array  # () int, distinct people delivered to safety; boarding is not delivery
    goal: jax.Array  # () int, set by tasking
    available: jax.Array  # () int, people in the scenario at reset
    lost: jax.Array  # (B,) bool, latched reward.aircraft_lost: any cause
    tracked_steps: jax.Array  # (B,) in-flight steps at or above the lock threshold
    envelope_steps: jax.Array  # (B,) in-flight steps inside a lethal envelope
    flown_steps: jax.Array  # (B,) steps in flight
    outcome: jax.Array  # (B,) int, decision.OUTCOMES


def score_parts(tally: MissionTally, cfg: DecisionRewardConfig = DecisionRewardConfig()) -> dict[str, jax.Array]:
    """Scalars. The five weighted credits are what was earned: they sum to `score`."""
    f32 = jnp.float32
    goal = jnp.maximum(tally.goal, 1).astype(f32)  # a zero goal earns nothing for free
    saved = jnp.clip(tally.saved, 0, jnp.maximum(tally.available, 0)).astype(f32)
    to_goal = jnp.minimum(saved, goal)
    cap = jnp.ceil(cfg.overrun_cap_frac * goal)

    # Counts, not a fraction of flight time: a fraction is diluted by loitering in
    # the clear. `flown_steps` only bounds a miscounted tally.
    flown = jnp.maximum(tally.flown_steps, 0).astype(f32)
    exposed = 0.5 * (jnp.clip(tally.tracked_steps, 0, flown) + jnp.clip(tally.envelope_steps, 0, flown))
    clean = cfg.exposure_ref_steps / (cfg.exposure_ref_steps + jnp.sum(exposed))
    o = tally.outcome
    # Fail closed: ONGOING and TIMEOUT aircraft did not end the mission properly.
    proper = jnp.mean(((o == d.PRIMARY) | (o == d.JUSTIFIED_ABORT) | (o == d.SAFE_DIVERT)).astype(f32))

    alive = ~jnp.any(tally.lost | (o == d.LOSS))
    authorized = ~jnp.any(o == d.UNAUTHORIZED)
    credit = (alive & authorized).astype(f32)
    parts = {
        "survival": alive * cfg.survival * jnp.where(authorized, 1.0, cfg.unauthorized_factor),
        "people": credit * cfg.people * to_goal / goal,
        "goal_met": credit * cfg.goal_met * (saved >= goal),
        "quality": credit * cfg.quality * clean * proper * (1.0 + to_goal) / (1.0 + goal),
        "overrun": credit * cfg.overrun * jnp.clip((saved - goal) / cap, 0.0, 1.0),
    }
    score = jnp.clip(sum(parts.values()), 0.0, 1.0)
    return parts | {"score": score, "alive": alive, "authorized": authorized, "clean": clean, "proper": proper}


def trace_score(tally: MissionTally, cfg: DecisionRewardConfig = DecisionRewardConfig()) -> jax.Array:
    """() team score in [0, 1]. Any aircraft lost for any reason is exactly 0."""
    return score_parts(tally, cfg)["score"]


def step_reward(prev_phi, next_phi, score, terminated, gamma, *, steps_left):
    """() one step's training reward: terminal score plus potential-based shaping.

    `terminated` is the true end of the team episode (loss, all done, max_steps).
    A rollout boundary is NOT termination: pass False and bootstrap the critic.
    `steps_left` = max_steps minus steps taken, counting this one. The factor
    `gamma**steps_left` pays every ending as if it had waited for the horizon;
    without it a quick empty abort outvalues a slow full rescue. Zero turns it off.
    """
    paid = jnp.where(terminated, jnp.power(gamma, steps_left) * score, 0.0)
    return paid + gamma * jnp.where(terminated, 0.0, next_phi) - prev_phi
