"""Multi-objective reward with curriculum annealing.

The env emits raw `RewardTerms`; this module turns them into a scalar. Keeping
the two apart means the curriculum can re-weight without touching the physics,
and the CMDP cost channel can be recomputed independently by `verifier.py`.

Curriculum (the Nomos pattern): survival dominates first; efficiency terms fade
in only once the shootdown rate has dropped. Annealing the other way round
produces a policy that flies a beautiful fuel-optimal line straight into a SAM.

Reward-hacking watchlist (prompt.md s5), and what blocks each one here:
  * "fly to the map edge and loiter forever"  -> `progress` is metres closed on
    the objective, not survival time; `step_cost` makes idling strictly negative;
    and `edge` gives the boundary a gradient the terminal penalty does not have.
  * "circle in a safe corner"                 -> same: zero progress, and
    `progress` is signed, so backtracking is punished.
  * "dive into the dirt to break every radar" -> `terrain` is a hard constraint
    in the cost channel, not a reward term, so the Lagrange multiplier prices it.
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp

from ..env.flight_env import RewardTerms


@dataclasses.dataclass(frozen=True)
class RewardWeights:
    # --- survival / exposure (dominant early) ---
    # SCALE DISCIPLINE: these are PER-STEP and an episode is ~500 steps, so the
    # integrated shaping cost must stay well under the achievable task return
    # (progress + arrival, ~640 here). At exposure=1.0/lock=2.0 the integral was
    # ~700 and the optimal policy was to crash on step 1 -- shaping that exceeds
    # the task reward does not shape the task, it replaces it.
    exposure: float = 0.15  # continuous ramp: punish being *seen*, before any lock
    lock: float = 0.40  # punish a hard track
    envelope: float = 0.80  # punish dwell inside a lethal envelope
    # Every way of losing the airframe costs the same. MEASURED BUG: with
    # terrain=50 against shotdown=200 the policy learned to dive into a ridge to
    # break radar lock -- crashing was literally cheaper than being seen. A
    # loss is a loss; the reward must not rank them.
    # Terminal; ALSO in the CMDP cost channel. Must dominate everything a
    # charge can bank (progress ~300 + dwell-free route), so a suicide charge at
    # any point of the route is worse than surviving. It is NOT scaled by the
    # curriculum, and is inflated by gamma**-t (capped above gamma**-(max_steps-1)
    # = 12.20 at 500 steps) so its PRESENT VALUE at gamma<1 never decays below
    # the progress already banked.
    aircraft_loss: float = 700.0
    gamma: float = 0.995  # must match PPO gamma for the loss compensation
    loss_discount_cap: float = 15.0
    # The original gate discounts progress as lock builds. The floor below
    # restores credit for closing distance even inside an engagement envelope.
    lock_progress_gate: float = 1.0
    lock_escalation: float = 2.0  # lock penalty * (1 + escalation * lock_level)
    arrival_lock_discount: float = 0.5

    # --- task ---
    progress: float = 2.0  # per km closed on the objective
    arrived: float = 300.0
    # Safe recovery is deliberately worth less than primary completion but
    # substantially more than a loss. It is terminal, not a per-step shaping
    # bonus, so a policy cannot farm it by loitering near a gate.
    # Horizon-equalized by gamma**max(divert_horizon_steps - step, 0) so an
    # early diversion at a near gate (step ~86) never earns higher discounted
    # present value than completing the primary objective late in the sortie.
    diverted: float = 100.0
    divert_horizon_steps: float = 500.0

    # --- efficiency / feasibility (fades in) ---
    fuel: float = 0.02  # per kg
    g_excess: float = 0.05  # per g above 1
    step_cost: float = 0.02  # per step, kills loitering
    # Minimum fraction of `step_cost` kept active even when efficiency_w == 0,
    # so early-curriculum policies still pay a strictly negative idling cost.
    step_cost_floor: float = 0.5

    # --- non-terminal flight-envelope violations (shaping only) ---
    ceiling: float = 5.0
    stall: float = 5.0
    edge: float = 4.0  # ramps in over the last 10 km before the map boundary.
    # MEASURED: at 1.5 the policy still traded 29% of sorties for leaving the
    # map -- the ramp has to outweigh the exposure it is dodging, not just exist.
    # Negative weight added directly to reward: penalizes low-altitude steep
    # panic dives (negative vertical velocity / -z dive near terrain).
    low_agl_dive: float = -2.0
    locked_progress_fraction: float = 1.0
    # A missed deadline is a failed task, but must remain cheaper than a loss.
    # Keep the penalty active even when the curriculum turns off efficiency costs.
    timeout_penalty: float = 300.0

    def scaled(self, survival_w: float, efficiency_w: float) -> "RewardWeights":
        """Apply the two curriculum dials."""
        s, e = survival_w, efficiency_w
        step_scale = self.step_cost_floor + (1.0 - self.step_cost_floor) * e
        return dataclasses.replace(
            self,
            exposure=self.exposure * s,
            lock=self.lock * s,
            envelope=self.envelope * s,
            # aircraft_loss deliberately NOT scaled: loss must always dominate.
            low_agl_dive=self.low_agl_dive * s,
            fuel=self.fuel * e,
            g_excess=self.g_excess * e,
            step_cost=self.step_cost * step_scale,
        )


@dataclasses.dataclass(frozen=True)
class RewardCurriculum:
    """survival_w 1 -> floor, efficiency_w 0 -> 1 as loss rate falls."""

    efficiency_on_below: float = 0.35  # loss rate at which efficiency starts
    efficiency_full_below: float = 0.10
    survival_floor: float = 0.6  # survival weight never anneals below this

    def weights_for(
        self,
        base: RewardWeights,
        shootdown_rate: float,
        *,
        loss_rate: float | None = None,
        objective_rate: float | None = None,
    ) -> tuple[RewardWeights, float, float]:
        lo, hi = self.efficiency_full_below, self.efficiency_on_below
        # Phase in efficiency costs (fuel, maneuvering, time) as total losses become
        # rare. When `loss_rate` is supplied, shifting losses from shootdowns to
        # terrain/bounds/fuel crashes cannot prematurely relax survival shaping.
        # When `objective_rate` is supplied, corner-stalling with 0% completion
        # keeps full survival shaping (s=1.0) while still paying full efficiency costs.
        rate = float(shootdown_rate) if loss_rate is None else max(float(shootdown_rate), float(loss_rate))
        e = (hi - rate) / max(hi - lo, 1e-6)
        e = float(min(max(e, 0.0), 1.0))
        obj_gate = 1.0 if objective_rate is None else float(min(max(float(objective_rate) / 0.5, 0.0), 1.0))
        s = 1.0 - (1.0 - self.survival_floor) * e * obj_gate
        return base.scaled(s, e), s, e


def aircraft_lost(terms: RewardTerms) -> jnp.ndarray:
    """Any terminal loss of the airframe, however it happened. (B,)."""
    # Several loss flags can fire on the same step. Count at most one lost aircraft.
    return jnp.clip(
        terms.shotdown + terms.terrain_violation + terms.building_collision
        + terms.bounds_violation + terms.out_of_fuel,
        0.0,
        1.0,
    )


def _fuel_rtb_mask(terms: RewardTerms) -> jnp.ndarray:
    """True on steps where a default-mode aircraft flagged fuel-exhaustion RTB."""
    return jnp.asarray(getattr(terms, "fuel_rtb", 0.0)) > 0.5


def compute(terms: RewardTerms, w: RewardWeights, alive_mask=None, *, timed_out=False) -> jnp.ndarray:
    """Per-agent reward. timed_out marks the first deadline transition only."""
    low_agl_dive = getattr(terms, "low_agl_dive", 0.0)
    lock_level = jnp.clip(terms.lock_level, 0.0, 1.0)
    in_env = jnp.clip(terms.envelope_dwell, 0.0, 1.0)
    # Pay for each metre closed under lock. Capping credit at the normal
    # rate prevents a flight from profiting by repeatedly crossing the same
    # distance under lock and then retreating outside it.
    gate = (1.0 - w.lock_progress_gate * lock_level) * (1.0 - in_env)
    gate = jnp.clip(jnp.maximum(gate, w.locked_progress_fraction), 0.0, 1.0)
    prog = jnp.where(terms.progress > 0.0, terms.progress * gate, terms.progress)
    step = getattr(terms, "step", 0.0)
    # Discounting makes a late loss look cheap, so scale the penalty up with the step
    # number. Cap sits above gamma**-(max_steps-1) so late timeout/loss PV does not decay.
    loss_scale = jnp.minimum(jnp.exp(-jnp.log(w.gamma) * step), w.loss_discount_cap)
    # Horizon-equalize safe diversion so early near-gate diversion cannot outvalue
    # late primary completion via discounting alone.
    divert_scale = jnp.where(
        w.divert_horizon_steps > 0.0,
        jnp.power(w.gamma, jnp.maximum(w.divert_horizon_steps - step, 0.0)),
        1.0,
    )
    r = (
        w.progress * (prog / 1_000.0)  # per km
        + w.arrived * terms.arrived * (1.0 - w.arrival_lock_discount * lock_level)
        + w.diverted * divert_scale * terms.diverted
        - w.exposure * terms.exposure
        - w.lock * (lock_level + w.lock_escalation * lock_level**2)
        # envelope_dwell counts overlapping threat envelopes (0 to 3), so being inside
        # three costs three times as much.
        - w.envelope * terms.envelope_dwell
        - w.aircraft_loss * loss_scale * aircraft_lost(terms)
        - w.timeout_penalty * loss_scale * timed_out
        + w.low_agl_dive * low_agl_dive
        - w.fuel * terms.fuel_used
        - w.g_excess * jnp.maximum(terms.g_excess, 0.0)
        - w.step_cost
        - w.ceiling * terms.ceiling_violation
        - w.stall * terms.stall_violation
        - w.edge * terms.edge_proximity
    )
    if alive_mask is not None:
        r = r * alive_mask.astype(r.dtype)
    # TEMPORARY FUEL-RTB REWARD FREEZE (upcoming Modal runs):
    # Once a plane flags itself out of fuel and turns around toward start_pos
    # (`terms.fuel_rtb > 0.5`), stop updating points earned or lost by that plane.
    r = jnp.where(_fuel_rtb_mask(terms), jnp.zeros_like(r), r)
    return r


def constraint_cost(terms: RewardTerms) -> jnp.ndarray:
    """The CMDP cost channel, shape (B,). Separate from the reward on purpose.

    PPO-Lagrangian learns the price of this channel instead of us hand-tuning
    the aircraft-loss weight against everything else.

    TERMINAL ONLY, and that is the point. The first version added
    `envelope_dwell`, a PER-STEP indicator, to `aircraft_lost`, a once-per-episode
    terminal event. Over a 500-step episode the dwell term dominates by two
    orders of magnitude, so the constraint "expected violations per episode <=
    0.05" was arithmetically unmeetable, the measured cost never fell below the
    budget, and the Lagrange multiplier could only ever integrate upward --
    behaving as a slowly increasing penalty weight rather than as a price. It
    climbed 1.00 -> 2.98 across a run and never came back.

    With only terminal losses in the channel, the constraint reads exactly as it
    should: "expected airframe losses per agent-episode <= budget", a number in
    [0, 1] that a good policy can actually meet. Lethal-envelope dwell is still
    penalised -- as SHAPING, in the reward, where a per-step quantity belongs.
    """
    lost = aircraft_lost(terms)
    # TEMPORARY FUEL-RTB REWARD FREEZE (upcoming Modal runs):
    # Mirror `compute()` by zeroing CMDP cost updates on fuel-RTB flagged steps.
    return jnp.where(_fuel_rtb_mask(terms), jnp.zeros_like(lost), lost)
