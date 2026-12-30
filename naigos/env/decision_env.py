"""Opt-in wrapper that flies a mission decision. ``NaigosEnv`` is not modified.

A choice reaches the flight actor only as the objective it is shown. Arrival,
physics, threats and the three-control action remain the inner environment's.

ponytail: reward terms pass through untouched, so ``progress`` still measures the
primary objective even while holding or leaving. Fine for a rule-based decider;
do not train on this wrapper until a decision reward exists.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from . import decision as d
from . import obs as obs_mod
from . import resource as resource_mod
from . import terrain as terrain_mod
from .flight_env import EnvState, NaigosEnv

LOCK_FEATURE = 8  # index of track quality in obs.threat_features


class DecisionState(NamedTuple):
    env: EnvState
    lead: jax.Array  # () int32
    safety: jax.Array  # (B,) latched safety abort
    leaving: jax.Array  # (B,) latched departure from the task
    justified: jax.Array  # (B,) judged when the departure was chosen
    handed_off: jax.Array  # (B,) already spent its HAND_OFF step
    risk_s: jax.Array  # (B,)
    hold_s: jax.Array  # () cumulative: leaving and re-entering a hold buys no time
    hold_center: jax.Array  # (B, 3)
    holding: jax.Array  # (B,) bool
    at_gate: jax.Array  # (B,) inside the commit radius, with hysteresis
    choice: jax.Array  # (B,) int32, applied this step
    outcome: jax.Array  # (B,) int32
    violations: jax.Array  # (B,) int32, refused COMMIT requests
    obs: obs_mod.Observation  # what the actor is shown


class DecisionEnv:
    """``decider(card, facts) -> (B,) choice``; the rules are the default."""

    def __init__(self, inner: NaigosEnv, card: d.MissionCard = d.MissionCard(),
                 scenario: d.Scenario = d.Scenario(), decider: Callable = d.rule_decide):
        problems = d.card_problems(card, inner.cfg.n_blue, inner.cfg.objective_radius)
        if not inner.cfg.resource.enabled:
            problems.append("requires resource-world-v1/endurance: ABORT and DIVERT need recovery gates")
        if inner.cfg.mission.enabled:
            problems.append("requires the legacy single objective; procedural missions are not combined yet")
        if problems:
            raise ValueError("invalid decision environment:\n" + "\n".join(f"  - {p}" for p in problems))
        self.inner, self.cfg = inner, inner.cfg
        self.card, self.scenario, self.decider = card, scenario, decider

    def reset(self, key: jax.Array) -> DecisionState:
        env, ob = self.inner.reset(key)
        b = self.cfg.n_blue
        false, zero = jnp.zeros((b,), bool), jnp.zeros((b,), jnp.int32)
        s = DecisionState(env, jnp.int32(0), false, false, false, false, jnp.zeros((b,)), jnp.float32(0.0),
                          jnp.zeros((b, 3)), false, false, zero, zero, zero, ob)
        alt_agl = env.air.pos[:, 2] - terrain_mod.sample_height(
            env.hmap, self.cfg.terrain, env.air.pos[:, 0], env.air.pos[:, 1]
        )
        return self._decide(s, ob, alt_agl=alt_agl)

    def facts(self, s: DecisionState, ob: obs_mod.Observation) -> d.Facts:
        cfg, e = self.cfg, s.env
        burn = jnp.full((cfg.n_blue,), cfg.resource.onboard_burn_multiplier)
        spare = e.air.fuel - e.resource.reserve_fuel
        scale = jnp.maximum(e.resource.initial_fuel, 1e-3)
        gate = spare[:, None] - resource_mod.fuel_to_go(cfg, e.air, e.resource.diversion_pos, burn)
        gate = jnp.max(jnp.where(e.resource.diversion_active, gate, -1e9), axis=1)
        prim = spare - resource_mod.fuel_to_go(cfg, e.air, e.objective[:, None, :], burn)[:, 0]
        dist = jnp.linalg.norm((e.objective - e.air.pos)[:, :2], axis=-1)
        return d.Facts(
            active=e.alive & ~e.reached & ~e.resource.diverted & ~s.leaving,
            finished=e.reached,
            own_lock=self._own_lock(ob),
            risk_s=s.risk_s,
            gate_margin=gate / scale,
            primary_margin=prim / scale,
            # a holding aircraft circles in and out of the radius; it is still at the gate
            at_commit=dist <= self.card.commit_radius_m
            + jnp.where(s.at_gate, 4.0 * self.card.hold_radius_m, 0.0),
            elapsed_s=e.t * cfg.dt,
            hold_s=s.hold_s,
            **d.external_facts(self.scenario, e.t, cfg.dt),
        )

    @staticmethod
    def _own_lock(ob):
        return jnp.max(jnp.where(ob.threat_mask, ob.threats[..., LOCK_FEATURE], 0.0), axis=-1)

    def _decide(self, s: DecisionState, ob: obs_mod.Observation, alt_agl: jax.Array | None = None) -> DecisionState:
        """Choose, apply the hard limits, and build the actor's observation."""
        card, e, b = self.card, s.env, self.cfg.n_blue
        f = self.facts(s, ob)
        flying = e.alive & ~e.reached & ~e.resource.diverted

        # Safety first: latched, per aircraft, not visible to the lead's choice.
        safety = s.safety | d.safety_abort(card, f)
        f = f._replace(active=f.active & ~safety)
        requested = self.decider(card, f)
        applied, bad = d.enforce(card, f, requested, safety)
        departs = (applied == d.DIVERT) | (applied == d.ABORT) | (applied == d.REPORT_UNABLE)

        # A lead that is leaving alone hands off for one step first.
        others = f.active & ~departs & (jnp.arange(b) != s.lead)
        is_lead = jnp.arange(b) == s.lead
        hand = is_lead & departs & ~s.leaving & ~s.handed_off & flying & jnp.any(others)
        new = departs & ~s.leaving & ~hand & flying
        justified = jnp.where(new | hand, d.abort_justified(card, f, safety), s.justified)
        leaving = s.leaving | new
        applied = jnp.where(hand, d.HAND_OFF, applied)
        applied = jnp.where(leaving, jnp.where(safety, d.DIVERT, d.ABORT), applied)
        applied = jnp.where(leaving & (requested == d.REPORT_UNABLE) & ~safety, d.REPORT_UNABLE, applied)
        handed = s.handed_off | hand

        # Succession: lowest-numbered aircraft still on task.
        fit = f.active & ~leaving
        keep = fit[s.lead] & ~hand[s.lead]
        candidates = fit & (jnp.arange(b) != s.lead)
        successor = jnp.where(jnp.any(candidates), jnp.argmax(candidates), s.lead)
        lead = jnp.where(keep, s.lead, successor).astype(jnp.int32)

        # Hold point: where the hold began, pushed out to the commit radius.
        holding = applied == d.HOLD
        away = e.air.pos[:, :2] - e.objective[:, :2]
        dist = jnp.maximum(jnp.linalg.norm(away, axis=-1, keepdims=True), 1.0)
        point = e.objective[:, :2] + away / dist * jnp.maximum(dist, card.commit_radius_m)
        point = jnp.concatenate([point, e.air.pos[:, 2:]], axis=-1)
        center = jnp.where((holding & ~s.holding)[:, None], point, s.hold_center)

        out = s._replace(lead=lead, safety=safety, leaving=leaving, justified=justified, handed_off=handed,
                         hold_center=center, holding=holding, at_gate=f.at_commit, choice=applied.astype(jnp.int32),
                         violations=s.violations + (bad & flying))
        shown = e._replace(objective=self.target(out, ob))
        if alt_agl is not None:
            return out._replace(obs=self.inner._retarget_obs(shown, ob, alt_agl))
        return out._replace(obs=self.inner.observe(shown))

    def target(self, s: DecisionState, ob: obs_mod.Observation) -> jax.Array:
        """(B, 3) the objective each aircraft's flight actor is shown."""
        card, e = self.card, s.env
        pos, b = e.air.pos, self.cfg.n_blue
        # HOLD: a point always ahead on a circle about the hold centre
        rel = pos[:, :2] - s.hold_center[:, :2]
        ang = jnp.arctan2(rel[:, 1], rel[:, 0]) + jnp.pi / 3
        circle = s.hold_center[:, :2] + card.hold_radius_m * jnp.stack([jnp.cos(ang), jnp.sin(ang)], -1)
        hold = jnp.concatenate([circle, s.hold_center[:, 2:]], -1)
        # REROUTE: ahead, displaced away from the strongest displayed track
        lock = jnp.where(ob.threat_mask, ob.threats[..., LOCK_FEATURE], -1.0)
        left_of_nose = ob.threats[jnp.arange(b), jnp.argmax(lock, axis=1), 1] > 0
        to = (e.objective - pos)[:, :2]
        length = jnp.maximum(jnp.linalg.norm(to, axis=-1, keepdims=True), 1.0)
        along = to / length
        left = jnp.stack([-along[:, 1], along[:, 0]], -1)
        side = jnp.where(left_of_nose, -1.0, 1.0)[:, None]
        wp = pos[:, :2] + along * jnp.minimum(card.reroute_lookahead_m, length) + side * card.reroute_offset_m * left
        margin = self.cfg.edge_margin
        lo, hi = e.bounds[jnp.array([0, 2])] + margin, e.bounds[jnp.array([1, 3])] - margin
        reroute = jnp.concatenate([jnp.clip(wp, lo, hi), e.objective[:, 2:]], -1)
        hold = hold.at[:, :2].set(jnp.clip(hold[:, :2], lo, hi))
        # leaving: the nearest open recovery gate
        away = jnp.linalg.norm(e.resource.diversion_pos[..., :2] - pos[:, None, :2], axis=-1)
        gate = e.resource.diversion_pos[
            jnp.arange(b), jnp.argmin(jnp.where(e.resource.diversion_active, away, jnp.inf), axis=1)]
        t = jnp.where((s.choice == d.HOLD)[:, None], hold, e.objective)
        t = jnp.where((s.choice == d.REROUTE)[:, None], reroute, t)
        return jnp.where(s.leaving[:, None], gate, t)

    def step(self, s: DecisionState, action: jax.Array):
        """``(state, obs, terms, done, info)``. ``action`` is still (B, 3)."""
        card, e0 = self.card, s.env
        # A gate only recovers an aircraft that is leaving, and an aircraft that is
        # leaving can no longer complete the task by crossing the objective.
        away = jnp.where(s.leaving[:, None], jnp.full_like(e0.objective, 1e9), e0.objective)
        masked = e0._replace(objective=away, resource=e0.resource._replace(
            diversion_active=e0.resource.diversion_active & s.leaving[:, None]))
        e, terms, done, info, tparams, raw_det, air_vel = self.inner._step_core(masked, action)
        # The step ran with a stand-in objective for leaving aircraft. Zero out
        # their stand-in progress (which otherwise measures against 1e9) and
        # restore the real objective / distance trackers.
        terms = terms._replace(progress=jnp.where(s.leaving, 0.0, terms.progress))
        real_dist = jnp.linalg.norm((e0.objective - e.air.pos)[:, :2], axis=-1)
        e = e._replace(
            objective=e0.objective,
            prev_dist=real_dist,
            best_dist=jnp.where(s.leaving, e0.best_dist, jnp.minimum(e0.best_dist, real_dist)),
            resource=e.resource._replace(diversion_active=e0.resource.diversion_active),
        )
        ob = self.inner._observe_from_geometry(
            e, tparams, raw_det, blue_vel=air_vel, apply_live_mask=True,
        )
        flying = e.alive & ~e.reached & ~e.resource.diverted
        timed_out = (e.t >= self.cfg.max_steps) & flying
        outcome = d.classify(s.outcome, e.alive, e.reached, e.resource.diverted, timed_out,
                             s.choice, s.safety, s.justified)
        # risk_s counts seconds in a row above the risk limit. One step below the limit
        # resets it to zero.
        risk_s = jnp.where(self._own_lock(ob) > card.risk_limit, s.risk_s + self.cfg.dt, 0.0)
        nxt = s._replace(env=e, outcome=outcome, risk_s=risk_s)
        hold_s = jnp.where(d.blocked(card, self.facts(nxt, ob)), s.hold_s + self.cfg.dt, s.hold_s)
        nxt = self._decide(nxt._replace(hold_s=hold_s), ob, alt_agl=raw_det["alt_agl"])
        # ended aircraft keep their last choice as the record of how they ended
        nxt = nxt._replace(choice=jnp.where(flying, nxt.choice, s.choice))
        info = info | {"decision": nxt.choice, "decision_outcome": outcome, "lead": nxt.lead,
                       "unauthorized_requests": nxt.violations, "safety_abort": nxt.safety}
        return nxt, nxt.obs, terms, done, info
