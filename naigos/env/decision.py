"""Opt-in mission decision layer: card, choices, limits and the rule-based decider.

Design and evidence: docs/research/missions/decision-outline.md. One lead chooses
for the team; every aircraft keeps its own safety abort, which the lead cannot
override. Blue stays unarmed and its three flight controls are unchanged.

Every number here is a simulation assumption. None is a doctrinal threshold.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

DECISION_V1 = "mission-decision-v1"
NEVER = 1_000_000_000  # an event step that does not happen

CHOICES = ("CONTINUE", "HOLD", "REROUTE", "COMMIT", "DIVERT", "ABORT", "HAND_OFF", "REPORT_UNABLE")
CONTINUE, HOLD, REROUTE, COMMIT, DIVERT, ABORT, HAND_OFF, REPORT_UNABLE = range(len(CHOICES))

OUTCOMES = ("ongoing", "primary", "justified_abort", "unjustified_abort", "safe_divert",
            "loss", "timeout", "unauthorized")
(ONGOING, PRIMARY, JUSTIFIED_ABORT, UNJUSTIFIED_ABORT, SAFE_DIVERT,
 LOSS, TIMEOUT, UNAUTHORIZED) = range(len(OUTCOMES))


@dataclass(frozen=True)
class MissionCard:
    """What tasking hands the team. The risk limit belongs to the mission."""

    mission_id: str = "unnamed"
    risk_limit: float = 0.8  # own track quality an aircraft may accept
    risk_set_by: str = "tasking"
    risk_persist_s: float = 20.0  # sustained this long before the safety abort
    min_team: int = 2
    support_required: bool = False
    report_required: bool = False
    approval_required: bool = False
    report_max_age_s: float = 300.0
    report_min_confidence: float = 0.7
    fuel_margin_frac: float = 0.05  # kept above the reserve, fraction of initial fuel
    deadline_s: float = 900.0
    hold_max_s: float = 180.0
    lost_comms_plan: str = "CONTINUE"  # CONTINUE | HOLD | ABORT
    commit_radius_m: float = 15_000.0
    hold_radius_m: float = 4_000.0
    reroute_lock_frac: float = 0.6  # of risk_limit
    reroute_offset_m: float = 15_000.0
    reroute_lookahead_m: float = 30_000.0


@dataclass(frozen=True)
class Scenario:
    """Scripted events, as env step indices. Defaults: nothing goes wrong."""

    support_lost_step: int = NEVER
    comms_lost_step: int = NEVER
    weather_closed_step: int = NEVER
    weather_reopened_step: int = NEVER
    report_step: int = 0
    report_confidence: float = 1.0
    approval_step: int = 0


def card_problems(card: MissionCard, n_blue: int, objective_radius: float) -> list[str]:
    p: list[str] = []
    if not 1 <= card.min_team <= n_blue:
        p.append(f"min_team must be in [1, {n_blue}]")
    if not 0.0 < card.risk_limit <= 1.0 or not 0.0 < card.reroute_lock_frac <= 1.0:
        p.append("risk_limit and reroute_lock_frac must be in (0, 1]")
    if card.lost_comms_plan not in ("CONTINUE", "HOLD", "ABORT"):
        p.append("lost_comms_plan must be CONTINUE, HOLD or ABORT")
    if not 0.0 <= card.report_min_confidence <= 1.0:
        p.append("report_min_confidence must be in [0, 1]")
    if card.fuel_margin_frac < 0:
        p.append("fuel_margin_frac must be non-negative")
    for name in ("risk_persist_s", "report_max_age_s", "deadline_s", "hold_max_s",
                 "hold_radius_m", "reroute_offset_m", "reroute_lookahead_m"):
        if getattr(card, name) <= 0:
            p.append(f"{name} must be positive")
    if card.commit_radius_m <= objective_radius + 2.0 * card.hold_radius_m:
        p.append("commit_radius_m must leave room to hold without entering the objective")
    return p


class Facts(NamedTuple):
    """Everything the decider may use. Nothing here is hidden simulator truth."""

    active: jax.Array  # (B,) still flying the task
    finished: jax.Array  # (B,) completed it; still counts toward team strength
    own_lock: jax.Array  # (B,) highest track quality on the aircraft's own display
    risk_s: jax.Array  # (B,) time spent above the risk limit
    gate_margin: jax.Array  # (B,) fuel above reserve at the best recovery gate / initial
    primary_margin: jax.Array  # (B,) same, at the objective
    at_commit: jax.Array  # (B,) inside the commit radius
    elapsed_s: jax.Array  # ()
    hold_s: jax.Array  # () time the team has spent blocked
    support: jax.Array  # () bool
    comms: jax.Array  # () bool
    weather: jax.Array  # () bool
    report_age_s: jax.Array  # () inf if none received
    report_confidence: jax.Array  # ()
    approved: jax.Array  # () bool


def external_facts(sc: Scenario, t: jax.Array, dt: float) -> dict[str, jax.Array]:
    comms = t < sc.comms_lost_step
    # a message that had not arrived when the link dropped never arrives
    def received(step):
        return (t >= step) & (step < sc.comms_lost_step)

    got = received(sc.report_step)
    return dict(
        support=t < sc.support_lost_step,
        comms=comms,
        weather=(t < sc.weather_closed_step) | (t >= sc.weather_reopened_step),
        report_age_s=jnp.where(got, (t - sc.report_step) * dt, jnp.inf),
        report_confidence=jnp.where(got, sc.report_confidence, 0.0),
        approved=received(sc.approval_step),
    )


def checks_pass(card: MissionCard, f: Facts) -> jax.Array:
    """() bool -- may the team COMMIT? Identical for every decider."""
    report = (f.report_age_s <= card.report_max_age_s) & (f.report_confidence >= card.report_min_confidence)
    return ((f.support | (not card.support_required))
            & f.weather
            & (report | (not card.report_required))
            & (f.approved | (not card.approval_required))
            & (f.elapsed_s < card.deadline_s))


def safety_abort(card: MissionCard, f: Facts) -> jax.Array:
    """(B,) each aircraft's own abort. Uses no team or mission-value term."""
    # ponytail: arrival ends the sortie in this env, so a cleared aircraft that can
    # reach the objective is not diverted. Add egress fuel when return legs exist.
    finishing = f.at_commit & checks_pass(card, f) & (f.primary_margin >= 0.0)
    fuel = (f.gate_margin < card.fuel_margin_frac) & ~finishing
    return f.active & (fuel | (f.risk_s >= card.risk_persist_s))


def must_wait(card: MissionCard, f: Facts) -> jax.Array:
    """() bool -- wait wherever the team is: support, weather or comms."""
    return ((~f.support & card.support_required) | ~f.weather
            | (~f.comms & (card.lost_comms_plan == "HOLD")))


def blocked(card: MissionCard, f: Facts) -> jax.Array:
    """() bool -- waiting en route, or at the commit gate without its checks."""
    return (must_wait(card, f) | (jnp.any(f.at_commit & f.active) & ~checks_pass(card, f)))


def team_abort(card: MissionCard, f: Facts) -> jax.Array:
    """() bool."""
    return ((jnp.sum(f.active | f.finished) < card.min_team)
            | (f.elapsed_s >= card.deadline_s)
            | (~f.comms & (card.lost_comms_plan == "ABORT"))
            | (f.hold_s >= card.hold_max_s))


def unable(card: MissionCard, f: Facts) -> jax.Array:
    """() bool -- at tasking time, too few aircraft have fuel for the objective."""
    return (f.elapsed_s <= 0.0) & (jnp.sum(f.active & (f.primary_margin >= 0.0)) < card.min_team)


def rule_decide(card: MissionCard, f: Facts) -> jax.Array:
    """(B,) int32 team choice. Later lines have priority over earlier ones."""
    ok = checks_pass(card, f)
    c = jnp.full(f.active.shape, CONTINUE, dtype=jnp.int32)
    c = jnp.where(f.own_lock >= card.reroute_lock_frac * card.risk_limit, REROUTE, c)
    wait = must_wait(card, f)
    c = jnp.where(wait | (f.at_commit & ~ok), HOLD, c)
    c = jnp.where(f.at_commit & ok & ~wait, COMMIT, c)
    c = jnp.where(team_abort(card, f), ABORT, c)
    return jnp.where(unable(card, f), REPORT_UNABLE, c)


def always(choice: int):
    """Baseline decider: the same choice every step."""
    return lambda card, f: jnp.full(f.active.shape, choice, dtype=jnp.int32)


def enforce(card: MissionCard, f: Facts, requested: jax.Array, safety: jax.Array):
    """Hard limits on any decider. Returns ``(applied, violation)``, both (B,).

    COMMIT without its checks becomes HOLD. The safety abort beats every choice.
    """
    bad = (requested == COMMIT) & ~(f.at_commit & checks_pass(card, f))
    applied = jnp.where(bad, HOLD, requested)
    applied = jnp.where(safety & (applied != ABORT) & (applied != REPORT_UNABLE), DIVERT, applied)
    return applied.astype(jnp.int32), bad & f.active


def abort_justified(card: MissionCard, f: Facts, safety: jax.Array) -> jax.Array:
    """(B,) judged on what was observable then, never on how the episode ended."""
    return safety | team_abort(card, f) | unable(card, f)


def classify(prev, alive, reached, diverted, timed_out, applied, safety, justified):
    """(B,) first exclusive outcome.

    Only a safety abort is a safe divert. Any other recovery, however it was
    requested, is an abort and must have been justified when it was chosen.
    """
    new = jnp.full(prev.shape, ONGOING, dtype=jnp.int32)
    new = jnp.where(timed_out, TIMEOUT, new)
    abort = jnp.where(justified, JUSTIFIED_ABORT, UNJUSTIFIED_ABORT)
    new = jnp.where(diverted, jnp.where(safety, SAFE_DIVERT, abort), new)
    new = jnp.where(reached, jnp.where(applied == COMMIT, PRIMARY, UNAUTHORIZED), new)
    new = jnp.where(~alive, LOSS, new)
    return jnp.where(prev == ONGOING, new, prev).astype(jnp.int32)


def card_dict(card: MissionCard, sc: Scenario) -> dict:
    """Plain record of an episode's tasking, for provenance."""
    return {"model": DECISION_V1, "card": dataclasses.asdict(card), "scenario": dataclasses.asdict(sc)}
