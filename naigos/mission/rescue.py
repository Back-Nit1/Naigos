"""Rescue phases governed by the mission decision layer. Host-side, opt-in.

``naigos.env.decision`` decides and limits; the parent controller contributes the
camera model and its three-control guidance laws. Hidden group positions are read
in exactly two places, neither of which steers: boarding physics (`_board`) and the
label that tells the HUD and trace which group a contact probably is (`_label`).
See docs/RESCUE_DECISIONS.md.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..env import decision as d
from ..env import resource as resource_mod
from ..vision.csar import CSARMissionController

# Simulation assumptions. The default card's 15 km commit radius is a flight-route
# scale; a camera contact is only confirmed within about 1.4 km.
RESCUE_CARD = d.MissionCard(mission_id="rescue", report_required=True, approval_required=True,
                            commit_radius_m=4_500.0, hold_radius_m=1_500.0,
                            reroute_offset_m=4_000.0, reroute_lookahead_m=8_000.0)
GOOD_SIGNALS = ("Y_READY", "WAVING_URGENT", "PERSON_DETECTED")
DEPARTURES = (d.DIVERT, d.ABORT, d.REPORT_UNABLE)
UNSEEN_MAX_S = 180.0  # a contact not seen again for this long is given up
CONTACT_MAX_S = 600.0  # ... and so is one that never ends in boarding
PASS_MISSED_M, PASS_EXTEND_M = 1_100.0, 3_500.0  # missed pass: fly out this far, then return
SAME_CONTACT_M = 3_000.0  # two estimates closer than this are one contact


@dataclass
class Contact:
    """What one aircraft's camera has established. No group identity, no truth."""

    t0: float
    seen_t: float
    report_t: float | None = None
    report_conf: float = 0.0


def fuel_facts(cfg, state) -> Callable | None:
    """``f(target, exit) -> (gate_margin, primary_margin, gate)``, or None without endurance.

    Onboard burn estimate, never the hidden multiplier. The primary margin covers
    target and then exit, because a rescue has to fly home.
    """
    if not cfg.resource.enabled:
        return None
    air, rs = state.air, state.resource
    burn = jnp.full((cfg.n_blue,), cfg.resource.onboard_burn_multiplier)
    spare, scale = air.fuel - rs.reserve_fuel, jnp.maximum(rs.initial_fuel, 1e-3)

    def facts(target, exit_):
        target, exit_ = jnp.asarray(target), jnp.asarray(exit_)
        gates = spare[:, None] - resource_mod.fuel_to_go(cfg, air, rs.diversion_pos, burn)
        gates = jnp.where(rs.diversion_active, gates, -1e9)
        out = resource_mod.fuel_to_go(cfg, air, target[:, None, :], burn)[:, 0]
        home = resource_mod.fuel_to_go(cfg, air._replace(pos=target), exit_[:, None, :], burn)[:, 0]
        gate = rs.diversion_pos[jnp.arange(cfg.n_blue), jnp.argmax(gates, axis=1)]
        gate = jnp.where(jnp.any(rs.diversion_active, axis=1)[:, None], gate, exit_)
        return (np.asarray(jnp.max(gates, axis=1) / scale),
                np.asarray((spare - out - home) / scale), np.asarray(gate))

    return facts


def _classify_np(prev, alive, reached, diverted, timed_out, applied, safety, justified):
    """Host NumPy equivalent of `naigos.env.decision.classify` (avoids eager JAX dispatch)."""
    new = np.full(prev.shape, d.ONGOING, dtype=np.int32)
    new = np.where(timed_out, d.TIMEOUT, new)
    abort = np.where(justified, d.JUSTIFIED_ABORT, d.UNJUSTIFIED_ABORT)
    new = np.where(diverted, np.where(safety, d.SAFE_DIVERT, abort), new)
    new = np.where(reached, np.where(applied == d.COMMIT, d.PRIMARY, d.UNAUTHORIZED), new)
    new = np.where(~alive, d.LOSS, new)
    return np.where(prev == d.ONGOING, new, prev).astype(np.int32)


def _external_facts_np(sc: d.Scenario, t: int, dt: float, b: int) -> dict[str, np.ndarray]:
    """Host NumPy equivalent of `naigos.env.decision.external_facts`, broadcast to `(b,)`."""
    comms = t < sc.comms_lost_step
    got_report = (t >= sc.report_step) and (sc.report_step < sc.comms_lost_step)
    approved = (t >= sc.approval_step) and (sc.approval_step < sc.comms_lost_step)
    return {
        "support": np.full(b, t < sc.support_lost_step, dtype=bool),
        "comms": np.full(b, comms, dtype=bool),
        "weather": np.full(b, (t < sc.weather_closed_step) or (t >= sc.weather_reopened_step), dtype=bool),
        "report_age_s": np.full(b, (t - sc.report_step) * dt if got_report else np.inf, dtype=np.float32),
        "report_confidence": np.full(b, sc.report_confidence if got_report else 0.0, dtype=np.float32),
        "approved": np.full(b, approved, dtype=bool),
    }


@functools.lru_cache(maxsize=16)
def _compiled(card: d.MissionCard, decider: Callable):
    """The decision functions over stacked Facts, compiled once per card and decider."""
    def choose(f, safety):
        req = decider(card, f)
        applied, bad = d.enforce(card, f, req, safety)
        return req, applied, bad, d.abort_justified(card, f, safety), d.blocked(card, f), d.checks_pass(card, f)

    return jax.jit(jax.vmap(lambda f: d.safety_abort(card, f))), jax.jit(jax.vmap(choose, in_axes=(0, None)))


class RescueMissionController(CSARMissionController):
    """One scored mission. Build a new one for the next mission; it never resets.

    Each tick: ``steer_actions`` -> env step -> ``note_step`` (before any respawn)
    -> optional ``on_retask`` -> ``step``.
    """

    scored = True

    def __init__(self, *args, planner, card: d.MissionCard = RESCUE_CARD,
                 scenario: d.Scenario = d.Scenario(), decider: Callable = d.rule_decide,
                 goal: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        problems = d.card_problems(card, self.n_planes, self.pickup_radius_m)
        self.available = int(sum(g.count for g in self.groups))
        self.goal = self.available if goal is None else int(goal)
        if not 1 <= self.goal <= self.available:
            problems.append(f"goal must be in [1, {self.available}]")
        if problems:
            raise ValueError("invalid rescue mission:\n" + "\n".join(f"  - {p}" for p in problems))
        self.planner, self.card, self.scenario = planner, card, scenario
        b = self.n_planes
        self.lead = 0
        self.choice = np.zeros(b, int)
        self.contacts: list[Contact | None] = [None] * b
        self.safety, self.leaving, self.justified, self.handed_off, self.exited, self.lost, self.env_ended = (
            np.zeros(b, bool) for _ in range(7))
        self.risk_s, self.hold_s = np.zeros(b), np.zeros(b)
        self.refused, self.tracked_steps, self.envelope_steps, self.flown_steps = (
            np.zeros(b, int) for _ in range(4))
        self.delivered = np.zeros(b, int)
        self.lost_people = 0
        self.outcome = np.zeros(b, int)
        self.trace: list[dict] = []
        self.fuel_model = "unknown until the first step"
        self._final: dict | None = None
        self._steps = 0
        self._noted: dict | None = None
        self._holding, self._at_gate = np.zeros(b, bool), np.zeros(b, bool)
        self._hold_center = np.zeros((b, 2))
        self._outbound = np.zeros(b, bool)
        self._bearing = np.full(b, np.nan)
        self._exit: list[tuple | None] = [None] * b
        self._closed: list[tuple[float, float]] = []
        self._targets = np.zeros((b, 2))
        self._steering = False
        self._last_key: list = [None] * b
        self.guidance = np.zeros(b)  # weight applied on the last tick
        self._w_sum, self._w_n, self._w_max = 0.0, 0, 0.0

        self._safety_fn, self._choose_fn = _compiled(card, decider)

    # -------------------------------------------------------------- helpers
    def _get_group(self, group_id):
        # The parent's guidance falls back to a group's true position through here.
        return None if self._steering else super()._get_group(group_id)

    def _search_target(self, plane_idx, pos_xy):
        return tuple(self._targets[plane_idx])

    @property
    def aboard(self) -> int:
        return int(sum(p.passengers_aboard for p in self.planes))

    @property
    def retired(self) -> np.ndarray:
        """(B,) the airframe is no longer part of this mission."""
        return self.lost | self.env_ended

    @property
    def active(self) -> np.ndarray:
        return ~(self.retired | self.leaving | self.exited)

    @property
    def done(self) -> bool:
        return bool(np.all(self.retired | self.exited)
                    or (self.aboard == 0 and all(g.state == "extracted" for g in self.groups)))

    def _record(self, kind: str, i: int | None = None, **extra) -> None:
        rec = {"t": float(self.sim_t), "kind": kind, **extra}
        if i is not None:
            p = self.planes[i]
            rec |= {"aircraft": int(i), "phase": p.phase, "group": p.target_group_id,
                    "choice": d.CHOICES[self.choice[i]], "lead": int(self.lead)}
        self.trace.append(rec)

    def _label(self, i: int, xy, state: str) -> None:
        """Bookkeeping only: which group a contact probably is, for the HUD and trace."""
        p = self.planes[i]
        if p.target_group_id is None:
            near = [(math.dist(g.pos_enu[:2], xy), g.group_id) for g in self.groups
                    if g.state != "extracted" and g.assigned_plane is None]
            if near and min(near)[0] < 5_000.0:
                p.target_group_id = min(near)[1]
        g = self._get_group(p.target_group_id)
        if g is not None and g.state != "extracted":
            g.assigned_plane, g.state = int(i), state

    def _release(self, i: int) -> None:
        """Back to SEARCH with no contact. People aboard stay aboard."""
        p, aboard = self.planes[i], self.planes[i].passengers_aboard
        self._reset_plane(p)
        p.passengers_aboard = aboard
        self.contacts[i] = None
        self._at_gate[i] = False

    def _give_up(self, i: int, why: str) -> None:
        xy = self.planes[i].estimated_target_enu[:2]
        self._record("contact_dropped", i, reason=why, estimate=[float(v) for v in xy])
        self._closed.append(xy)
        self.planner.mark_resolved(*xy, self.pickup_radius_m)
        self._release(i)

    def _forfeit(self, i: int) -> None:
        p = self.planes[i]
        self.lost_people += p.passengers_aboard  # not returned to the ground, not counted
        p.passengers_aboard = 0
        self._release(i)

    def _lose(self, i: int) -> None:
        if not self.lost[i]:
            self._record("lost", i, people=int(self.planes[i].passengers_aboard))
            self.lost[i] = True
            self._forfeit(i)

    def _deliver(self, i: int) -> None:
        p = self.planes[i]
        if p.passengers_aboard:
            self.delivered[i] += p.passengers_aboard
            p.total_rescued = int(self.delivered[i])
            self._record("delivered", i, people=int(p.passengers_aboard))
            p.passengers_aboard = 0

    def _settle(self, timed_out: bool = False) -> None:
        """Outcomes through ``classify``; a loss overrides an earlier recovery."""
        completed = ((self.delivered > 0) & (self.exited | timed_out) & ~(self.leaving & ~self.justified)
                     & ~(self.leaving & ~self.exited)
                     & np.array([p.passengers_aboard == 0 for p in self.planes]))
        applied = np.where(self.env_ended, d.CONTINUE, d.COMMIT)
        prev = np.where(self.lost, d.ONGOING, self.outcome)
        over = np.full(self.n_planes, timed_out)
        self.outcome = _classify_np(
            prev, ~self.lost, completed | self.env_ended, self.exited, over, applied,
            self.safety, self.justified)

    # ------------------------------------------------------- environment in
    def note_step(self, *, alive, lock, tracked, in_envelope, recovered=None, track_bearing=None) -> None:
        """What the env resolved this tick. Call BEFORE a respawn can hide a loss.

        ``lock`` is each aircraft's own displayed track quality; ``track_bearing`` the
        ego-frame bearing of its strongest displayed track (nan: none), + to the left.
        """
        b = self.n_planes

        def arr(x, default, dtype):
            x = np.full(b, default, dtype) if x is None else np.asarray(x, dtype)
            if x.shape != (b,):
                raise ValueError(f"expected shape ({b},), got {x.shape}")
            return x

        lock = arr(lock, 0.0, float)
        self._bearing = arr(track_bearing, np.nan, float)
        alive, recovered = arr(alive, True, bool), arr(recovered, False, bool)
        tracked, in_envelope = arr(tracked, False, bool), arr(in_envelope, False, bool)
        flown = ~self.retired & ~self.exited
        self.flown_steps += flown
        self.tracked_steps += flown & tracked
        self.envelope_steps += flown & in_envelope
        self._noted = {"lock": lock}
        for i in range(b):
            if not alive[i]:
                self._lose(i)
            elif recovered[i] and flown[i]:  # a recovery gate is a safe landing
                self._deliver(i)
                self._release(i)
                self.exited[i] = True
        self._settle()

    def on_retask(self, done_mask) -> None:
        """The env ended these sorties. Nobody re-enters a scored mission by respawning."""
        mask = np.asarray(done_mask, bool)
        for i in np.flatnonzero(mask):
            if self._noted is None:
                self._lose(i)  # not told how it ended: fail closed
            elif not self.retired[i] and not self.exited[i]:
                # crossed the env's own objective, which is not part of a rescue
                self._record("env_ended", i, people=int(self.planes[i].passengers_aboard))
                self.env_ended[i] = True
                self._forfeit(i)
        self._settle()

    # ----------------------------------------------------------------- step
    def step(self, pos_enu, psi, gamma, phi, speed, alt_agl, alive, dt, render_preview=False,
             *, fuel: Callable | None = None) -> dict[str, Any]:
        if self._final is not None:
            raise RuntimeError("mission is finished; build a new controller")
        if self._noted is None:
            raise RuntimeError("note_step must be called every tick before step")
        del gamma, speed
        pos, psi, phi, agl = (np.asarray(v, float) for v in (pos_enu, psi, phi, alt_agl))
        alive, dt = np.asarray(alive, bool), float(dt)
        lock, self._noted = self._noted["lock"], None
        for i in np.flatnonzero(~alive):
            self._lose(i)
        self.risk_s = np.where(lock > self.card.risk_limit, self.risk_s + dt, 0.0)
        looked = self._look(pos, psi, phi, agl, render_preview)
        self._decide(pos, lock, looked, dt, fuel)
        for i in np.flatnonzero(~self.retired & ~self.exited):
            self._advance(i, pos[i], float(agl[i]), dt)
        self.sim_t += dt
        self._steps += 1
        self._settle()
        return {
            "sim_t": float(self.sim_t), "total_rescued": int(self.delivered.sum()),
            "phases": [p.phase for p in self.planes], "group_states": [g.state for g in self.groups],
            "readouts": [p.last_detection.readout if p.last_detection is not None else "Downward EO offline"
                         for p in self.planes],
        }

    def _look(self, pos, psi, phi, agl, preview) -> np.ndarray:
        """Camera pass: contacts, estimates and reports. Returns (B,) confirmed this tick."""
        looked, seen, in_use = np.zeros(self.n_planes, bool), [None] * self.n_planes, ~self.retired & ~self.exited
        for i, p in enumerate(self.planes):
            p.last_detection = None
            if not in_use[i]:
                continue
            frame = self.camera.render(pos[i], float(psi[i]), float(phi[i]), float(agl[i]), self.groups,
                                       sim_t=self.sim_t, seed=self.seed + i * 31)
            det = p.last_detection = self.vision.analyze(frame, float(agl[i]), phi=float(phi[i]),
                                                         encode_preview=preview)
            est = None
            if det.marker_found:
                est = self._est_world_from_detection(pos[i], float(psi[i]), float(agl[i]), det)
                seen[i] = (est[0], est[1], float(det.confidence))
            if not self.active[i]:
                continue
            c = self.contacts[i]
            if p.phase == "SEARCH" and est is not None:
                taken = [q.estimated_target_enu for j, q in enumerate(self.planes)
                         if self.contacts[j] is not None] + self._closed
                if all(math.dist(est[:2], t[:2]) > SAME_CONTACT_M for t in taken):
                    self.contacts[i] = Contact(self.sim_t, self.sim_t)
                    p.phase, p.estimated_target_enu = "CIRCLE_BACK", est
                    self._label(i, est[:2], "spotted")
                continue
            if c is None:
                continue
            if est is not None and not det.is_blurry and math.dist(
                    est[:2], p.estimated_target_enu[:2]) < SAME_CONTACT_M:
                p.estimated_target_enu, c.seen_t = est, self.sim_t
                if p.phase in ("VERIFY", "PICKUP_DOCK"):
                    if det.pose_signal == "N_ABORT":
                        self._give_up(i, "waved off")
                        continue
                    if det.pose_signal in GOOD_SIGNALS and det.lz_clear:
                        c.report_t, c.report_conf = self.sim_t, float(det.confidence)
                        looked[i] = True
            if p.phase == "CIRCLE_BACK":
                p.circle_back_steps += 1
                if (math.dist(p.estimated_target_enu[:2], pos[i, :2]) <= 1_400.0
                        and agl[i] <= 1_150.0 and abs(phi[i]) <= 0.48):
                    p.phase = "VERIFY"
                    self._label(i, p.estimated_target_enu[:2], "verifying")
            if self._holding[i]:
                c.seen_t = self.sim_t  # cannot look from the hold
            if self.sim_t - c.seen_t > UNSEEN_MAX_S:
                self._give_up(i, "not seen again")
            elif self.sim_t - c.t0 > CONTACT_MAX_S:
                self._give_up(i, "time spent")
            elif c.report_t is not None and self.sim_t - c.report_t > self.card.report_max_age_s:
                c.report_t = None  # go and look again
        self.planner.observe(pos, psi, phi, agl, in_use, seen)
        return looked

    def _facts(self, pos, lock, fuel) -> tuple[d.Facts, np.ndarray]:
        """One Facts per aircraft's own contact, stacked on a leading axis of B.

        Team strength is shared. The commit gate, report and hold clock are the
        contact's own, so one group's report can never clear another's boarding.
        """
        b, card, t = self.n_planes, self.card, self.sim_t
        exits = np.array([self._plane_exfil_target(p) for p in pos])
        target = np.array([p.estimated_target_enu if self.contacts[i] else exits[i]
                           for i, p in enumerate(self.planes)], float)
        if fuel is None:
            self.fuel_model = "disabled: no fuel facts, fuel can neither abort nor refuse"
            gate = primary = np.full(b, np.inf)
            gate_pos = exits
        else:
            self.fuel_model = resource_mod.__name__
            gate, primary, gate_pos = fuel(target, exits)
        reach = card.commit_radius_m + np.where(self._at_gate, 4.0 * card.hold_radius_m, 0.0)
        # no confirmed look, nothing to commit to: keep verifying
        at = np.array([c is not None and c.report_t is not None for c in self.contacts])
        at &= np.linalg.norm(target[:, :2] - pos[:, :2], axis=1) <= reach
        self._at_gate = at
        age = [t - c.report_t if c and c.report_t is not None else np.inf for c in self.contacts]
        conf = [c.report_conf if c and c.report_t is not None else 0.0 for c in self.contacts]
        ext = _external_facts_np(self.scenario, self._steps, 1.0, b)
        ext |= {"report_age_s": np.array(age, float), "report_confidence": np.array(conf)}
        tile = lambda x: np.tile(np.asarray(x), (b, 1))  # noqa: E731
        finished = self.exited & (self.outcome == d.PRIMARY)
        return d.Facts(active=tile(self.active), finished=tile(finished), own_lock=tile(lock),
                       risk_s=tile(self.risk_s), gate_margin=tile(gate), primary_margin=tile(primary),
                       at_commit=np.diag(at), elapsed_s=np.full(b, t), hold_s=self.hold_s.copy(), **ext), gate_pos

    def _decide(self, pos, lock, looked, dt, fuel) -> None:
        b, card = self.n_planes, self.card
        f, gate_pos = self._facts(pos, lock, fuel)
        own = np.arange(b)
        was = self.active
        # Safety first: latched, per aircraft, never seen by the lead's choice.
        self.safety |= np.asarray(self._safety_fn(f))[own, own]
        f = f._replace(active=f.active & ~self.safety)
        req, applied, bad, just, blocked, ok = (np.asarray(x) for x in self._choose_fn(f, self.safety))
        req, applied, bad, just = (np.array(x[own, own]) for x in (req, applied, bad, just))
        exfil = np.array([p.phase == "EXFIL" for p in self.planes])
        # an aircraft on its way out has nothing left to wait for
        applied[exfil & (applied == d.HOLD)] = d.CONTINUE
        self.hold_s += np.where(was & ~exfil & blocked, dt, 0.0)
        refused = was & (bad | (looked & (applied == d.HOLD)))
        self.refused += refused

        departs = np.isin(applied, DEPARTURES)
        others = was & ~self.safety & ~departs & (own != self.lead)
        hand = ((own == self.lead) & (departs | (applied == d.HAND_OFF))
                & ~self.handed_off & was & others.any())
        applied[(applied == d.HAND_OFF) & ~hand] = d.CONTINUE
        new = departs & was & ~hand
        self.justified = np.where(new | (hand & departs), just, self.justified)
        applied[hand] = d.HAND_OFF
        self.handed_off |= hand
        self.leaving |= new
        gone = self.leaving | ~was
        applied = np.where(self.leaving & ~new, self.choice, applied)
        self.choice = np.where(gone & ~self.leaving, self.choice, applied)

        # Succession: lowest-numbered aircraft still on task.
        fit = self.active & ~self.safety
        if hand[self.lead] or not fit[self.lead]:
            able = np.flatnonzero(fit & (own != self.lead))
            if able.size:
                old, self.lead = self.lead, int(able[0])
                self._record("lead", old, successor=self.lead)
                if hand[old]:
                    self._pass_contact(old, self.lead, bool(f.comms[0]))
        for i in np.flatnonzero(new):
            # ponytail: no recovery gates without endurance, so leaving means the exit line
            self._exit[i] = tuple(float(v) for v in gate_pos[i])
            self._release(i)
            self.planes[i].phase, self.planes[i].estimated_target_enu = "EXFIL", self._exit[i]

        holding = (self.choice == d.HOLD) & self.active
        for i in np.flatnonzero(holding & ~self._holding):
            c = pos[i, :2].copy()
            if self.contacts[i] is not None:  # the whole circle stays outside the commit radius
                centre = np.asarray(self.planes[i].estimated_target_enu[:2])
                away = c - centre
                r = np.linalg.norm(away)
                unit = away / r if r > 1.0 else np.array([1.0, 0.0])
                c = centre + unit * max(r, card.commit_radius_m + card.hold_radius_m)
            self._hold_center[i] = c
        self._holding = holding

        for i in np.flatnonzero(was):
            key = (int(self.choice[i]), bool(refused[i]))
            if key != self._last_key[i]:
                self._last_key[i] = key
                num = lambda x: float(x) if np.isfinite(x) else None  # noqa: E731
                self._record("refused_commit" if refused[i] else "decision", i,
                             requested=d.CHOICES[int(req[i])], facts={
                    "own_lock": num(lock[i]), "risk_s": num(self.risk_s[i]), "hold_s": num(f.hold_s[i]),
                    "gate_margin": num(f.gate_margin[i, i]), "primary_margin": num(f.primary_margin[i, i]),
                    "at_commit": bool(f.at_commit[i, i]), "safety": bool(self.safety[i]),
                    "support": bool(f.support[i]), "comms": bool(f.comms[i]), "weather": bool(f.weather[i]),
                    "approved": bool(f.approved[i]), "report_age_s": num(f.report_age_s[i]),
                    "report_confidence": num(f.report_confidence[i]), "checks_pass": bool(ok[i]),
                    "team": int((f.active[i] | f.finished[i]).sum())})

    def _pass_contact(self, old: int, new: int, comms: bool) -> None:
        """The successor takes the lead's contact if it is free and can be told about it."""
        a, z = self.planes[old], self.planes[new]
        c, xy, gid = self.contacts[old], a.estimated_target_enu, a.target_group_id
        if c is None:
            return
        self._release(old)
        if comms and z.phase == "SEARCH":
            c.t0 = c.seen_t = self.sim_t
            self.contacts[new] = c
            z.phase, z.estimated_target_enu, z.target_group_id = "CIRCLE_BACK", xy, gid
            self._label(new, xy[:2], "spotted")

    def _advance(self, i: int, pos, agl: float, dt: float) -> None:
        p = self.planes[i]
        c = self.contacts[i]
        if c is not None and self.choice[i] == d.COMMIT:
            if p.phase == "PICKUP_DOCK":
                self._board(i, pos, agl, dt)
            else:
                p.phase = "PICKUP_DOCK"
                self._label(i, p.estimated_target_enu[:2], "boarding")
        elif p.phase == "PICKUP_DOCK":  # clearance withdrawn
            p.phase = "VERIFY"
            self._label(i, p.estimated_target_enu[:2], "verifying")
        elif p.phase == "EXFIL":
            x0, x1 = self.bounds[:2]
            line = not self._custom_exfil and pos[0] <= x0 + 0.12 * max(x1 - x0, 1_000.0)
            if line or math.dist(p.estimated_target_enu[:2], pos[:2]) <= 3_000.0:
                self._deliver(i)
                if self.leaving[i]:
                    self.exited[i] = True
                    self._record("exited", i)
                else:
                    self._release(i)

    def _board(self, i: int, pos, agl: float, dt: float) -> None:
        """Boarding physics: the only place a true group position has an effect."""
        p = self.planes[i]
        near = [(math.dist(g.pos_enu[:2], pos[:2]), k) for k, g in enumerate(self.groups) if g.state != "extracted"]
        if not near or min(near)[0] > self.pickup_radius_m or agl > self.pickup_alt_agl_m:
            return
        g = self.groups[min(near)[1]]
        g.boarding_s += dt
        if g.boarding_s < g.boarding_required_s:
            return
        g.state = "extracted"
        p.passengers_aboard += g.count
        self._record("boarded", i, people=int(g.count), boarded_group=g.group_id)
        self.planner.mark_resolved(*p.estimated_target_enu[:2], self.pickup_radius_m)
        self._release(i)
        p.phase, p.estimated_target_enu = "EXFIL", self._plane_exfil_target(pos)

    # ------------------------------------------------------------- steering
    def _waypoint(self, i: int, pos, target, psi: float = 0.0):
        """Where HOLD, REROUTE or a missed pass sends the aircraft, or None to fly its phase."""
        card, q = self.card, pos[:2]
        if self._holding[i]:
            rel = q - self._hold_center[i]
            a = math.atan2(rel[1], rel[0]) + math.pi / 3  # always ahead on the circle
            return self._hold_center[i] + card.hold_radius_m * np.array([math.cos(a), math.sin(a)])
        if self.choice[i] == d.REROUTE and self.active[i] and np.isfinite(self._bearing[i]):
            to = np.asarray(target[:2]) - q
            length = max(float(np.linalg.norm(to)), 1.0)
            along = to / length
            side = -1.0 if self._bearing[i] > 0 else 1.0  # away from the track
            return (q + along * min(card.reroute_lookahead_m, length)
                    + side * card.reroute_offset_m * np.array([-along[1], along[0]]))
        # The parent turns hardest onto a marker inside its own turning circle and then
        # orbits it banked 60 degrees with the camera blurred. Fly out and come back level.
        self._outbound[i] &= self.contacts[i] is not None
        if self.contacts[i] is not None and self.planes[i].phase in ("CIRCLE_BACK", "VERIFY"):
            dist = math.dist(target[:2], q)
            err = math.atan2(target[1] - q[1], target[0] - q[0]) - psi
            if dist > PASS_EXTEND_M:
                self._outbound[i] = False
            elif dist < PASS_MISSED_M and math.cos(err) < math.cos(0.55):
                self._outbound[i] = True
            if self._outbound[i]:
                return q + 10_000.0 * np.array([math.cos(psi), math.sin(psi)])
        return None

    def steer_actions(self, base_actions, pos_enu, psi, gamma, phi, speed, alt_agl, alive, max_lock):
        """Parent guidance toward decided, observation-only targets. Exactly (B, 3)."""
        base = np.asarray(base_actions, np.float32)
        if base.shape != (self.n_planes, 3):
            raise ValueError(f"actions must be ({self.n_planes}, 3), got {base.shape}")
        pos, use = np.asarray(pos_enu, float), np.asarray(alive, bool) & ~self.retired
        searching = use & self.active & np.array([p.phase == "SEARCH" for p in self.planes])
        self._targets = np.array(self.planner.targets(pos, np.asarray(psi, float), searching), float)
        keep = [(p.phase, p.estimated_target_enu) for p in self.planes]
        try:
            self._steering = True
            for i, p in enumerate(self.planes):
                if self.leaving[i] or self.exited[i]:
                    p.phase = "EXFIL"
                    p.estimated_target_enu = self._exit[i] or self._plane_exfil_target(pos[i])
                    continue
                wp = self._waypoint(i, pos[i], self._targets[i] if p.phase == "SEARCH"
                                    else p.estimated_target_enu, float(psi[i]))
                if wp is not None:
                    x0, x1, y0, y1 = self.bounds
                    m = 0.08 * min(x1 - x0, y1 - y0)
                    # ponytail: near the map edge this can pull a hold inside the commit radius
                    self._targets[i] = np.clip(wp, [x0 + m, y0 + m], [x1 - m, y1 - m])
                    p.phase = "SEARCH"
            # Guidance is affine in the policy's action, so its weight is measured here
            # rather than copied from the parent's table.
            out, hi, lo = (super(RescueMissionController, self).steer_actions(
                a, pos, psi, gamma, phi, speed, alt_agl, use, max_lock)
                for a in (base, np.ones_like(base), -np.ones_like(base)))
        finally:
            self._steering = False
            for p, (phase, est) in zip(self.planes, keep):
                p.phase, p.estimated_target_enu = phase, est
        self.guidance = np.round(1.0 - (hi - lo)[:, 0] / 2.0, 6)
        flown = self.guidance[np.asarray(alive, bool)]
        self._w_sum += float(flown.sum())
        self._w_n += flown.size
        self._w_max = max(self._w_max, float(flown.max(initial=0.0)))
        return out

    # -------------------------------------------------------------- results
    def guidance_report(self) -> dict:
        return {"mean": self._w_sum / max(self._w_n, 1), "max": self._w_max, "aircraft_steps": self._w_n,
                "note": "hand-written guidance blended over the policy; not policy performance"}

    def tally(self) -> dict:
        """Exactly the fields of naigos.rl.decision_reward.MissionTally.

        ``lost`` is any cause and one-way: nothing in this class clears it. One lost
        aircraft zeroes the whole team's score.
        """
        return {"saved": int(self.delivered.sum()), "goal": self.goal, "available": self.available,
                "lost": self.lost.copy(), "tracked_steps": self.tracked_steps.copy(),
                "envelope_steps": self.envelope_steps.copy(), "flown_steps": self.flown_steps.copy(),
                "outcome": self.outcome.copy()}

    def people(self) -> dict:
        return {"available": self.available, "delivered": int(self.delivered.sum()),
                "aboard": self.aboard, "lost": int(self.lost_people),
                "on_ground": int(sum(g.count for g in self.groups if g.state != "extracted"))}

    def finish(self) -> dict:
        """Close the mission: still-flying aircraft time out. People aboard are not saved."""
        if self._final is None:
            self._settle(timed_out=True)
            self._final = self.tally()
            self._record("final", tally={k: v.tolist() if isinstance(v, np.ndarray) else v
                                         for k, v in self._final.items()},
                         people=self.people(), guidance=self.guidance_report(),
                         refused_commits=self.refused.tolist(), fuel_model=self.fuel_model,
                         tasking={"card": dataclasses.asdict(self.card),
                                  "scenario": dataclasses.asdict(self.scenario)})
        return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in self._final.items()}

    def to_frame_payload(self, georef) -> dict:
        out = super().to_frame_payload(georef)
        out["decision"] = {
            "lead": int(self.lead), "choice": [d.CHOICES[c] for c in self.choice],
            "safety_abort": self.safety.tolist(), "leaving": self.leaving.tolist(), "lost": self.lost.tolist(),
            "outcome": [d.OUTCOMES[o] for o in self.outcome], "refused_commits": self.refused.tolist(),
            "people": self.people(), "goal": self.goal, "elapsed_s": float(self.sim_t),
            "deadline_s": self.card.deadline_s, "fuel_model": self.fuel_model, "done": self.done,
            "guidance_weight": self.guidance.tolist(), "guidance": self.guidance_report(),
        }
        return out
