"""Rescue controller under the decision layer.

Camera and vision are stubs: naigos/vision/camera.py overflows int32 for seeds >= 26
under NumPy 2, and plane i uses seed + 31*i, so the real one fails at plane 1.
"""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from naigos.env import decision as d
from naigos.env.config import RESOURCE_WORLD_L1, EnvConfig, ResourceWorldConfig
from naigos.env.flight_env import NaigosEnv
from naigos.mission.rescue import RESCUE_CARD, RescueMissionController, fuel_facts
from naigos.vision.csar import StrandedGroup
from naigos.vision.detector import VisionDetection

B, DT = 4, 2.0
SITE = (50_000.0, 50_000.0, 0.0)
SITE2 = (50_000.0, 20_000.0, 0.0)
HOME = np.array([[30_000.0, 20_000.0 + 20_000.0 * i, 600.0] for i in range(B)])


class Planner:
    def __init__(self):
        self.seen, self.resolved = [], []

    def observe(self, pos, psi, phi, agl, alive, detections):
        self.seen.append((list(alive), detections))

    def targets(self, pos, psi, alive, risk=None):
        return np.asarray(pos)[:, :2] + [5_000.0, 1_000.0]

    def mark_resolved(self, x, y, radius_m):
        self.resolved.append((x, y))


def det(**kw):
    base = dict(marker_found=True, confidence=0.95, bearing_label="", rel_x_norm=0.0, rel_y_norm=0.0,
                est_ground_offset_m=(0.0, 0.0), orange_area_px=40, bbox=None, strobe_detected=False,
                sharpness=99.0, is_blurry=False, lz_clear=True, pose_signal="Y_READY",
                pose_backend="stub", readout="stub")
    return VisionDetection(**(base | kw))


class Rig:
    """Positions are set by the test; `view[i]` is what plane i's camera reports."""

    def __init__(self, sites=(SITE, SITE2), counts=(3, 2), **kw):
        groups = [StrandedGroup(k + 1, s, count=c) for k, (s, c) in enumerate(zip(sites, counts))]
        self.planner = Planner()
        self.c = RescueMissionController(bounds=(0, 1e5, 0, 1e5), n_planes=B, groups=groups,
                                         planner=self.planner, **kw)
        self.view = [None] * B
        self.c.camera = SimpleNamespace(render=lambda *a, seed, **k: seed // 31)
        self.c.vision = SimpleNamespace(
            analyze=lambda i, agl, **k: self.view[i] or det(marker_found=False, pose_signal="NONE"))
        self.pos, self.alive = HOME.copy(), np.ones(B, bool)
        self.lock, self.psi = np.zeros(B), np.zeros(B)
        self.fuel = None

    def tick(self, n=1, done=None, **note):
        for _ in range(n):
            z = np.zeros(B)
            self.c.note_step(**(dict(alive=self.alive, lock=self.lock, tracked=self.lock > 0.35,
                                     in_envelope=z > 0) | note))
            if done is not None:
                self.c.on_retask(done)
            self.c.step(self.pos, self.psi, z, z, z + 120, self.pos[:, 2], self.alive, DT, fuel=self.fuel)

    def steer(self, base=None, lock=None):
        z = np.zeros(B)
        base = np.zeros((B, 3), np.float32) if base is None else base
        return self.c.steer_actions(base, self.pos, self.psi, z, z, z + 120, self.pos[:, 2], self.alive,
                                    self.lock if lock is None else lock)

    def over(self, i, site=SITE, **kw):
        self.pos[i], self.view[i] = (*site[:2], 600.0), det(**kw)

    def verify(self, i=0, site=SITE, **kw):
        """Contact, then close enough that the next tick is the first VERIFY look."""
        self.over(i, site, **kw)
        self.tick(2)
        assert self.c.planes[i].phase == "VERIFY"

    def board(self, i=0, site=SITE):
        self.verify(i, site)
        self.tick(4)
        assert self.c.planes[i].phase == "EXFIL", self.c.planes[i].phase
        self.view[i] = None

    def home(self, i=0):
        self.view[i] = None
        self.pos[i] = (9_000.0, 50_000.0, 900.0)
        self.tick()

    def ch(self, i=0):
        return d.CHOICES[self.c.choice[i]]


# ------------------------------------------------------------- the commit gate
def test_cleared_rescue_commits_boards_and_counts_only_on_delivery():
    r = Rig()
    r.verify()
    r.tick()
    assert r.ch() == "COMMIT" and r.c.planes[0].phase == "PICKUP_DOCK"
    r.tick(3)
    assert r.c.planes[0].phase == "EXFIL"
    assert r.c.tally()["saved"] == 0 and r.c.planes[0].total_rescued == 0
    assert r.c.people() == {"available": 5, "delivered": 0, "aboard": 3, "lost": 0, "on_ground": 2}
    r.home()
    assert r.c.tally()["saved"] == 3 and r.c.planes[0].total_rescued == 3
    assert r.c.people()["aboard"] == 0 and r.c.planes[0].phase == "SEARCH"
    assert r.planner.resolved == [SITE[:2]]
    assert d.OUTCOMES[r.c.finish()["outcome"][0]] == "primary"


def test_refused_commit_is_recorded_and_holds():
    cases = [
        (dict(scenario=d.Scenario(approval_step=d.NEVER)), {}),
        (dict(scenario=d.Scenario(weather_closed_step=2)), {}),
        (dict(scenario=d.Scenario(comms_lost_step=0)), {}),  # the approval never arrives
        (dict(), {"confidence": 0.5}),
        (dict(card=replace(RESCUE_CARD, support_required=True), scenario=d.Scenario(support_lost_step=2)), {}),
    ]
    for kw, view in cases:
        r = Rig(**kw)
        r.verify(**view)
        r.tick(5)
        assert r.ch() == "HOLD" and r.c.planes[0].phase == "VERIFY", (kw, view)
        assert r.c.refused[0] > 0 and r.c.people()["aboard"] == 0, (kw, view)
        rec = next(t for t in r.c.trace if t["kind"] == "refused_commit")
        assert rec["aircraft"] == 0 and rec["group"] == 1 and not rec["facts"]["checks_pass"], (kw, view)


def test_without_a_confirmed_look_there_is_no_report_and_no_boarding():
    for view in ({"lz_clear": False}, {"pose_signal": "NONE"}, {"is_blurry": True}):
        r = Rig()
        r.verify(**view)
        r.tick(8)
        assert r.c.contacts[0].report_t is None and r.ch() == "CONTINUE", view
        assert r.c.people()["aboard"] == 0, view


def test_no_decider_can_commit_past_the_limits():
    r = Rig(decider=d.always(d.COMMIT), scenario=d.Scenario(approval_step=d.NEVER))
    r.verify()
    r.tick(10)
    assert r.ch() == "HOLD" and r.c.people()["aboard"] == 0 and r.c.refused[0] >= 10
    r = Rig(decider=d.always(d.COMMIT))
    r.tick()
    assert (r.c.choice == d.HOLD).all() and (r.c.refused == 1).all()


def test_one_groups_report_never_clears_another():
    r = Rig()
    r.over(0)
    r.over(1, SITE2, pose_signal="NONE")
    r.tick(6)
    assert r.c.people()["aboard"] == 3
    assert r.c.planes[1].phase == "VERIFY" and r.ch(1) == "CONTINUE" and r.c.hold_s[1] == 0.0


def test_clearance_withdrawn_during_boarding_stops_it():
    r = Rig(scenario=d.Scenario(weather_closed_step=4))
    r.verify()
    r.tick(10)
    assert r.c.planes[0].phase == "VERIFY" and r.c.people()["aboard"] == 0 and r.ch() == "HOLD"


def test_stale_report_is_dropped_and_looked_for_again():
    r = Rig(card=replace(RESCUE_CARD, report_max_age_s=20.0), scenario=d.Scenario(approval_step=d.NEVER))
    r.verify()
    r.tick()
    assert r.ch() == "HOLD"
    r.view[0] = None
    r.tick(12)
    assert r.c.contacts[0].report_t is None and r.ch() == "CONTINUE"


def test_hold_stays_outside_the_commit_radius_and_expires_to_an_abort():
    r = Rig(scenario=d.Scenario(approval_step=d.NEVER))
    r.verify(1)
    r.pos[1, 0] += 900.0
    r.tick(2)
    card, centre = r.c.card, r.c._hold_center[1]
    assert np.linalg.norm(centre - SITE[:2]) >= card.commit_radius_m + card.hold_radius_m - 1.0
    wp = r.c._waypoint(1, r.pos[1], SITE)
    assert abs(np.linalg.norm(wp - centre) - card.hold_radius_m) < 1.0
    r.tick(int(card.hold_max_s / DT) + 2)
    assert r.c.leaving.tolist() == [False, True, False, False] and r.c.justified[1]
    assert r.c.groups[0].state == "hidden" and r.c.groups[0].assigned_plane is None


# ----------------------------------------------------------------- safety abort
def test_safety_abort_beats_the_lead_and_is_latched_per_aircraft():
    r = Rig(decider=d.always(d.CONTINUE))
    r.lock[2] = 0.9
    r.tick(int(r.c.card.risk_persist_s / DT))
    assert r.c.safety.tolist() == [False, False, True, False]
    assert r.ch(2) == "DIVERT" and r.ch(0) == "CONTINUE"
    r.lock[2] = 0.0
    r.tick(5)
    assert r.c.safety[2] and r.ch(2) == "DIVERT" and r.c.leaving[2]
    r.home(2)
    assert d.OUTCOMES[r.c.outcome[2]] == "safe_divert"


def test_risk_must_be_sustained():
    r = Rig()
    for _ in range(20):
        r.lock[2] = 0.9
        r.tick(5)
        r.lock[2] = 0.0
        r.tick()
    assert not r.c.safety.any()


def test_safety_abort_during_boarding_releases_the_group():
    r = Rig()
    r.verify(1)
    r.tick(2)
    assert r.c.groups[0].boarding_s > 0
    r.lock[1] = 0.9
    r.c.risk_s[1] = r.c.card.risk_persist_s
    r.tick(3)
    g = r.c.groups[0]
    assert r.ch(1) == "DIVERT" and (g.state, g.assigned_plane, g.boarding_s) == ("hidden", None, 0.0)
    assert r.c.planes[1].phase == "EXFIL" and r.c.people()["aboard"] == 0


def test_a_diverting_carrier_still_delivers_at_the_exit():
    r = Rig()
    r.board(1)
    r.c.risk_s[1] = 99.0
    r.lock[1] = 0.9
    r.tick()
    assert r.ch(1) == "DIVERT" and r.c.people()["aboard"] == 3
    r.home(1)
    assert r.c.tally()["saved"] == 3 and r.c.exited[1]


# ------------------------------------------------------- people and lost aircraft
def test_lost_carrier_delivers_nobody_and_latches_through_a_respawn():
    r = Rig()
    r.board()
    r.alive[0] = False
    z = np.zeros(B)
    r.c.note_step(alive=r.alive, lock=z, tracked=z > 0, in_envelope=z > 0)
    r.alive[0] = True  # the viewer respawned it before step
    r.c.on_retask(np.array([True, False, False, False]))
    r.c.step(r.pos, z, z, z, z, r.pos[:, 2], r.alive, DT)
    r.home()
    r.tick(5)
    assert r.c.groups[0].state == "extracted"  # not returned to the ground
    base = np.full((B, 3), 0.3, np.float32)
    np.testing.assert_array_equal(r.steer(base)[0], base[0])  # the respawn is not in the mission
    t = r.c.finish()
    assert t["saved"] == 0 and t["lost"].tolist() == [True, False, False, False]
    assert d.OUTCOMES[t["outcome"][0]] == "loss"
    assert r.c.people() == {"available": 5, "delivered": 0, "aboard": 0, "lost": 3, "on_ground": 2}


def test_unreported_respawn_fails_closed_as_a_loss():
    r = Rig()
    r.c.on_retask([True, False, False, False])
    assert r.c.tally()["lost"].tolist() == [True, False, False, False]
    with pytest.raises(RuntimeError):
        r.c.step(r.pos, r.psi, r.psi, r.psi, r.psi, r.pos[:, 2], r.alive, DT)


def test_nothing_clears_a_loss():
    r = Rig()
    r.alive[0] = False
    r.tick()
    r.alive[0] = True
    for done in ([True] * B, [False] * B, [True, False, False, False]):
        r.tick(3, done=np.array(done), recovered=np.array([True] + [False] * 3))
        assert r.c.lost[0] and not r.c.exited[0]
    r.c.tally()["lost"][:] = False  # callers get copies
    r.c.finish()["lost"][:] = False
    t = r.c.finish()
    assert t["lost"].tolist() == [True, False, False, False] and r.c.lost[0]
    assert d.OUTCOMES[t["outcome"][0]] == "loss"


def test_loss_latches_when_seen_only_by_step_and_after_a_safe_exit():
    r = Rig()
    r.alive[3] = False
    r.tick(alive=np.ones(B, bool))
    assert r.c.lost[3]
    r = Rig()
    r.board()
    r.home()
    r.c.leaving[0], r.c.exited[0] = True, True
    r.tick()
    assert d.OUTCOMES[r.c.outcome[0]] != "ongoing"
    r.alive[0] = False
    r.tick()
    t = r.c.tally()
    assert t["lost"][0] and d.OUTCOMES[t["outcome"][0]] == "loss" and t["saved"] == 3


def test_crossing_the_env_objective_forfeits_people_without_being_a_loss():
    r = Rig()
    r.board()
    r.tick(done=np.array([True, False, False, False]))
    assert not r.c.lost[0] and r.c.people()["lost"] == 3
    assert d.OUTCOMES[r.c.outcome[0]] == "unauthorized"


def test_no_respawn_and_goal_and_available_are_fixed():
    r = Rig(goal=4)
    r.board()
    r.home()
    r.board(0, SITE2)
    r.home()
    r.tick(5)
    t = r.c.finish()
    assert len(r.c.groups) == 2 and r.c.done
    assert (t["saved"], t["goal"], t["available"]) == (5, 4, 5)
    for bad in (0, 6):
        with pytest.raises(ValueError):
            Rig(goal=bad)
    with pytest.raises(ValueError):
        Rig(card=d.MissionCard(commit_radius_m=1_000.0))  # an invalid card is refused too


def test_people_still_aboard_at_the_end_are_not_saved():
    r = Rig()
    r.board()
    t = r.c.finish()
    assert t["saved"] == 0 and d.OUTCOMES[t["outcome"][0]] == "timeout"


# -------------------------------------------------------------------- hidden truth
def test_same_observations_with_different_hidden_positions_give_the_same_actions():
    def fly(sites, counts):
        r, out = Rig(sites, counts), []
        path = [(30_000, 700, None), (50_000, 600, det()), (50_200, 600, det()),
                (49_900, 600, det(pose_signal="NONE")), (49_800, 600, det()), (50_300, 600, det()),
                (50_500, 600, det()), (50_900, 600, None),
                (51_200, 600, det(est_ground_offset_m=(-700.0, 400.0)))]
        for x, z, v in path:
            r.pos[0], r.view[0] = (x, 50_000.0, z), v
            r.tick()
            out.append(r.steer())
        return np.array(out), [(t["kind"], t.get("choice"), t.get("phase")) for t in r.c.trace], r.planner.seen

    a = fly([(20_000.0, 80_000.0, 0.0), (70_000.0, 70_000.0, 0.0)], (3, 2))
    b = fly([(51_900.0, 53_500.0, 0.0), (48_500.0, 48_000.0, 0.0)], (2, 4))  # nearby, never boardable
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1] and a[2] == b[2]
    assert any(c == "COMMIT" for _, c, _ in a[1])


def test_boarding_range_is_physics_and_uses_the_true_position():
    r = Rig([(51_300.0, 50_000.0, 0.0)], (3,))
    r.verify()
    r.tick(8)
    assert r.c.planes[0].phase == "PICKUP_DOCK" and r.c.people()["aboard"] == 0
    r.pos[0, 0] += 500.0
    r.tick(3)
    assert r.c.people()["aboard"] == 3
    r = Rig()
    r.verify()
    r.tick()
    r.pos[0, 2] = 950.0
    r.tick(6)
    assert r.c.people()["aboard"] == 0  # too high


def test_search_flies_the_planner_and_feeds_it():
    r = Rig()
    r.over(0)
    r.tick()
    alive, seen = r.planner.seen[-1]
    assert alive == [True] * B and seen[0] == (*SITE[:2], 0.95) and seen[1:] == [None] * 3
    before = r.steer()
    r.planner.targets = lambda pos, psi, alive, risk=None: np.asarray(pos)[:, :2] + [0.0, -5_000.0]
    after = r.steer()
    np.testing.assert_array_equal(before[0], after[0])  # on its contact, not searching
    assert (before[1:, 0] > 0).all() and (after[1:, 0] < 0).all()


def test_false_contacts_and_waved_off_sites_are_given_up_and_not_rejoined():
    r = Rig()
    r.over(0)
    r.tick()
    r.view[0] = None
    r.tick(95)
    assert r.c.planes[0].phase == "SEARCH" and r.planner.resolved == [SITE[:2]]
    r.over(0)
    r.tick()
    assert r.c.planes[0].phase == "SEARCH"
    r = Rig()
    r.verify(pose_signal="N_ABORT")
    r.tick(3)
    assert r.c.planes[0].phase == "SEARCH" and r.c.groups[0].assigned_plane is None


def test_two_aircraft_do_not_take_one_contact():
    r = Rig()
    r.over(0)
    r.over(1)
    r.tick(3)
    assert r.c.contacts[0] and r.c.contacts[1] is None


# ---------------------------------------------------------------- lead, departures
def test_departing_lead_hands_off_role_and_group():
    r = Rig()
    r.verify(0)
    r.c.safety[0] = True
    r.tick()
    assert r.ch() == "HAND_OFF" and r.c.lead == 1
    assert r.c.contacts[0] is None and r.c.contacts[1] is not None
    assert r.c.planes[1].target_group_id == 1 and r.c.groups[0].assigned_plane == 1
    r.tick()
    assert r.ch() == "DIVERT" and r.c.leaving[0]


def test_group_is_not_passed_without_comms():
    r = Rig(card=replace(RESCUE_CARD, approval_required=False), scenario=d.Scenario(comms_lost_step=2))
    r.verify(0)
    r.c.safety[0] = True
    r.tick()
    assert r.c.lead == 1 and not any(r.c.contacts) and r.c.groups[0].state == "hidden"


def test_lead_succession_when_the_lead_is_lost_skips_the_unfit():
    r = Rig()
    r.alive[:2] = False
    r.tick()
    assert r.c.lead == 2


def test_losing_the_minimum_team_aborts_everyone():
    r = Rig()
    r.tick()
    r.alive[:3] = False
    r.tick()
    assert r.ch(3) == "ABORT" and r.c.leaving[3] and r.c.justified[3]
    r.home(3)
    assert d.OUTCOMES[r.c.outcome[3]] == "justified_abort"


def test_unjustified_abort_is_labelled():
    r = Rig(decider=d.always(d.ABORT))
    r.tick()
    r.pos[:] = (9_000.0, 50_000.0, 900.0)
    r.tick(2)
    assert {d.OUTCOMES[o] for o in r.c.outcome} == {"unjustified_abort"} and r.c.done


def test_carrier_does_not_hold_on_its_way_out():
    r = Rig(scenario=d.Scenario(weather_closed_step=6))
    r.board()
    r.tick(5)
    assert r.ch(0) == "CONTINUE" and r.ch(1) == "HOLD" and r.c.hold_s[0] == 0.0


# ------------------------------------------------------------------------ steering
def test_action_shape_bounds_and_rejection_of_a_fourth_control():
    rng = np.random.default_rng(0)
    r = Rig()
    r.over(0)
    for _ in range(12):
        r.tick()
        a = r.steer(rng.uniform(-3, 3, (B, 3)).astype(np.float32))
        assert a.shape == (B, 3) and np.abs(a).max() <= 1.0
    with pytest.raises(ValueError):
        r.steer(np.zeros((B, 4), np.float32))


def test_policy_has_full_authority_above_lock_035():
    for state in ("search", "dock", "hold", "leave", "reroute"):
        decider = {"leave": d.always(d.ABORT), "reroute": d.always(d.REROUTE)}.get(state, d.rule_decide)
        r = Rig(scenario=d.Scenario(approval_step=d.NEVER if state == "hold" else 0), decider=decider)
        if state in ("dock", "hold"):
            r.verify()
        r.tick()
        base = np.random.default_rng(1).uniform(-1, 1, (B, 3)).astype(np.float32)
        np.testing.assert_array_equal(r.steer(base, np.full(B, 0.351)), base, err_msg=state)
        assert (r.c.guidance == 0).all(), state
        assert not np.array_equal(r.steer(base, np.full(B, 0.2)), base), state


def test_guidance_weight_is_the_one_applied():
    r = Rig()
    r.tick()
    r.steer()
    assert r.c.guidance == pytest.approx(0.75)
    r.steer(lock=np.array([0.0, 0.25, 0.35, 0.9]))
    assert r.c.guidance == pytest.approx([0.75, 0.375, 0.0, 0.0], abs=1e-5)
    g = r.c.guidance_report()
    assert g["max"] == pytest.approx(0.75) and g["mean"] == pytest.approx((4 * 0.75 + 1.125) / 8)


def test_reroute_is_displaced_away_from_the_track():
    for bearing, sign in ((0.5, -1), (-0.5, 1)):
        r = Rig(decider=d.always(d.REROUTE))
        r.tick(track_bearing=np.full(B, bearing))
        wp = r.c._waypoint(0, r.pos[0], r.pos[0] + [20_000.0, 0.0, 0.0])
        assert wp == pytest.approx(r.pos[0, :2] + [8_000.0, sign * 4_000.0]), bearing
        assert np.sign(r.steer()[0, 0]) == sign, bearing
        r.tick()  # no displayed track: nothing to steer away from
        assert r.c._waypoint(0, r.pos[0], SITE) is None, bearing


def test_leaving_aircraft_is_steered_to_the_exit():
    r = Rig(decider=d.always(d.ABORT))
    r.psi[:] = np.pi
    r.pos[:, 1] = 50_000.0
    r.tick(2)
    r.pos[0, 1] += 8_000.0
    a = r.steer()
    assert a[0, 0] > 0.1 and abs(a[1, 0]) < 0.05 and (a[:, 2] > 0.8).all()


def test_hold_is_flown_not_only_chosen():
    r = Rig(scenario=d.Scenario(weather_closed_step=0))
    r.tick()
    assert (r.c.choice == d.HOLD).all()
    # 60 degrees left of the nose, so every aircraft banks left whatever the planner wants
    r.planner.targets = lambda pos, psi, alive, risk=None: np.asarray(pos)[:, :2] + [0.0, -5_000.0]
    assert (r.steer()[:, 0] > 0.3).all()


# ---------------------------------------------------------------------------- fuel
def fuel_fn(gate, primary):
    return lambda target, exit_: (np.array(gate, float), np.array(primary, float), np.full((B, 3), 7.0))


def test_fuel_absence_is_stated_and_never_invented():
    r = Rig()
    r.tick()
    assert "disabled" in r.c.fuel_model
    assert r.c.trace[0]["facts"]["gate_margin"] is None


def test_fuel_abort_and_the_cleared_aircraft_exception():
    r = Rig()
    r.fuel = fuel_fn([0.5, 0.5, 0.01, 0.5], [1, 1, -1, 1])
    r.tick()
    assert r.ch(2) == "DIVERT" and r.c._exit[2] == (7.0, 7.0, 7.0)
    for primary, choice in ((0.1, "COMMIT"), (-0.1, "DIVERT")):
        r = Rig()
        r.verify(1)
        r.fuel = fuel_fn([0.5, 0.01, 0.5, 0.5], [1, primary, 1, 1])
        r.tick()
        assert r.ch(1) == choice


def test_too_little_fuel_at_tasking_is_reported_unable():
    r = Rig()
    r.fuel = fuel_fn([1] * 4, [1, -1, -1, -1])
    r.tick()
    assert (r.c.choice == d.REPORT_UNABLE).all() and r.c.justified.all()


def test_fuel_facts_come_from_the_resource_model():
    assert fuel_facts(EnvConfig(), None) is None
    cfg = EnvConfig(resource=ResourceWorldConfig(model=RESOURCE_WORLD_L1))
    state, _ = NaigosEnv(cfg).reset(jax.random.PRNGKey(0))
    hidden = state._replace(resource=state.resource._replace(burn_multiplier=state.resource.burn_multiplier * 3))
    here, far = state.air.pos, state.air.pos + jnp.array([20_000.0, 0.0, 0.0])
    one, two = fuel_facts(cfg, state)(far, far), fuel_facts(cfg, state)(far, here)
    assert (two[1] < one[1]).all()  # the flight home is counted
    assert one[2].shape == (cfg.n_blue, 3)
    for a, b in zip(one, fuel_facts(cfg, hidden)(far, far)):
        np.testing.assert_array_equal(a, b)  # never the hidden burn multiplier


def test_recovery_gate_delivers_and_ends_the_sortie():
    r = Rig()
    r.board()
    r.tick(recovered=np.array([True, False, False, False]))
    assert r.c.tally()["saved"] == 3 and r.c.exited[0] and not r.c.lost[0]


# --------------------------------------------------------------- tally, trace, HUD
def test_tally_has_exactly_the_scorers_fields_and_counts_exposure():
    r = Rig()
    r.lock[1] = 0.5
    r.tick(3, in_envelope=np.array([True, False, False, False]))
    r.alive[1] = False
    r.tick(4)
    t = r.c.tally()
    assert list(t) == ["saved", "goal", "available", "lost", "tracked_steps", "envelope_steps",
                       "flown_steps", "outcome"]
    assert t["flown_steps"].tolist() == [7, 4, 7, 7] and t["tracked_steps"].tolist() == [0, 4, 0, 0]
    assert t["envelope_steps"].tolist() == [3, 0, 0, 0]
    assert all(t[k].shape == (B,) for k in list(t)[3:])


def test_trace_and_frame_payload_are_json_and_end_with_the_tally():
    r = Rig()
    r.tick(5)
    assert len(r.c.trace) == B
    r.board()
    r.home()
    t = r.c.finish()
    r.c.finish()
    recs = json.loads(json.dumps(r.c.trace, allow_nan=False))
    assert [x["kind"] for x in recs].count("final") == 1
    assert recs[-1]["tally"]["saved"] == t["saved"] == 3
    c = next(x for x in recs if x.get("choice") == "COMMIT")
    assert {"t", "aircraft", "phase", "group", "facts", "lead", "requested"} <= set(c)
    with pytest.raises(RuntimeError):
        r.tick()
    # the viewer's frame payload carries the same decision block
    r = Rig()
    r.board()
    geo = SimpleNamespace(to_wgs84=lambda x, y: (x * 0, y * 0))
    p = json.loads(json.dumps(r.c.to_frame_payload(geo), allow_nan=False))
    assert p["total_rescued"] == 0 and p["decision"]["people"]["aboard"] == 3
    assert p["decision"]["choice"][0] in d.CHOICES


def test_deadline_aborts_the_team():
    r = Rig(card=replace(RESCUE_CARD, deadline_s=20.0))
    r.tick(12)
    assert r.c.leaving.all() and r.c.justified.all()


def test_simulation_never_imports_the_mission_package():
    root = Path(__file__).parents[1]
    for package in ("env", "rl", "data"):
        paths = list((root / "naigos" / package).rglob("*.py"))
        assert paths, package
        for path in paths:
            parents = ".".join(path.relative_to(root).parts[:-1]).split(".")
            for node in ast.walk(ast.parse(path.read_text())):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
                if isinstance(node, ast.ImportFrom):
                    base = parents[:len(parents) - node.level + 1] if node.level else []
                    base = ".".join(base + ([node.module] if node.module else []))
                    names = [base] + [f"{base}.{a.name}" for a in node.names]
                assert not any(n == "naigos.mission" or n.startswith("naigos.mission.") for n in names), path


def test_a_missed_pass_flies_out_before_turning_back():
    r = Rig()
    r.verify(0, pose_signal="NONE")
    r.pos[0, 0] += 900.0  # passed it, nose pointing away
    assert abs(r.steer()[0, 0]) < 0.05  # straight on
    r.pos[0, 0] += 2_000.0
    assert abs(r.steer()[0, 0]) < 0.05
    r.pos[0, 0] += 1_000.0
    assert abs(r.steer()[0, 0]) > 0.5  # far enough: back to it
    r.psi[0] = np.pi
    assert abs(r.steer()[0, 0]) < 0.05
