# Rescue under the mission decision layer

`naigos/mission/rescue.py` runs the rescue phases under the rules in
`naigos/env/decision.py`. It subclasses `CSARMissionController`, keeps its camera and
guidance laws, and replaces its phase machine. It is a host-side controller: blue stays
unarmed, actions are exactly `(B, 3)` in `[-1, 1]`, and nothing in `naigos/env`,
`naigos/rl` or `naigos/data` imports it.

It is **not active in the viewer** until the patch below is applied. All numbers are
simulation assumptions.

## Mapping

| decision layer | rescue |
|---|---|
| report | a sharp VERIFY or PICKUP_DOCK look with a good pose and a clear landing zone; its confidence and age. No such look, no report |
| at_commit | the contact has a report and the aircraft is inside `commit_radius_m` of its own estimate (same hysteresis as `DecisionEnv`) |
| COMMIT | the only way into PICKUP_DOCK, and needed every tick boarding advances |
| refused COMMIT | counted per aircraft, recorded, and becomes HOLD |
| HOLD | circle centred so that all of it is outside the commit radius |
| REROUTE | waypoint displaced from the strongest displayed track; none if no bearing is supplied |
| DIVERT, ABORT, REPORT_UNABLE | release the contact and fly out; people aboard are delivered if it gets there |
| HAND_OFF | one step: lead role, and the contact if the successor is free and comms are up |

Safety aborts are per aircraft, latched and unseen by the decider. `Facts`,
`rule_decide`, `enforce`, `safety_abort`, `checks_pass`, `blocked`, `abort_justified`
and `classify` are called, not copied.

Additions the code needed:

- **An outbound carrier ignores HOLD.** Otherwise closed weather makes it circle with
  people aboard and then abort to where it was already going.
- **Contacts are given up** after 180 s unseen, 600 s in total, or a wave-off, and the
  site is not rejoined. The parent filtered false alarms with hidden truth instead.
- **Missed-pass extension.** In the real flight model the parent's CIRCLE_BACK turns
  hardest onto a marker inside its own turning circle and then orbits it banked about
  60 degrees with the camera blurred, forever. The aircraft now flies out 3.5 km and
  returns level. Without this no contact was ever verified in the closed loop.
- `RESCUE_CARD` uses a 4.5 km commit radius and 1.5 km hold radius. The default card's
  15 km cannot work with a camera that confirms within 1.4 km.

## Facts for several groups

The gates in `decision.py` are scalars for one objective. Here one `Facts` is built
**per aircraft**, about its own contact, and the functions are vmapped over them; only
the aircraft's own row of its own answer is used.

| shared by the team | per contact |
|---|---|
| active, finished, lead, deadline, support, weather, comms, **approval** | report age and confidence, at_commit, hold clock |

So one group's report cannot clear another, and one expired hold aborts one aircraft.
Approval is mission-wide (`Scenario.approval_step`); per-group approval is not
modelled. The hold clock is cumulative per aircraft for the mission. A contact is one
aircraft's: estimates within 3 km of another contact or a closed site are not taken, so
two groups closer than that are served one after the other.

Fuel: pass `fuel=fuel_facts(cfg, state)` to `step`. It uses `resource.fuel_to_go` with
the onboard burn estimate, and the primary margin includes the flight to the exit. When
endurance is off it returns None; margins are then infinite, so fuel can neither abort
nor refuse, the trace shows `null`, and `fuel_model` says it is disabled.

## People and scoring

- `available` and `goal` are fixed at construction. Build a new controller per mission.
  Groups never respawn.
- `saved` is people delivered: carried across the exit line by a live aircraft, or
  recovered at a gate. Boarding is not saving. People aboard when a carrier is lost are
  lost, not returned to the ground. People aboard at `finish()` are not saved.
- **One lost aircraft, for any cause, zeroes the whole team's score.** `lost` is `(B,)`,
  latched and one-way. No code here clears it. `note_step` sees a loss before a
  respawn; a retask with no `note_step` counts as a loss; a lost or retasked airframe is
  never guided, observed or counted again. A loss after a safe exit latches too.
- `outcome` comes from `classify` when a sortie ends. PRIMARY means it delivered
  somebody and was then flying, or left for a justified reason. Crossing the env's own
  objective is UNAUTHORIZED and forfeits people aboard.
- `tally()` / `finish()` return a dict with exactly the `MissionTally` fields. No score
  is computed here: `trace_score(MissionTally(**c.finish()))`.

`trace` is JSON-able: one record per change of choice or refusal per aircraft (time,
aircraft, phase, group, requested and applied choice, lead, facts), events (`lead`,
`lost`, `boarded`, `delivered`, `exited`, `env_ended`, `contact_dropped`) and one `final`
record with the tally, people, guidance and tasking. `phase` is the phase in which the
choice was made.

## Guidance weight

The parent blends up to 95% hand-written guidance over the policy, tapering from lock
0.15 and zero above 0.35. That is preserved and tested in search, dock, hold, reroute
and departure. `guidance_report()` gives the mean and max weight; it is measured from
the blend itself. **A guided run is not policy performance.** The CBF filter runs after
this and is not included.

With the default limits REROUTE begins at lock 0.48, where guidance is already zero, so
it changes the record but not the flight. Only a card with
`risk_limit * reroute_lock_frac < 0.35` makes it steer.

## Hidden-truth leaks in the parent

| where | leak | disposition |
|---|---|---|
| `_search_target` | flies at hidden `g.pos_enu` | overridden: `SearchPlanner` |
| `steer_actions` PICKUP_DOCK | steers to `g.pos_enu` before the estimate | closed: groups are unreadable while steering |
| `steer_actions` CIRCLE_BACK, VERIFY | falls back to `g.pos_enu` | closed, same |
| `step` SEARCH | a detection is kept only within 5 km of a real group | replaced: every detection is a contact |
| `step` SEARCH | group chosen by true distance, and its state gates the phase | label for HUD and trace only (`_label`); nothing reads it back |
| `step` CIRCLE_BACK, VERIFY | estimate refined only if within 3.0 / 2.5 km of truth | replaced: within 3 km of the current estimate |
| `step` CIRCLE_BACK | target falls back to `g.pos_enu` | removed |
| `step` PICKUP_DOCK | boarding range from true position | kept: boarding physics (`_board`) |
| boarding outcome | completion starts EXFIL and marks the site resolved, at the estimate | kept: the crew knows who boarded |
| `step` all phases | ends a contact when the group is `extracted` | removed |
| `step` end | respawns groups | removed |
| patrol index | derived from the group count | unused |
| camera | renders true positions | kept: it is the sensor |
| `to_frame_payload` | sends hidden positions to the browser | **remains**; display only, label it as truth |
| viewer `max_lock` | max over all threats, not only displayed ones | **remains**; the actor already observes this number (`obs.ego`). Facts use displayed tracks |

Planner independence from truth is the planner's own contract.

## Patch for `naigos/demo/live.py`

Against f44f06c. It applied with `git apply --check` there and was run as a separate copy
in a real `Simulation` (stub policy, camera seed pinned to 0), with and without threats.
`naigos/mission/search.py` must be present.

```diff
--- a/naigos/demo/live.py
+++ b/naigos/demo/live.py
@@ -582,9 +582,32 @@
         feasible = jnp.ones((self.env.cfg.n_blue,), dtype=bool)
         if self._afilter is not None:
             action, feasible = self._afilter(state, obs, action)
+        scored = getattr(self.vision_mission, "scored", False)
+        objective = state.objective
+        if scored:  # the env's own objective is not part of a rescue and must not end a sortie
+            state = state._replace(objective=jnp.full_like(objective, 1e9))
         state2, obs2, terms, done, info = self.env.step(state, action)
+        if scored:
+            gap = jnp.linalg.norm((objective - state2.air.pos)[:, :2], axis=-1)
+            state2 = state2._replace(objective=objective, prev_dist=gap)
+            obs2 = self.env.observe(state2)
         return state2, obs2, terms, done, info, feasible
 
+    def _note_mission(self, state, obs, terms):
+        """Before any respawn: what each aircraft's own display and the env resolved."""
+        from ..env.decision_env import LOCK_FEATURE
+
+        cfg, (threats, mask, resource) = self.env.cfg, jax.device_get(
+            (obs.threats, obs.threat_mask, state.resource))
+        lock = np.where(mask, threats[..., LOCK_FEATURE], 0.0)
+        top = threats[np.arange(cfg.n_blue), lock.argmax(axis=1)]
+        self.vision_mission.note_step(
+            alive=np.asarray(state.alive), lock=lock.max(axis=1),
+            tracked=np.asarray(terms.lock_level) >= cfg.detection.lock_threshold,
+            in_envelope=np.asarray(terms.envelope_dwell) > 0,
+            recovered=resource.diverted,
+            track_bearing=np.where(lock.max(axis=1) > 0, np.arctan2(top[:, 1], top[:, 0]), np.nan))
+
     def _raw_recurrent_step(self, state, obs, memory, key):
         k_pol, k_next = jax.random.split(key)
         action, memory = self.policy(obs, k_pol, memory)
@@ -682,7 +705,11 @@
 
             # re-task anything that finished this tick
             done_mask = np.asarray(jax.device_get(info["agent_done"]))
-            if done_mask.any():
+            scored = getattr(self.vision_mission, "scored", False)
+            if scored and not self.vision_mission.done:
+                self._note_mission(state2, obs2, t)
+                self.vision_mission.on_retask(done_mask)
+            if done_mask.any() and not scored:  # nobody re-enters a scored mission
                 self.key, kr = jax.random.split(self.key)
                 self.state = self._respawn(self.state, kr, jnp.asarray(done_mask))
                 self.obs = self._observe(self.state)
@@ -693,7 +720,7 @@
                 if self.vision_mission is not None:
                     self.vision_mission.on_retask(done_mask)
 
-            if self.reroll_s > 0 and self.sim_t >= self._next_reroll:
+            if self.reroll_s > 0 and not scored and self.sim_t >= self._next_reroll:
                 self.key, kt = jax.random.split(self.key)
                 self.state = self._reroll(self.state, kt)
                 self.obs = self._observe(self.state)
@@ -706,7 +733,10 @@
 
             # Measured, not scheduled: read after the step's work, before the
             # sleep toward the requested pace. Nothing reads it back.
-            if self.vision_mission is not None:
+            if scored and self.vision_mission.done:
+                self.vision_mission.finish()  # idempotent; the trace's last record is the tally
+                self._vision_payload = self.vision_mission.to_frame_payload(self.georef)
+            elif self.vision_mission is not None:
                 st_v = jax.device_get(self.state)
                 pos_v = np.asarray(st_v.air.pos)
                 g_v = np.asarray(
@@ -1752,10 +1782,16 @@
     env = NaigosEnv(cfg, hmap=hmap)
     vision_mission = None
     if a.mission == "csar" and not a.replay:
-        from ..vision.csar import CSARMissionController
+        from ..mission.rescue import RescueMissionController
+        from ..mission.search import SearchPlanner
 
-        vision_mission = CSARMissionController(
-            bounds=(0.0, cfg.terrain.extent_x, 0.0, cfg.terrain.extent_y),
+        if cfg.resource.enabled:
+            # recovery gates would end any sortie that crosses one; see DecisionEnv.step
+            raise SystemExit("--mission csar does not support the endurance model yet")
+        bounds = (0.0, cfg.terrain.extent_x, 0.0, cfg.terrain.extent_y)
+        vision_mission = RescueMissionController(
+            bounds=bounds,
+            planner=SearchPlanner(bounds, cfg.n_blue),
             hmap=np.asarray(hmap),
             terrain_cfg=cfg.terrain,
             n_planes=cfg.n_blue,
```

Also needed: the int32 fix in `naigos/vision/camera.py` (per-plane seed is
`seed + 31*i`, so plane 1 overflows even at seed 0 under NumPy 2). The trace is in
`sim.vision_mission.trace`; writing it to disk is left to the viewer's owner.

HUD fields, under `frame["vision_mission"]["decision"]`:

| field | type |
|---|---|
| `lead` | int |
| `choice`, `outcome` | B strings from `CHOICES` / `OUTCOMES` |
| `safety_abort`, `leaving`, `lost` | B bools |
| `refused_commits`, `guidance_weight` | B numbers, weight applied this tick |
| `people` | `{available, delivered, aboard, lost, on_ground}` |
| `goal`, `elapsed_s`, `deadline_s`, `done` | scalars |
| `fuel_model` | string, shown as is |
| `guidance` | `{mean, max, aircraft_steps, note}`; show the note |

The existing `total_rescued` fields now mean delivered.

## Limits and open decisions

- **Blind search does not scale.** The parent found groups by knowing where they were.
  With that removed, no threats and the default 190 km area, four aircraft found nothing
  in 2,400 s on a uniform prior. With a last-known position (8 km) they found, boarded
  and delivered everyone. The tasking needs to supply a prior.
- With the default threat field and a zero-action policy every aircraft was lost, in all
  runs tried. That is not a policy result: above lock 0.35 the policy flies alone and
  the stub does nothing. No trained policy was evaluated.
- The exit line is x <= 12% of the width, which overlaps where aircraft start. A departure
  near the start is an immediate exit. Exited aircraft stay in the env, still guided to
  the line, and can still be lost.
- Survivors that carried nobody are TIMEOUT when the mission ends early, which costs part
  of the score's quality term. Whether they should count as complete needs deciding.
- `done` does not end the mission when the goal is met, only when everyone is out or no
  people remain, so aircraft keep looking for more at risk.
- Endurance is supported by the controller but not by the viewer patch: recovery gates
  must be masked to leaving aircraft first, as in `DecisionEnv.step`.
- A hold point near the map edge is clipped inward and can fall inside the commit radius.
- Support, weather, approval and comms are scripted. With comms down a handed-off contact
  is dropped, but lead succession is still computed centrally.
- A low-confidence look holds until `hold_max_s` and then aborts that aircraft.
- An env reset or layout reroll mid-mission is not handled; the patch disables reroll.

## Verification

```bash
uv run pytest -q tests/test_rescue_mission.py tests/test_invariant.py tests/test_demo_isolation.py
```

62 tests, stub camera and planner. 45 deliberate mutations: 43 caught on the first
working run, 2 survived (a loss not overriding an earlier outcome; a gate recovery marking
a lost aircraft as exited). Both led to stronger tests and are now caught.
`test_the_terrain_the_viewer_draws_is_read_not_written` fails before and after this work.
