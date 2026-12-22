# Terrain-masking maneuver safety: findings

Answers the "Follow-up: terrain-masking maneuver safety" note in `AGENTS.md`.
Measured on 2026-12-08 against the working tree at `cc94f52` plus uncommitted
changes. These are statements about the simulator only, not about real aircraft.

No source files were changed. Reproduce with:

```bash
PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python docs/artifacts/terrain_pullout.py
```

## Summary

Neither the policy nor the terrain filter can see far enough ahead to guarantee
a recovery from rising ground, and the filter does not report when it cannot.

## What the code does

1. **The policy gets no terrain-ahead information.** The ego observation has
   current AGL and altitude, but no slope or look-ahead samples
   (`naigos/env/obs.py`, `_build_ego`; the optional extras in
   `flight_env.py::_append_ego_extras` add none).
2. **The filter looks about one grid cell ahead.** `_terrain_constraint` uses a
   central difference of plus or minus one cell (1500 m by default), which is
   about 5 s at 300 m/s. The urban variant samples along the track, but only for
   `dt + tau_gamma` (3 s by default).
3. **`feasible` ignores terrain.** It covers only the horizontal QP. The terrain
   bound is clipped to the actuator limit and applied separately, so an
   impossible climb is never reported (`naigos/rl/cbf.py`, `filter_action`).
4. **Pitch response has no lag or g-limit at default timing.** The substep is
   1 s and `tau_gamma` is 1 s, so `gamma` reaches the command in one substep.
   `n_max` limits bank only. By arithmetic, a full-dive to full-climb reversal
   at 300 m/s implies about 13 g. Simulated pull-outs are therefore optimistic.
5. **Climb capability is limited.** The steepest slope that can be out-climbed
   is about 0.36 at 100 to 180 m/s and 0.20 at 300 m/s.
6. **The new `low_agl_dive` reward term misses rising ground.** It uses vertical
   speed only (uncommitted, `flight_env.py`), so level flight into a ridge
   scores zero.
7. **Line of sight** is computed from the DEM with 96 samples per ray, so
   terrain does block detection in the simulator. The policy is not told in
   advance whether a given ridge would block it.

## Measurements

Setup: level start 300 m AGL, 6 km before a 1500 m ramp on a 1500 m grid, fixed
nominal command (hold level, or full descent), 2 substeps. Speeds 100, 180 and
300 m/s; slopes 0.1, 0.2, 0.35 and 0.6; decision intervals 0.5, 1, 2 and 4 s.
A loss is AGL below 30 m at the end of a decision step, as in the environment.

Without the filter all 96 runs were lost, as expected for a fixed command. With
the filter:

| Slope | Losses | | Speed (m/s) | Losses | | Interval (s) | Losses |
|---|---|---|---|---|---|---|---|
| 0.1 | 0/24 | | 100 | 8/32 | | 0.5 | 8/24 |
| 0.2 | 2/24 | | 180 | 10/32 | | 1 | 8/24 |
| 0.35 | 10/24 | | 300 | 18/32 | | 2 (default) | 8/24 |
| 0.6 | 24/24 | | | | | 4 | 12/24 |

At the default interval, minimum clearance with the filter ranged from 165 m
(slope 0.1) down to 150 m below ground (300 m/s, slope 0.6, full descent).

## Limits of this test

- It calls `airframe.step` and `cbf.filter_action` directly, with the threat and
  boundary barriers off. It does not run the trained policy or the full
  environment.
- Weather and urban paths were not measured.
- The end-of-step collision check missed no violation on these ramps. Sharp,
  narrow crests were not tested.

## Possible changes (not implemented)

In order of effort:

1. Make `low_agl_dive` use closure rate relative to the ground
   (`vz - speed * cos(gamma) * slope`).
2. Report terrain saturation as infeasible in the filter.
3. Have the filter sample terrain along the track over a horizon based on the
   time needed to climb.
4. Add a pitch g-limit to `airframe.step`.
5. Add terrain-ahead samples to the observation. This changes the observation
   size, so existing checkpoints would need retraining or conversion.
