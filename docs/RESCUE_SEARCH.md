# Rescue search

Code: `naigos/mission/search.py`. Tests and benchmark: `tests/test_rescue_search.py`
(`PYTHONPATH=. python tests/test_rescue_search.py 200` prints the table).

## What was wrong

In `naigos/vision/csar.py` (as of f44f06c):

- `_search_target` steers each plane to the true position of a hidden group.
- SEARCH turns a detection into the nearest true group, up to 5 km or 4 x altitude away.
- CIRCLE_BACK and VERIFY accept an estimate only if it is close to the true
  position, and steering falls back to the true position when there is no estimate.
- PICKUP_DOCK measures range to, and orbits, the true position.

So nothing was searched for, and time to find says nothing about the camera.
`csar.py` is not changed here; it becomes honest only when a caller uses the planner.

## What a search is here

`SearchPlanner` holds a probability grid: "an unresolved group is in this cell".
It is given the area, a prior, the planes' own state, detections and perceivable
threats. Its interface has no parameter for a group position.

- Prior: uniform, a grid, or `(x, y, radius)` (radius = 2 sigma; 5 % of the mass
  is spread over the whole area because the report may be wrong).
- No detection: each cell in view is multiplied by `1 - Pd`.
- One pass is one look. While a cell stays in view of a plane, or returns within
  15 `observe` calls, it counts only the best Pd of that pass.
- 5 % of every cell's mass is "cannot be seen from the air", so no number of looks
  takes a cell to zero. A sighting raises only the visible part, so misses can
  undo a false marker. A cell gains at most 10^4 from sightings.
- A frame with a sighting clears no ground: the detector reports only its largest blob.
- `mark_resolved` removes a disc and the halo of its sighting. The rest stays.
  Call it for a recovered group and for a marker that was checked and rejected.
- Target: visible probability gained, including part of what is swept on the way
  (never more per swath than the end point, so sightings are not flown past), per
  distance of a turn-then-straight path. Points inside a turning circle or already
  under the camera are excluded. Planes avoid each other's targets. Cells with
  risk >= 0.5 are excluded and paths through risk are discounted. Goals persist
  until spent, unreachable or beaten by half again.

Distance stands in for time (constant speed). The turn radius is 1500 m by default,
about 120 m/s at 45 degrees; pass `turn_radius_m` for a faster plane.

## From OpenCV output to evidence

1. Colour: `detector.py` keeps the largest blob in the orange HSV range.
2. Position: blob centroid, inverse pinhole with bank, flat ground at `alt_agl`,
   gives `est_ground_offset_m` (forward, left). The caller rotates it by heading
   and adds the plane position to get `est_x, est_y`.
3. Strobe and pose: they add 0.08 and 0.15 to confidence. Pose also gates
   verification later; it is not evidence of location.
4. Confidence: 0.55 x area + 0.30 x sharpness + bonus. It is a score, not a probability.
5. Likelihood: ratio = `1 + confidence * g * footprint area / (2 pi sigma^2 P_false)`,
   `g` a Gaussian about the estimate, `sigma` = 60 m + 5 % of altitude + 100 m per
   radian of bank, plus cell size. `P_false` = 0.001 per look (assumed).
   Confidence weights the ratio; it has not been calibrated.

`marker_found == False` becomes `None`, which is evidence of absence at the Pd for
that altitude, bank and image position. A blurry frame is still a look, with low Pd.

## Pd

ASSUMED (used by the planner and by the benchmark truth): 0.9 x 1/(1+(h/4500)^4)
x blur (1 up to 0.18 rad of bank, 0.3 from 0.53 rad) x (1 - 0.2 r^2) off centre.

MEASURED from the actual `camera.py` + `detector.py`, seed=0, 60 frames per entry,
marker uniform over the frame, a hit being within 500 m of the truth:

| altitude m | 0 rad | 0.15 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| 300 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |
| 900 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.93 |
| 1200 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.85 |
| 2000 | 1.00 | 1.00 | 1.00 | 0.67 | 0.33 | 0.20 |
| 3000 | 1.00 | 1.00 | 1.00 | 0.57 | 0.38 | 0.38 |
| 4000 | 1.00 | 1.00 | 0.90 | 0.57 | 0.25 | 0.25 |
| 5000 | 0.85 | 0.65 | 0.60 | 0.27 | 0.20 | 0.05 |
| 5900 | 0.03 | 0.08 | 0.02 | 0.10 | 0.00 | 0.00 |

At 5000 m and above part of the loss is the 6 km range limit. Every frame banked 0.5
rad or more was flagged blurry. Median position error 1 to 28 m, up to about 120 m in
frame corners at high bank. No false marker in 2400 frames without one: the backdrop
contains nothing orange. The camera draws the marker the detector looks for, at
least 5 pixels wide at any height, so none of this transfers to real imagery.
The assumed Pd is deliberately worse at low altitude.

## Benchmark

200 paired seeds, 4 point-mass planes at 120 m/s and 45 degrees maximum bank, 3
groups, dt 2 s, deadline 1800 s (wrong report: 3600 s), all from the west edge.
"First find" is the first camera detection of a real group.

| scenario | search | median s | p90 s | any found | groups found | mean first find minus belief, s (se) |
|---|---|---|---|---|---|---|
| uniform 30 km, 900 m | belief | 280 | 852 | 1.00 | 0.81 | |
| | lawnmower | 426 | 1298 | 0.97 | 0.74 | +165 (40) |
| | random | 340 | 1246 | 0.94 | 0.68 | +119 (40) |
| | oracle (cheats) | 62 | 138 | 1.00 | 0.95 | -296 (22) |
| uniform 30 km, 2000 m | belief | 126 | 380 | 1.00 | 0.93 | |
| | lawnmower | 174 | 466 | 1.00 | 0.93 | +52 (18) |
| | random | 192 | 588 | 1.00 | 0.87 | +90 (21) |
| | oracle | 58 | 130 | 1.00 | 0.95 | -92 (11) |
| 900 m, true Pd halved | belief | 590 | 1680 | 0.92 | 0.55 | |
| | lawnmower | 744 | not found | 0.81 | 0.41 | +127 (59) |
| | random | 620 | not found | 0.84 | 0.46 | +59 (58), not significant |
| | oracle | 92 | 220 | 0.91 | 0.77 | -492 (52) |
| good report, 60 km, r 10 km | belief | 306 | 544 | 1.00 | 0.91 | |
| | lawnmower, report box first | 382 | 818 | 0.99 | 0.82 | +117 (21) |
| | random | 1108 | not found | 0.70 | 0.34 | +756 (43) |
| | oracle | 234 | 306 | 1.00 | 0.94 | -115 (9) |
| wrong report, 60 km, r 10 km | belief | 1558 | not found | 0.75 | 0.37 | |
| | lawnmower, report box first | 1622 | not found | 0.74 | 0.39 | not run |
| | random | 1506 | not found | 0.79 | 0.42 | not run |
| | oracle | 128 | 274 | 1.00 | 0.95 | not run |

Three 4 km threats (150 seeds, 1000-1149, which were also used for tuning, so
optimistic): mean first find belief 320 s, lawnmower 400, random 462; plane-seconds
inside a threat 46, 779 and 1425. The baselines do not avoid threats.

When the report is wrong, belief search is no better than a lawnmower and random is
slightly ahead. The 5 % tail in the prior makes the planner search the wrong place first.

Before ground swept on the way was counted (commit 5968351), belief search did
not beat the lawnmower or random waypoints on the uniform 900 m map. The weight
(3 swaths) was chosen on seeds 1000-1149, not those in the table. The first-version
results on the table's seeds had been seen, and prompted the change.

Limits: the truth uses the planner's own Pd shape (or half of it); frames of one
pass share one random draw; flat ground; no wind, terrain, losses, or changing
threats; recovery is instant; threats are known from the start; only belief search
pays for flying to false markers; the oracle spreads its planes badly.

Speed (Apple M4 Pro, load about 15, observe + targets, four planes, 500 m cells):
median 0.7 ms at 30 km, 1.0 ms at 60 km, 1.5 ms at 100 km; with banking, detections
and four threats at 100 km 2.9 ms (p95 4.8 ms). Under a load of about 90 the worst
case, before its last speed-up, was 7.9 ms.

## What OpenCV can and cannot infer today

It sees only the image drawn by `camera.py`: a procedural texture, an orange square, a
figure, a strobe and rocks, with noise and bank blur. It can report blob position,
area, sharpness, strobe, arm shape and edge density.

It does not see the Cesium scene, DEM relief or slope, buildings, occlusion, roads,
vehicles, threats, weather or other people. It cannot say whether a landing zone is
flat, or whether a marker is genuine. `alt_agl` and bank come from the simulator.

## Putting the real environment into the camera, in order

1. Ray-march the DEM per pixel instead of `h / ray_d`, so relief moves and hides things.
   Change the position estimate and planner footprint to use the same DEM.
2. Colour the ground from real land cover or imagery tiles instead of sine waves,
   with sun angle and shadow.
3. Add buildings from the obstacle layers (footprint and height), with occlusion.
4. Draw markers at true ground size through the projection, with no minimum pixel
   size, random colour fading, partial cover and random orientation.
5. Add decoys: orange roofs, tarpaulins, vehicles, barriers, tents, and people who
   are not the group. Measure false alarms per frame for each ground type.
6. Let Pd and P_false be measured from that renderer, split by altitude, bank and
   land cover, and replace the assumed model. Check confidence calibration.
7. Hold out whole areas and decoy types, never only frames, for the reported numbers.

## Using real aerial imagery later

1. Choose a source with a licence that allows it and add it to the source allowlist.
2. Split by place and flight before looking at anything: train, tune, and a test set
   opened once. Frames of one flight must not cross the split.
3. Label people and markers, and count negatives: false alarms per square km matter
   more than precision on frames that all contain a target.
4. Set thresholds on the tuning set only. Report Pd by ground sample distance, with
   intervals, and false alarms per square km.
5. Fit Pd, position error and P_false from the test results, then rerun the benchmark.
   Until then no Pd in this project is a statement about a real sensor.
