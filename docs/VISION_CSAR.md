# Downward Vision & CSAR Mission Pipeline (OpenCV + MediaPipe)

Status: implemented, wired into the live CesiumJS viewer behind `--mission csar`,
and verified by 23 offline tests in `tests/test_vision_csar.py`. No RL policy has
been retrained on vision inputs; the vision pipeline runs as an isolated outer-loop
mission controller and HUD readout layer over the existing 3-axis flight-control
environment.

## Branch & Commit History

All work from this session was committed directly on **`main`** (ahead of
`origin/main` at `f5375cb`; not pushed, and no separate feature branch was
created):

| commit | branch | summary | files |
| --- | --- | --- | --- |
| `e5dd488` | `main` | `build(vision): add optional opencv-python and mediapipe extra` | `pyproject.toml` (+3) |
| `50b8f56` | `main` | `feat(vision): add OpenCV + MediaPipe downward camera, detector, and CSAR controller` | `naigos/vision/__init__.py`, `camera.py`, `detector.py`, `csar.py` (+1,702) |
| `c1cd836` | `main` | `test(vision): add 23 offline tests for OpenCV + MediaPipe CSAR pipeline` | `tests/test_vision_csar.py` (+401) |
| `95a76e3` | `main` | `feat(demo): wire CSAR downward vision readout and stranded-personnel sprites into live Cesium viewer` | `naigos/demo/live.py`, `naigos/demo/assets/cesium.html` (+328 / -17) |

## Architectural Boundary & Invariants

- **Purely evasive 3-axis action space (`tests/test_invariant.py`)**: Blue still
  emits only `(bank_cmd, gamma_cmd, throttle_cmd)` in `[-1, 1]^3`. Pickups and
  extractions happen by flying into the pickup cylinder and dwelling, never via
  a fourth action axis or offensive capability.
- **Simulation isolation (`tests/test_demo_isolation.py`, `tests/test_vision_csar.py`)**:
  `naigos/env/`, `naigos/rl/`, and `naigos/data/` never import `naigos.vision`,
  `cv2`, or `mediapipe`. All vision code lives in the isolated package
  `naigos/vision/` and is only imported by `naigos/demo/live.py` when
  `--mission csar` is explicitly passed.
- **Lazy imports & optional extra**: `cv2` and `mediapipe` are imported inside
  call boundaries and declared under `[project.optional-dependencies].vision` in
  `pyproject.toml` (excluded from `all`, matching `[planner]`).
- **Offline & honest MediaPipe backend**: Compatible with `mediapipe==1.2.3`
  (Tasks API: `mp.Image`, `mp.tasks.vision.PoseLandmarker`; never imports
  removed `mp.solutions` and never downloads model weights at runtime). If a
  local `.task` bundle is supplied via `--pose-model`, it runs
  `PoseLandmarker` and reports `pose_backend: "mediapipe_tasks"`. Otherwise, it
  still constructs a real `mp.Image` and runs a deterministic OpenCV
  silhouette/arm-raise classifier, explicitly reporting
  `pose_backend: "cv_silhouette_fallback"`.

## Installation & Usage

Installed in `.venv`: `opencv-python==5.1.0.95` (`opencv-contrib-python==5.1.0.95`)
and `mediapipe==1.2.3`.

```bash
# Install the optional vision extra
uv pip install -e '.[vision]'

# Launch the live 3D CesiumJS viewer with CSAR downward vision & rescue sprites
uv run python -m naigos.demo.live --aoi tehran_basin \
  --checkpoint checkpoints/theatre_1000 --mission csar --open

# Optional: supply a local MediaPipe PoseLandmarker .task bundle
uv run python -m naigos.demo.live --aoi tehran_basin \
  --checkpoint checkpoints/theatre_1000 --mission csar \
  --pose-model /path/to/pose_landmarker_lite.task --open
```

## Module Overview

### `naigos/vision/camera.py` — Synthetic Downward-Facing EO Camera
- `CameraConfig(width=160, height=160, fov_deg=70.0, max_range_m=6000.0)`
- `DownwardCamera.render(...)` renders a nadir BGR `uint8` frame from ENU-locked
  procedural terrain tones, projecting active `StrandedGroup` sites into the
  aircraft's body frame (top = forward, left = port, right = starboard) using
  heading `psi`, bank `phi`, and `alt_agl`.
- Draws fluorescent-orange VS-17 distress panels (`BGR = (0, 95, 255)`),
  stranded-soldier figures in standard SAR `"Y"` / `"N"` / waving poses when
  within verification range, periodic white-yellow strobe pulses, optional LZ
  rock clutter, and bank-proportional motion blur.

### `naigos/vision/detector.py` — OpenCV + MediaPipe Perception Pipeline
- `VisionPipeline.analyze(frame_bgr, alt_agl, phi=0.0, *, encode_preview=False)`
  returns a `VisionDetection`:
  - **OpenCV HSV orange panel detector**: `cv2.cvtColor(BGR2HSV)`, `cv2.inRange`,
    `cv2.morphologyEx`, `cv2.findContours` → centroid, pixel area, confidence,
    bounding box, body-frame ground offset, and direction label (`"to my left"`,
    `"to my right"`, `"ahead"`, `"directly below"`, etc.).
  - **OpenCV quality & LZ checks**: `cv2.Laplacian` variance motion-blur gate
    (`is_blurry`), `cv2.Canny` edge-density Landing Zone clearance check
    (`lz_clear`), and specular bright-spot strobe detector (`strobe_detected`).
  - **MediaPipe pose verification**: wraps the survivor ROI in
    `mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)` and classifies
    SAR signals (`"Y_READY"`, `"WAVING_URGENT"`, `"N_ABORT"`,
    `"PERSON_DETECTED"`).
  - **Cockpit readout & preview**: generates natural-language lines (e.g.,
    `"Possible orange distress marker to my left (~420 m) — recommend circle-back"`)
    and an optional base64-encoded annotated JPEG with bounding box and
    crosshair overlay for the HUD.

### `naigos/vision/csar.py` — CSAR Mission Controller & Mission Catalog
- `CSARMissionController` manages `StrandedGroup` ground teams and per-plane
  `PlaneMissionState` across five phases:
  1. `SEARCH` — flies search lanes scanning the downward camera; on OpenCV
     orange-marker detection, marks the group `spotted`, estimates its ENU
     position, and switches to `CIRCLE_BACK`.
  2. `CIRCLE_BACK` — commands a verification turn back over the estimated
     marker for a second look.
  3. `VERIFY` — confirms SAR personnel signal + `lz_clear` on a level pass,
     then transitions to `PICKUP_DOCK` (`group.state = "boarding"`).
  4. `PICKUP_DOCK` — slows throttle to loiter inside the pickup cylinder
     (`<= 1,200 m` horizontal, `<= 900 m` AGL) while accumulating
     `boarding_s` until `boarding_required_s` (default `6.0 s`), then marks
     the group `extracted` and loads passengers aboard.
  5. `EXFIL` — accelerates at high throttle toward the extraction boundary,
     unloads rescued personnel, and returns to `SEARCH` (respawning new groups
     once all are extracted so a live session never empties).
- `steer_actions(...)` blends mission guidance with the RL policy's 3-axis
  `base_actions` and **yields control back to the evasive RL policy whenever
  `max_lock > 0.35`** so planes prioritize dodging mobile radars and interceptor
  drones.

### Live CesiumJS Viewer (`naigos/demo/live.py` & `naigos/demo/assets/cesium.html`)
- `Simulation` accepts an opt-in `vision_mission` controller, runs
  `steer_actions` before `env.step` and `vision_mission.step` after, and
  publishes `frame["vision_mission"]` over `/stream` (omitted when
  `--mission none`).
- `cesium.html` renders:
  - **Stranded-personnel sprites**: offline SVG Cesium `Billboard` entities
    showing soldier silhouettes in SAR `"Y"` stance beside an orange VS-17
    panel, updating live across `hidden`, `spotted`, `verifying`, `boarding`
    (green highlight + `BOARDING XX%` progress label), and `extracted`.
  - **Downward Vision & CSAR Mission HUD panel** (`#visionpanel`): displays
    rescued count, active groups, per-plane phase pill, `+N ABOARD` passenger
    badge, natural-language OpenCV/MediaPipe cockpit readout, and a live
    miniature annotated downward-camera preview.

## Researched Non-Offensive Air Force Mission Catalog

Stored as `MISSION_CATALOG` in `naigos/vision/csar.py`:

| key | mission | primary OpenCV + MediaPipe cues | Naigos execution fit |
| --- | --- | --- | --- |
| `csar` | Combat Search & Rescue / Personnel Recovery | HSV orange VS-17 panel, strobe flash, Canny LZ clearance, MediaPipe SAR pose (`Y`/`N`/waving) | `SEARCH -> CIRCLE_BACK -> VERIFY -> PICKUP_DOCK -> EXFIL` |
| `isr` | ISR / Area & Damage Assessment | Laplacian blur gate, structural change / contour clustering | `survey_corridor` + circle-back when blurry |
| `medevac_airdrop` | MEDEVAC & Precision Airdrop (CARP) | VS-17 ground code shapes (`V`/`X`/inverted-L), LZ/DZ clearance, MediaPipe team clearance | `multi_leg` tight geometric release/pickup gate |
| `comms_relay` | Airborne Comms Relay (BACN-style) | Valley LOS check, optical-flow crosswind drift | `time_on_station` + `ResourceWorldConfig` |
| `maritime_sar` | Maritime / Coastal SAR | HSV sea-dye & orange life-raft anomaly, flare/strobe tracker, survivor count | Expanding-square / creeping-line `multi_leg` |
| `disaster_survey` | Humanitarian / Disaster Response Survey | Flood/hazard segmentation, rooftop MediaPipe survivor count, safe-clearing finder | `survey_corridor` + `UrbanPhysicsConfig` |

## Verification

```bash
.venv/bin/pytest tests/test_vision_csar.py tests/test_invariant.py \
  tests/test_imagery_layers.py tests/test_visual_renderer.py \
  tests/test_live_counters.py -q
```

Result: **115 passed** (30.65 s), including all 23 tests in
`tests/test_vision_csar.py`.

Note: `tests/test_demo_isolation.py::test_the_terrain_the_viewer_draws_is_read_not_written`
has a pre-existing failure from commit `7905172` (`build_terrain_grid` calls
jitted `_ground_m(` instead of literal `sample_height(`); all other isolation
checks pass.
