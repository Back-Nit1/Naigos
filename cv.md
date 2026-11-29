# Computer Vision in Naigos (`cv.md`)

Quick reference for the OpenCV + MediaPipe downward-vision and CSAR (Combat Search & Rescue) stack. Full technical details live in [docs/VISION_CSAR.md](docs/VISION_CSAR.md).

## What Exists
- **`naigos/vision/camera.py`** — `DownwardCamera` renders a nadir BGR frame per plane with ENU-locked terrain, hidden fluorescent-orange VS-17 distress markers, stranded soldier silhouettes (SAR `"Y"` / `"N"` / waving poses), signal strobes, optional LZ rock clutter, and bank-proportional motion blur.
- **`naigos/vision/detector.py`** — `VisionPipeline` runs:
  - **OpenCV**: HSV orange marker detection (contour-exact area & centroid), body-frame bearing readout (`"to my left"`, `"ahead"`, `"directly below"`), Laplacian motion-blur gate, Canny LZ clearance check, strobe detection, and ASCII-safe annotated JPEG preview.
  - **MediaPipe 1.2.3 Tasks API**: wraps survivor ROIs in `mp.Image` and runs `PoseLandmarker` when a local `.task` bundle is passed (`--pose-model`), or falls back transparently to a deterministic OpenCV silhouette arm-pose classifier (`cv_silhouette_fallback`).
- **`naigos/vision/csar.py`** — `CSARMissionController` runs `SEARCH -> CIRCLE_BACK -> VERIFY -> PICKUP_DOCK -> EXFIL -> SEARCH`, blends guidance strictly into the 3-axis flight controls `(bank, gamma, throttle)`, yields back to evasive RL flight when `max_lock > 0.35`, and resets cleanly on respawn (`on_retask`).
- **Live 3D Viewer** (`naigos/demo/live.py`, `naigos/demo/assets/cesium.html`) — `--mission csar` renders stranded-soldier + orange VS-17 sprites, `BOARDING XX%` progress, `+N ABOARD` badges, cockpit CV readouts, and a miniature live downward-camera preview.

## Install & Run
```bash
# Local install (optional extra in pyproject.toml)
uv pip install -e '.[vision]'

# Run live with CSAR vision & rescue sprites
uv run python -m naigos.demo.live --aoi tehran_basin \
  --checkpoint checkpoints/theatre_1000 --mission csar --open

# Run offline tests (vision + Modal readiness)
uv run pytest tests/test_vision_csar.py tests/test_modal_readiness.py -q
```

## Modal & Local Split
- `naigos/vision/` runs locally via `uv pip install -e '.[vision]'`.
- OpenCV and MediaPipe were removed from the Modal training/eval images (`naigos/rl/modal_train.py`, `naigos/rl/modal_pipeline.py`) because Modal jobs do not use camera input yet — see `docs/decisions/0001-no-vision-in-modal-images.md`.

## Still Open
- Stage a local `pose_landmarker_lite.task` file and pass `--pose-model` to switch from `cv_silhouette_fallback` to `mediapipe_tasks`.
- Optionally add a native pure-JAX `csar` family to `naigos/env/mission.py` to train RL policies directly on CSAR stages on Modal.
