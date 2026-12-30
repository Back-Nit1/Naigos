# CLAUDE.md — Guidance for Claude & Future Agents in Naigos

Read **`AGENTS.md`** first before editing, committing, or merging anything in this
repository. Multiple agents share this working tree.

## Critical Repo Rules (from `AGENTS.md`)

- Run `git status` and `git log --oneline -5` before making changes.
- Stage **exact paths** only — never `git add -A`, `git add .`, or `git commit -a`.
- Never run `git reset --hard`, `git checkout -- .`, `git restore .`, `git clean`,
  a bare `git stash`, or a force push.
- Do not push `main` unless the user explicitly asks.
- **No vision libraries in Modal images:** OpenCV and MediaPipe were intentionally
  removed from `naigos/rl/modal_train.py` and `naigos/rl/modal_pipeline.py`
  (see `docs/decisions/0001-no-vision-in-modal-images.md`). Do not put them back.
  `naigos/vision/` still runs locally with `uv pip install -e '.[vision]'`.
- Respect the file ownership table in `AGENTS.md` and ask the user before editing
  files owned by another active branch/agent.

## Live Viewer & CSAR Design (`design.md`)

Read **`design.md`** before touching `naigos/demo/live.py`,
`naigos/demo/assets/cesium.html`, or `naigos/vision/camera.py`.

Key facts and invariants:

- **Performance baseline:** Core JAX sim is ~1.8 ms/step; CSAR vision adds ~8 ms/step
  (~9.8 ms total vs 200 ms budget at `10×`); terrain load is ~0.1 s. Do not split
  terrain loading or the HTTP server into separate processes or replace CesiumJS
  unless new profiling shows an actual bottleneck (if heavier vision is added later,
  isolate vision into an async worker process, not terrain loading).
- **Live smoothness (`cesium.html`):** Live mode uses render-frame interpolation
  (`liveAim` / `liveEval` + `preRender` chase camera) with a 1-frame-interval lag
  rather than extrapolation, snapping on `retasked`/respawn. Trails, LOS rays, and
  drop lines use `ArcType.NONE`, and lock/LOS colors/materials are cached. Do not
  overwrite `c.position = pos` directly in live mode.
- **Worker crash & stall resilience (`live.py`):** `Simulation.run()` catches
  exceptions, logs them, and streams `sim_error` to the page (red banner). `_stream()`
  flushes on `t` or `sim_error` changes with 5 s keep-alives. Catch-up after a stall
  is capped at `MAX_CATCHUP_S = 0.5` s.
- **NumPy 2 safety (`naigos/vision/camera.py`):** Keep the terrain backdrop hash in
  `int64` (`seed * 83492791` overflows `int32` for `seed >= 26`, i.e., plane 1+).

## Running & Testing Locally

```bash
# Run Tehran live viewer with CSAR (opens browser; pass --port 8766 if 8765 is busy)
./scripts/run_tehran_live.sh

# Key regression tests for the live viewer and vision stack
.venv/bin/python -m pytest \
  tests/test_live_resilience.py \
  tests/test_live_counters.py \
  tests/test_vision_csar.py \
  tests/test_visual_fidelity.py -q
```

## Daytona (CPU only)

Modal is designated for GPU work; Daytona takes CPU fan-out. Read
`docs/DAYTONA.md` before touching `scripts/daytona_sweep.py` or launching
sandboxes. Runs spend the user's Daytona credits: keep the `--max-usd` cap, run
`cleanup` after an interrupted run, and never print `DAYTONA_API_KEY`.
