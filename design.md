# Live Viewer & Real-Time Simulation Design Decisions (`design.md`)

Date: 2026-11-29  
Scope: `naigos/demo/live.py`, `naigos/demo/assets/cesium.html`, `naigos/vision/camera.py`, `tests/test_live_resilience.py`, `scripts/run_tehran_live.sh`.

This document records why the live 3D viewer stopped moving smoothly in real time, what was actually measured, the changes made, the tradeoffs accepted, and the architectural rewrites deliberately **not** done. Future agents modifying the live viewer, SSE stream, or CSAR vision loop should read this before proposing process splits, browser replacements, or client-loop rewrites.

---

## 1. Root Causes (Measured, Not Guessed)

When testing `naigos.demo.live` locally (especially with `--mission csar`), aircraft either froze completely or jumped abruptly instead of moving in live time. Two independent root causes explained the symptoms:

1. **Silent worker crash on step 1 in CSAR mode (`naigos/vision/camera.py`).**
   - Under NumPy 2.5, `DownwardCamera._terrain_backdrop` computed `((cx * 73856093) ^ (cy * 19349663) ^ (seed * 83492791)) & 0xFF` where `cx, cy` were `int32`.
   - `CSARMissionController` seeds plane `i` with `self.seed + i * 31`. For any `seed >= 26` (i.e., plane 1 onward), `seed * 83492791` exceeds `int32` max (`2,147,483,647`), raising `OverflowError`.
   - Because `Simulation.run` ran in a daemon thread with no exception handler, the worker died silently on step 1 while `ThreadingHTTPServer` stayed alive serving the last snapshot forever. The browser looked "live" while every plane was frozen.
   - CI stayed green because `tests/test_vision_csar.py` never rendered a plane with `seed >= 26`.

2. **No client-side interpolation in live mode (`naigos/demo/assets/cesium.html`).**
   - Replay mode already used Cesium `SampledPositionProperty` with linear interpolation, but live mode wrote `c.position = pos` directly inside `EventSource.onmessage`.
   - With `dt = 2.0 s`, `--speed 1` emits 1 snapshot every 2 wall seconds (each jumping ~2 s of flight, ~300–550 m); `--speed 10` emits 5 snapshots/sec while Cesium renders at 30 fps, so planes jumped once every ~6 frames and the chase camera stepped at the same 5 Hz cadence.

### Baseline Measurements (Apple M4 Pro, JAX 0.11.1 CPU, 6 aircraft, 14 threats)

| Component | Measured Cost | Budget / Context |
|---|---|---|
| Core JAX sim step (`--mission none`) | **1.8 ms/step** (559 steps/s) | 200 ms budget @ 10× (110× headroom) |
| JAX + OpenCV/MediaPipe CSAR step (`--mission csar`) | **9.8 ms/step** (102 steps/s) | 200 ms budget @ 10× (20× headroom) |
| `_publish()` snapshot construction | **0.78–0.82 ms/step** | Includes LOS rays & threat states |
| SSE `json.dumps(frame)` (56–59 KB, incl. 6 JPEG previews) | **0.27 ms/frame** | Minor even at 10× (5 Hz) |
| Terrain load (`env_from_theatre`, Tehran & Dubai) | **0.07–0.11 s** | One-time startup; `build_terrain_grid` is 0.05 s |
| 3D glTF assets served to browser (`naigos/demo/assets/models/`) | **10–32 KB each** | The 1.1 GB `models/qwen3-0.6b-base/` dir is never read by the live viewer |

**Takeaway:** Neither OpenCV/MediaPipe, repo size, SSE JSON serialization, nor Python terrain loading was bottlenecking live execution.

---

## 2. Decisions & Tradeoffs

### Decision A: Client-side interpolation (not extrapolation) in `cesium.html`
- **What changed:** Live aircraft now glide between the previously drawn state and the latest SSE sample via `CallbackPositionProperty` (`Cartesian3.lerp`), `CallbackProperty` (`Quaternion.slerp`), wrapped heading interpolation (`lerpDeg`), and a `preRender` chase-camera hook. Respawned/retasked or newly-alive aircraft snap immediately (`snap = true`) instead of gliding across the map. Trails terminate at the *drawn* aircraft position so the line never leads ahead of the model.
- **Tradeoff:** The rendered aircraft trails the newest simulation snapshot by **one frame interval** (0.2 s wall time at 10×, 2.0 s wall time at 1×). HUD numbers and combat events are not delayed.
- **Why interpolation over extrapolation:** Every drawn position lies on a segment between two states the simulation actually computed. Dead-reckoning/extrapolation would invent positions past a turn or shootdown and visibly snap backward when corrected.

### Decision B: Loud worker failure & bounded stall catch-up in `live.py`
- **What changed:**
  - `Simulation.run()` wraps `Simulation._loop()` in `try/except BaseException`, logs the traceback to `stderr`, records `self.error`, and publishes `sim_error` in `self.snapshot`.
  - `_stream()` flushes whenever `t` **or** `sim_error` changes, and sends `: keepalive\n\n` every 5 s.
  - `cesium.html` displays a persistent red `SIMULATION STOPPED` banner on `sim_error`, a `STALLED` HUD warning if frames stop arriving, and the server's measured `achieved` rate beside the requested rate.
  - `_loop()` caps catch-up debt at `MAX_CATCHUP_S = 0.5` s: if a GC pause or busy laptop stalls the loop, it drops the debt instead of sprinting back-to-back steps as a fast-forward burst.
- **Tradeoff:** After a stall longer than 0.5 s, total elapsed sim time falls permanently behind `wall_time * speed` rather than catching up. That is preferable for a live tactical viewer because `AchievedRate` already reports the true achieved pace honestly.

### Decision C: `int64` hashing in `DownwardCamera._terrain_backdrop` (`naigos/vision/camera.py`)
- **What changed:** Cast `cx`, `cy`, and `seed * 83492791` to `np.int64` before bitwise XOR.
- **Tradeoff:** Negligible memory increase on a 160×160 temporary array; eliminates NumPy 2 `OverflowError` for all plane indices and large world coordinates.

### Decision D: Trim per-frame / per-message CesiumJS overhead (`cesium.html`)
- **What changed:**
  - Added `arcType: Cesium.ArcType.NONE` on aircraft trails, LOS rays, and drop lines so Cesium skips per-frame geodesic arc subdivision (LOS rays are already sampled along the 4/3-earth refracted curve, and trails are dense 2 s points).
  - Pre-allocated lock `Color` constants and LOS `ColorMaterialProperty` objects, only mutating `polyline.material` or `silhouetteColor` when a plane's lock tier or LOS band actually changes.
- **Tradeoff:** Straight chord segments between consecutive trail/LOS samples instead of geodesic arcs; visually identical at 2 s sample spacing (~300–550 m) and strictly more accurate for the pre-refracted LOS polyline.

---

## 3. Considered and Rejected (Do Not Do Without New Measurements)

### Rejected 1: Replacing CesiumJS / the browser (e.g., Electron, Cesium for Unreal, Three.js)
- **Why rejected:** Nothing measured pointed at the browser or CesiumJS as the bottleneck. Electron still runs Chromium and gains nothing; replacing CesiumJS would require rewriting the custom DEM `TerrainProvider`, hillshade, urban layers, and HUD for a problem that was actually a missing interpolation step and a Python crash.
- **When to revisit:** Only if entity counts scale by 10–50× (hundreds of aircraft/threats) and profiling in Chrome DevTools shows WebGL draw calls or Entity API overhead dominating frame time—even then, prefer Cesium's Primitive API (`PolylineCollection`, `ModelInstanceCollection`) before abandoning CesiumJS.

### Rejected 2: Splitting terrain loading and the HTTP server into separate OS processes / background workers
- **Why rejected:**
  - Terrain loading (`env_from_theatre`) takes **0.07–0.11 s** once at startup. Putting it in a separate worker process adds IPC, serialization, and lifecycle complexity for ~0.1 s of startup savings.
  - The sim loop + HTTP SSE thread runs at **1.8 ms/step** (baseline) or **9.8 ms/step** (CSAR) against a 200 ms budget at 10×, and `json.dumps` takes 0.27 ms. There is no measured GIL contention between the sim thread and `ThreadingHTTPServer`.
- **When to revisit:** If future work adds heavy neural vision models (e.g., running MediaPipe `PoseLandmarker` or a CNN on every plane at high resolution) or scales `n_blue` to 30+ planes so that per-step wall time approaches or exceeds `dt / speed`. At that point, split **vision** into its own worker process running asynchronously at a lower cadence (e.g., every 2–3 sim steps), not terrain loading.

---

## 4. Invariants for Future Agents

1. **Never swallow exceptions in `Simulation.run()`** or let `_stream()` gate delivery solely on `frame["t"]` changing — `sim_error` must always reach connected clients.
2. **Keep `tests/test_live_resilience.py` green** when touching `camera.py` or `live.py`. Any change to camera hashing or worker pacing must preserve multi-plane seeds (`seed >= 26`), loud crash reporting, and bounded catch-up.
3. **Preserve live-mode interpolation in `cesium.html`.** Do not write `c.position = pos` directly in `drawAircraft` when `!isReplay`; feed new samples through `liveAim(...)` and pass `snap = true` on `a.retasked` or alive transitions.
4. **Do not re-add vision libraries to Modal images.** Vision (`naigos/vision/`) runs locally via `.[vision]`; see `docs/decisions/0001-no-vision-in-modal-images.md`.
5. **Quick local launch:** Use `./scripts/run_tehran_live.sh` (accepts overrides like `--speed 1`, `--mission none`, `--port 8766`).
