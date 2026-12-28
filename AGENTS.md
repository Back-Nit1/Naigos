# STOP: READ BEFORE EDITING, COMMITTING OR MERGING

# ⚠️ WARNING: `main` CHANGED UNDER YOU ON 2026-11-29 ⚠️

Several agents share this repository. Another agent merged `fix/modal-images`
into local `main` while you may have been working. Your uncommitted files were
not touched.

**What changed**

- OpenCV and MediaPipe were REMOVED from all three Modal images. Do not put them
  back. Why: `docs/decisions/0001-no-vision-in-modal-images.md`.
- Files changed: `naigos/rl/modal_train.py`, `naigos/rl/modal_pipeline.py`,
  `tests/test_modal_readiness.py`, `docs/STACK.md`, the decision record, this file.
- `naigos/vision/` was NOT removed and still works locally.

**Before you continue**

1. Run `git status` and `git log --oneline -5`.
2. Re-read any file above before editing it. Never write back an older copy.
3. Stage exact paths. Do not use `git add -A`, `git add .` or `git commit -a`.
4. Never run `git reset --hard`, `git checkout -- .`, `git restore .`,
   `git clean`, a bare `git stash`, or a force push. Other agents' uncommitted
   work is in this tree and would be destroyed.
5. Do not push `main` unless the user asks you to.

**Files being worked on (stay out of the other side's)**

| Files | Owner |
|---|---|
| `naigos/vision/`, `naigos/demo/live.py`, `naigos/demo/assets/cesium.html`, `tests/test_vision_csar.py` | OpenCV and viewer agent |
| `naigos/rl/modal_*.py`, `tests/test_modal_readiness.py` | `fix/modal-images` |
| `.github/workflows/`, `naigos/demo/modelgen.py`, `naigos/demo/assets/models/`, `tests/test_components.py`, `tests/test_dem_enu.py`, `tests/test_demo_isolation.py`, `tests/test_model_assets.py` | `fix/ci` (PR #1) |
| `naigos/rl/decision_reward.py`, `tests/test_decision_reward.py`, `docs/DECISION_REWARD.md` | `feat/decision-reward` |
| `naigos/mission/search.py`, `tests/test_rescue_search.py`, `docs/RESCUE_SEARCH.md` | `feat/rescue-search` |
| `naigos/mission/rescue.py`, `tests/test_rescue_mission.py`, `docs/RESCUE_DECISIONS.md` | `feat/rescue-decisions` |

If you need a file you do not own, ask the user first.

---

## Review the first three full training runs

After a verified Modal smoke test, keep the agent behavior fixed for the
first three full runs. Review all three before changing rewards, observations,
actions, curriculum, policy, or training dynamics. Compare objective completion,
raw and scored survival, stalled timeouts, losses, progress, and difficulty.
Inspect flight traces for circling or other ways to earn credit without
completing the mission. Record the evidence and a decision with
`python scripts/modal_runs.py review --decision continue --notes "..."`
or use `--decision change` to hold further runs on that revision. A changed
trainer starts a new smoke test and three-run review. Apply this rule to
direct Modal calls, local experiments and scheduled training too.

## Live Viewer & CSAR Architecture (`design.md`)

Before modifying `naigos/demo/live.py`, `naigos/demo/assets/cesium.html`, or
`naigos/vision/camera.py`, read `design.md` at the repo root. Key invariants:

1. **Do not replace CesiumJS or split terrain/HTTP into separate processes** without
   new profiling data. Measured costs on Apple M4 Pro CPU: 1.8 ms/step baseline,
   9.8 ms/step with CSAR vision, 0.07–0.11 s terrain load, 0.27 ms SSE JSON.
2. **Never let `Simulation.run()` die silently.** Exceptions are caught, logged to
   `stderr`, and published as `sim_error` so `cesium.html` shows a red banner.
   `_stream()` must emit on `sim_error` changes as well as `t` changes, and send
   SSE keep-alives.
3. **Keep stall catch-up bounded (`MAX_CATCHUP_S = 0.5` s).** Do not revert to an
   unbounded `next_tick += dt_wall` schedule that replays stalls as a fast-forward burst.
4. **Preserve live-mode interpolation in `cesium.html`.** In live mode (`!isReplay`),
   aircraft positions, orientations, trails, and chase camera are interpolated via
   `liveAim`/`liveEval` (1-frame lag, never extrapolated) and snap on `retasked` /
   respawn. Keep `ArcType.NONE` and cached `LOS_MAT` / lock colors to avoid per-tick
   geodesic/material rebuilds.
5. **NumPy 2 integer safety in `naigos/vision/camera.py`.** Terrain hash math uses
   `int64` because `seed * 83492791` overflows `int32` for plane 1+ (`seed >= 26`).
6. **Tests & local launcher:** Run `pytest tests/test_live_resilience.py` alongside
   `tests/test_vision_csar.py` and `tests/test_visual_fidelity.py`. Launch Tehran
   locally with `./scripts/run_tehran_live.sh` (pass `--port 8766` if `8765` is busy).

## Follow-up: terrain-masking maneuver safety

User-requested investigation backlog; record findings before proposing changes.
This note does not authorize implementation in files owned by other agents.

Investigate whether a maneuver intended to hide behind terrain remains
recoverable, considering:

- Terrain rise along the projected flight path, rather than only current AGL.
- Aircraft speed and descent rate.
- Actuator response and the time/distance needed to arrest descent and climb.
- Turning radius and available horizontal maneuvering room.
- Whether the proposed terrain actually obstructs the threat's radar LOS.

Compare the information available to the policy with the optional CBF filter's
checks. Evaluate near-ridge descents and pull-outs across speeds, terrain slopes,
and decision intervals; report minimum clearance, terrain losses, and filter
infeasibility. Distinguish measured simulator behavior from real-aircraft safety
claims. The configured AGL loss threshold alone is not a safe-flight guarantee.
