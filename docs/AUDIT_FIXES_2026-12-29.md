# Audit Fixes & Behavior Guide (2026-12-29)

**Date:** 2026-12-29  
**Scope:** Reward hacking, evaluation/curriculum integrity, timeout & fuel-RTB behavior, ground SAM radar scaling, CBF safety filter, promotion pipeline, and security/planner hardening.  
**Verification:** 173/173 `pytest` passed across 4 new audit suites (`82` tests) and 13 cross-module regression suites (`91` tests); 9/9 end-to-end exploit-closure checks passed. Zero files owned by other active branches in `AGENTS.md` were modified.

---

## 1. What You Need to Understand First (Impact on Upcoming Modal Runs)

Because these changes alter rewards, evaluation difficulty, curriculum promotion, and environment dynamics, **your next Modal run will look different from older runs — in a good way**:

1. **Evaluation numbers will initially look lower — that is reality, not a regression.**  
   Previously, `evaluate()` and `evaluate_route_bank()` stayed frozen at `red_level = 0.0` (5 slow, half-range threats) even after training advanced to `red_level = 1.0`. Now evaluations run at the *same* difficulty level as training. You will no longer see inflated `"red_level": 1.0` curves or sudden performance cliffs when resuming a checkpoint.
2. **Policies can no longer farm positive scores without finishing the mission.**  
   Three old exploits are closed:
   - **Yo-yoing** (flying forward then backward to farm undiscounted progress) now earns **0** on re-approach (negative net score).
   - **Advance-and-timeout** (flying partway in safe airspace and orbiting until time runs out) now yields **`-133.19`** instead of `+18.40` to `+70.27`.
   - **Early near-gate bailout** in L1/mission mode now pays **`+8.16`** PV (below `+51.90` for winning late) and **no longer counts as `survival_rate`**, so a policy that aborts every sortie cannot advance `RedCurriculum`.
3. **Ground SAMs are now genuinely dangerous at both low and high altitudes in harder runs.**  
   - Flat-ground low-altitude blindness (where SAMs couldn't lock below ~107 m AGL) and the 30–60 m invulnerability cliff are closed.
   - As `red_level` rises from `0.0 -> 1.0`, ground missile units now elevate their radar emitters (`+10 m -> +120 m`) and double their vertical tracking ceiling (`1× -> 2×`, e.g., `mobile_ground` `4.5 km -> 9.0 km` AMSL).
   - Ducking out of sight for 1 step no longer wipes radar lock or interceptor pursuit.
4. **Out-of-fuel planes in default (`baseline-v0`) mode now flag RTB, turn back to start, and freeze scoring.**  
   Instead of crashing the reward scale with `-2,800/step` (`-109k` total) while still flying, exhausting fuel in default mode latches `fuel_rtb = True`, redirects the aircraft's objective back to its spawn point (`start_pos`), stops dry-fuel acceleration/climbing, and **temporarily freezes that plane's reward and CMDP cost at `0.0`** so it does not skew the reward scale. (L1 `resource.enabled=True` keeps terminal `out_of_fuel` unchanged.)
5. **Per `AGENTS.md`, start a fresh verified Modal smoke test and three-run review cycle** once you commit these changes.

---

## 2. Plain-English Breakdown of Every Fix Group

### A. Measurements, Evaluation & Curricula
- **Live-difficulty evaluations (`naigos/env/flight_env.py`, `naigos/rl/train.py`)**: `NaigosEnv.rollout()` now accepts `red_scales` and forwards it to `reset()`/`reset_route()`. Both `evaluate()` and `evaluate_route_bank()` pass the current curriculum `red_scales`.
- **Correct minimum-altitude metric (`naigos/rl/train.py`)**: `mean_min_agl` now takes `alt_agl.min(axis=1).mean()` (minimum across *time* per flight) instead of `axis=0` (minimum across worlds), which previously hid low-altitude dips.
- **Honest `survival_rate` & standalone curriculum grading (`naigos/rl/train.py`)**: Mission-mode `survival_rate` no longer folds safe diversions/recoveries into wins. When `use_cbf=True`, curricula grade an unfiltered (`use_cbf=False`) pass so the CBF filter cannot act as a crutch to promote an unsafe policy.
- **Mission CBF diagnostics masked (`naigos/rl/train.py`)**: CBF intervention/correction/reason rates now average over live flight steps only instead of being diluted by post-terminal frozen zeros.
- **Verifier & trajectory recording sync (`naigos/rl/verifier.py`, `naigos/rl/trajectory_recording.py`, `naigos/rl/physics_verifier.py`)**: Added `low_agl_dive`, `fuel_rtb`, `building_collision`, and `red_scales` (including harder-run SAM radar scaling and exponential track decay) so legitimate low-level evasion and urban collisions verify cleanly. `physics_verifier.py` now checks explicit terminal flags instead of skipping any step with `|pos - p0| < 1e-8`.

### B. Reward Hacking & CMDP Safety Fixes
- **Why yo-yoing kept returning (fixed permanently)**: Earlier fixes (`c66c1b3`, `50b73a2`, `bcb5691`) capped `loss_scale` at `4.0` (so late timeout/loss value decayed by 67% after step 277), left `progress` as undiscounted `prev_dist - dist`, and zeroed `step_cost` whenever `shootdown_rate >= 0.35`.
  - **Fix (`naigos/env/flight_env.py`, `naigos/rl/reward.py`)**: `terms.progress` now uses monotonic high-water-mark `max(best_dist - dist, 0)` (reset on stage advance/respawn/RTB); `loss_discount_cap` raised `4.0 -> 15.0`; `step_cost_floor = 0.5` keeps anti-loitering active at all times.
- **Horizon-equalized diversions (`naigos/rl/reward.py`, `naigos/env/mission.py`)**: `diverted` is discounted to a fixed 500-step horizon (`+8.16` PV at any step) so early bailouts never outscore completing the mission; `mission.advance()` now records `OUTCOME_RECOVERED` consistently across all mission families.
- **Non-cheatable `RewardCurriculum` (`naigos/rl/reward.py`, `naigos/rl/train.py`)**: `weights_for()` now accepts `loss_rate` and `objective_rate`, preventing terrain crashes or safe-corner timeouts from driving `shootdown_rate -> 0` and relaxing survival shaping by 40%.
- **Windowed PPO-Lagrangian memory (`naigos/rl/ppo.py`, `naigos/rl/train.py`)**: Replaced lifetime-unwindowed `cost_accum`/`episode_accum` with a 2,000-episode effective window (`PPOConfig.cost_window_episodes = 2000.0`) plus `reset_cost_accum()` on curriculum promotion. Early easy flights can no longer hide late crashes, and early bad runs no longer lock `lambda = 25.0` forever.
- **Clean `DecisionEnv` leaving (`naigos/env/decision_env.py`)**: Leaving aircraft now emit `terms.progress = 0.0` instead of `-1.414e9` (`-2.83e6` reward/step).

### C. Timeouts & Fuel Return-to-Base (RTB)
- **Timeout desync & respawn fix (`naigos/env/flight_env.py`, `naigos/rl/ppo.py`)**: `_live_mask()` and `ppo.active_agent_mask()` now exclude `mission.failed` and `timed_out`, eliminating the 50× fake-episode inflation that collapsed CMDP `lambda -> 0` and preventing frozen timed-out planes from being shot down. `respawn()` now shifts `deadline_step` by `state.t`.
- **10-second stall / no-progress timeout (`naigos/env/config.py`, `naigos/env/flight_env.py`, `naigos/rl/train.py`)**:
  - Full mission horizons (`max_steps = 500` / `1,000 s`, `MissionConfig.deadline_s = 900 s`) remain intact so 150+ km routes stay physically flyable.
  - Added opt-in `EnvConfig.stall_timeout_s` (e.g., `10.0 s` / 5 steps) with `stall_min_progress_mps = 5.0` to terminate circling/micro-creeping aircraft (exempting active `time_on_station` dwell and `fuel_rtb`), and tightened evaluation `_stalled_flights(limit_s=10.0, min_gain_m=1.0)` across all modes.
- **Fuel exhaustion RTB + temporary reward freeze (`naigos/env/flight_env.py`, `naigos/env/airframe.py`, `naigos/rl/reward.py`, `naigos/rl/verifier.py`, `naigos/rl/trajectory_recording.py`)**:
  - On empty fuel in `baseline-v0`, `state.fuel_rtb` latches `True`, `objective` switches to `state.start_pos`, `terms.fuel_rtb = 1.0`, `terms.out_of_fuel = 0.0`, dry thrust/climb is stopped in `airframe.py`, and `reward.compute()` + `constraint_cost()` return `0.0` while flagged.

### D. Enemy Radar Physics, Weather & CBF Safety Filter
- **Low-altitude SAM fix & harder-run radar scaling (`naigos/env/terrain.py`, `naigos/env/urban.py`, `naigos/env/detection.py`, `naigos/env/threats.py`, `naigos/env/config.py`)**:
  - Tight positive-clearance Fresnel scale (`min(los_clearance_scale, 5.0)` for `c >= 0`) fixes flat-ground visibility (`> 0.95`).
  - `static_sam.alt_min` lowered `60 -> 30 m` and `engagement()` uses a smooth lower edge (no 30–60 m invulnerability band).
  - Harder runs (`hard = clip((detect - 0.55) / 0.60, 0, 1)`) scale ground SAM emitter height (`+10 m -> +120 m`) and `alt_max` (`1× -> 2×`).
  - Exact exponential integration in `update_track()` prevents 1-step lock/dwell wipeout.
- **Weather, collisions & NaN safety (`naigos/env/airframe.py`, `naigos/env/flight_env.py`, `naigos/env/mission.py`)**:
  - Low-density weather checks `stall` against `true_stall = v_stall / sqrt(rho)` and computes propulsive `throttle` from sea-level `v_stall`.
  - `decode_action()` sanitizes `NaN`/`±Inf`; simultaneous crash+arrival never credits `arrived`; procedural mission intermediate waypoints stay clamped inside `bounds` and `>= ground + 200 m`.
- **CBF safety filter (`naigos/rl/cbf.py`)**:
  - Terrain constraint now uses forward ridge lookahead (8 samples), first-order-lag discrete pull-out stopping distance, and weather wind/authority (even when `urban=False`), and reports vertical saturation in `feasible` and `CBF_REASON_AUTHORITY`.
  - Horizontal CBF now enforces randomized `state.bounds`, accounts for bank lag (`phi`) and true speed acceleration limits, aligns control axes to air heading in crosswinds, and reads sensed threat velocity & altitude ceilings from observations.

### E. Promotion Pipeline, Planner & Security Hardening
- **Pipeline & review gate (`naigos/pipeline/worker.py`, `promotion.py`, `evaluation.py`, `default_config.json`, `scripts/modal_runs.py`)**:
  - `auto_promote` pins `expected_generation` to the evaluated champion and re-runs reproduction checks (closing concurrent overwrite races).
  - Default `evaluation.red_level` raised `0.0 -> 0.5`; added regression gates for `stalled_timeout_rate`, `timeout_rate`, `cbf_infeasible_rate`, `fuel_loss_rate`, and `building_collision_rate`; wired `physics_verifier.verify_physics_trace()` into `run_evaluation()`.
  - `scripts/modal_runs.py` now checks effective run scale (`_is_full_scale_run`) so `--profile short --iterations 3000` cannot bypass the smoke or 3-run review gate.
- **Security & planner (`naigos/research/*`, `naigos/pipeline/egress.py`, `naigos/planner/*`, `naigos/demo/viewer.py`, `naigos/demo/physics_urban.py`, `naigos/demo/terrain_detail.py`, `naigos/data/theatre.py`)**:
  - Hardened `check_url()` against `urlparse` vs `urllib3` backslash/userinfo/port SSRF bypasses, added redirect hop validation (`checked_request()`), and blocked private/loopback/link-local IPs in `egress.py`.
  - Blocked pickle `.bin` RCE, extra unpinned files, and path traversal in `verify_adapter_dir()` / `verify_model_dir()`; clamped high-altitude planner waypoints above `ground + 200 m`; fixed `derive_behavior_labels()` over high terrain and post-termination steps.
  - Escaped `<`/`>` in `viewer.py` `<script>` JSON injection, disabled directory listings in `viewer.serve()`, enforced cache/component path containment + SHA-256 verification on cache reads, and stripped Windows paths in `physics_urban.py`.

---

## 3. New Key Config Knobs & Defaults

| Knob | Location | Default | Purpose |
|---|---|---|---|
| `EnvConfig.stall_timeout_s` | `naigos/env/config.py` | `0.0` (opt-in; set `10.0` to enable) | Terminates aircraft making `< stall_min_progress_mps` for `N` seconds |
| `EnvConfig.stall_min_progress_mps` | `naigos/env/config.py` | `5.0` | Minimum high-water-mark closing rate (m/s) to reset stall clock |
| `EnvConfig.red_ground_alt_boost` | `naigos/env/config.py` | `1.0` | Multiplier boost (`1 + boost*hard`) for ground SAM `alt_max` on hard runs |
| `DetectionConfig.ground_emitter_boost_m` | `naigos/env/config.py` | `110.0` | Extra ground SAM radar mast height (`+10 -> +120 m`) on hard runs |
| `RewardWeights.loss_discount_cap` | `naigos/rl/reward.py` | `15.0` | Keeps late timeout/loss PV constant through 500 steps |
| `RewardWeights.step_cost_floor` | `naigos/rl/reward.py` | `0.5` | Keeps anti-loitering `step_cost` active even when `efficiency_w = 0` |
| `RewardWeights.divert_horizon_steps` | `naigos/rl/reward.py` | `500.0` | Horizon-equalizes `diverted` bonus across all steps |
| `PPOConfig.cost_window_episodes` | `naigos/rl/ppo.py` | `2000.0` | Effective rolling episode window for PPO-Lagrangian `cost_accum` |

---

## 4. Test Suites Covering These Fixes

- `tests/test_audit_env_fixes.py` — 14 tests (rollout `red_scales`, `mission_timeout` masks, `respawn` deadline, crash+arrival, HWM progress, 10 s stall timeout, fuel RTB + dry thrust, flat-ground SAM + hard-run radar scaling, exponential track decay, weather `true_stall`, mission recovery/waypoints, `DecisionEnv` leaving, `NaN` actions).
- `tests/test_audit_reward_fixes.py` — 9 tests (advance+timeout negative PV, uncapped late loss/timeout, `step_cost_floor`, horizon-equalized diversion, `RewardCurriculum` anti-gaming, `fuel_rtb` reward/cost freeze, `verifier.py` `low_agl_dive`/`fuel_rtb`/`building_collision`/`red_scales`, `trajectory_recording.py`).
- `tests/test_audit_rl_fixes.py` — 15 tests (eval `red_scales`, `mean_min_agl` `axis=1`, `survival_rate` excluding diversions, `_stalled_flights` 10 s micro-creep, CMDP windowing & curriculum reset, CBF CFIT pull-out & randomized bounds, `physics_verifier` terminal-flag freeze, `auto_promote` CAS/reproduction, `modal_runs.py` full-scale gate).
- `tests/test_audit_security_fixes.py` — 43 tests (SSRF allowlist/redirects/private-IP egress, adapter/model RCE & extra-file rejection, planner waypoints/labels, viewer XSS & static serving, cache containment & SHA-256 verification).

---

## 5. Files Intentionally Left Untouched (Other Agents' Ownership per `AGENTS.md`)

Coordinate with the owners of these branches to land the remaining items:
- **OpenCV / Viewer agent**: `naigos/vision/csar.py` (demo search ground-truth peek & `N_ABORT` loop), `naigos/vision/detector.py` (low-altitude cluttered-LZ bypass & MediaPipe fallback), `naigos/demo/live.py` & `naigos/demo/assets/cesium.html` (XSS, DNS-rebinding `Host` check, SSE cap).
- **`feat/rescue-decisions`**: `naigos/mission/rescue.py` (`_board()` unverified/wrong-group extraction, non-resetting `boarding_s`, dead `t=0` `unable()` check).
- **`fix/modal-images`**: `naigos/rl/modal_train.py` (enforce 3-run review gate in direct `modal_train.main()` invocations).
