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
