"""Training loop: curriculum-annealed MAPPO-Lagrangian, checkpointed.

Runs identically on a laptop and on a Modal GPU worker -- `modal_train.py` is a
thin wrapper that calls `run()`. Keeping the loop here means the thing that
produces the headline learning curve is the same code path that is unit tested.

Two curricula run at once and they are deliberately coupled:
  * RED difficulty (naigos.rl.red_team.RedCurriculum) rises only once blue is
    surviving, so the task never outruns the policy.
  * REWARD weights (naigos.rl.reward.RewardCurriculum) shift from survival to
    efficiency only once the shootdown rate has fallen.
Both are driven by the same measured statistic (shootdown / survival rate), so
they cannot disagree about how well training is going.

The red curriculum does not act on one evaluation. Each evaluation is folded
into a smoothing state (`RedCurriculum.observe`) and the level is only moved
when the smoothed statistic crosses a threshold after enough evaluations have
agreed (`RedCurriculum.decide`). That state is written into every history row it
touches, which is both the audit trail and the thing a resume restores from --
see `curriculum_state_from_history` and docs/curriculum-stability.md.
"""

from __future__ import annotations

import dataclasses
import json
import platform
import sys
import time
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..env import config as env_config
from ..env import resource as resource_mod
from ..env.config import EnvConfig
from ..env.flight_env import NaigosEnv
from ..env.threats import red_scales_from_cfg
from . import checkpoint as ckpt
from . import policies
from . import runmeta
from . import trajectory_recording as trec
from .ppo import PPOConfig, greedy_policy, init_learner, init_rollout, make_train, reset_cost_accum, weights_to_array
from .protocol_v2 import plateau_reason
from .red_team import CurriculumDecision, CurriculumError, CurriculumState, RedCurriculum
from .reward import RewardCurriculum, RewardWeights


@dataclasses.dataclass(frozen=True)
class PlateauConfig:
    """Stop early once the red curriculum has been `held` at `red_level` for
    `min_evaluations` distinct evaluations (`protocol_v2.plateau_reason`)."""

    red_level: float = 1.0
    min_evaluations: int = 3


@dataclasses.dataclass
class TrainConfig:
    use_cbf: bool = False  # run the HOCBF-QP filter inside evaluation rollouts
    iterations: int = 400
    seed: int = 0
    eval_every: int = 20
    eval_worlds: int = 64
    checkpoint_every: int = 50
    out_dir: str = "runs/dev"
    curriculum_every: int = 10
    # Also play the frozen route bank (config.ROUTE_BANK_VERSION) at every eval
    # boundary and log it per route family to route_eval.json. Off by default:
    # a run without it writes exactly the files and history rows it always did.
    route_eval: bool = False
    #: Optional provenance copied onto every route-evaluation row. Multi-theatre
    #: training uses this to identify which AOI produced a row in the shared
    #: route_eval.json instead of silently mixing theatres.
    route_eval_context: dict | None = None
    #: What to do when `resume_from` names a checkpoint written before the red
    #: curriculum kept smoothing state. "strict" refuses with a migration
    #: message; "reset" continues with an empty window, which means the level
    #: cannot move again until `min_evaluations` fresh evaluations have been
    #: observed. Never silent either way.
    curriculum_resume: str = "strict"
    #: Early stop on a curriculum plateau; `iterations` stays the hard cap. None
    #: (the default) is the fixed-iteration loop, with no extra history columns.
    plateau: PlateauConfig | None = None
    #: Opt-in trajectory recording of the PPO collector's own rollouts
    #: (`naigos.rl.trajectory_recording`). None / disabled records nothing and
    #: leaves training bit-identical.
    recording: trec.RecordingConfig | None = None


def device_report() -> dict:
    """What this process is actually going to run on.

    Printed at the top of every run and written into `perf.json`, because the
    failure mode that matters most on a remote worker is a run that quietly
    executes on CPU: JAX falls back silently, the loop still completes, and the
    resulting wall-clock number is then reported as a GPU number.
    """
    devs = jax.devices()
    return {
        "platform": jax.default_backend(),
        "device_count": len(devs),
        "devices": [f"{d.device_kind}" for d in devs],
        "jax": jax.__version__,
        "python": sys.version.split()[0],
        "host": platform.platform(),
    }


def peak_memory_bytes() -> int | None:
    """Peak device memory across devices, or None if the backend does not report it.

    The CPU backend does not implement `memory_stats`, so this is None for every
    local run. None is reported as null rather than as zero: an unmeasured
    quantity and a measured zero are not the same thing.
    """
    best: int | None = None
    for d in jax.devices():
        fn = getattr(d, "memory_stats", None)
        if fn is None:
            continue
        try:
            stats = fn() or {}
        except Exception:  # pragma: no cover - backend dependent
            continue
        v = stats.get("peak_bytes_in_use")
        if v is not None:
            best = int(v) if best is None else max(best, int(v))
    return best


def _is_l1(final) -> bool:
    """True for a resource-world-v1 rollout (its state carries active gates)."""
    return bool(np.asarray(final.resource.diversion_active).any())


def _is_mission(final, traj=None) -> bool:
    """Read the explicit rollout identity; MissionState shape is shared by legacy."""
    del final
    return bool(np.asarray(traj.get("mission_enabled", False)).any()) if traj is not None else False


def _live_mask(traj, final) -> np.ndarray:
    """(W, S, B) float mask of samples a metric may average over.

    baseline-v0 keeps its historical definition (post-step ``alive``). In L1 an
    aircraft that already arrived, diverted or was lost before a step produces
    no exposure, lock, AGL or CBF sample for it: frozen post-terminal rows would
    otherwise dilute every live-step mean. The terminal step itself stays live.
    """
    alive = np.asarray(traj["alive"])
    mission = _is_mission(final, traj)
    if not _is_l1(final) and not mission:
        return alive.astype(np.float32)
    done = np.asarray(traj["reached"]) | np.asarray(traj["diverted"]) | ~alive
    if "outcome" in traj:
        done = done | (np.asarray(traj["outcome"]) != resource_mod.OUTCOME_ONGOING)
    before = np.concatenate([np.zeros_like(done[:, :1]), done[:, :-1]], axis=1)
    return (~before).astype(np.float32)


def _exposure_metrics(traj, final, n_worlds: int, n_blue: int, *, live: np.ndarray | None = None) -> dict:
    """Exposure statistics that are not biased by how early a policy dies.

    `mean_exposure` conditioned on being alive FLATTERS a policy that gets shot
    down early: its surviving steps are all near the start of the route, where
    nothing can see it yet. Comparing a trained policy against a baseline on that
    number alone is not a fair comparison, so three statistics are reported:

      * `mean_exposure`      -- over live steps. Kept for continuity; biased.
      * `exposure_early`     -- over the first 100 steps for EVERY agent, alive
                                or not. Same window for every policy, so it is a
                                like-for-like comparison.
      * `exposure_successful`-- over live steps of sorties that reached the
                                objective. Answers "when it works, how exposed
                                was it", which is the operationally useful one.
    """
    # vmap puts the world axis first, then scan's time axis: (W, S, B).
    pd = np.asarray(traj["terms"].exposure)
    if live is None:
        live = _live_mask(traj, final)
    reached = np.asarray(final.reached).astype(np.float32)  # (W, B)

    win = min(100, pd.shape[1])
    early = pd[:, :win]
    succ_mask = live * reached[:, None, :]
    return {
        "mean_exposure": float((pd * live).sum() / max(live.sum(), 1)),
        "exposure_early": float(early.sum() / max(win * n_worlds * n_blue, 1)),
        "exposure_successful": float((pd * succ_mask).sum() / max(succ_mask.sum(), 1)),
        "cumulative_exposure_per_sortie": float(pd.sum() / max(n_worlds * n_blue, 1)),
    }


def _stalled_flights(traj, limit_s: float = 10.0, min_gain_m: float = 1.0) -> np.ndarray:
    """Flag flights with a stretch longer than limit_s without closing min_gain_m.

    Quantizing cumulative closest-approach progress by `min_gain_m` catches
    micro-creep exploits (e.g. 0.01 m/s spiral) that previously reset `last_gain`
    on every step under a strict `best > previous` comparison.
    """
    progress = getattr(traj["terms"], "progress", None)
    if progress is None or "dt_s" not in traj:
        shape = np.asarray(traj["terms"].shotdown).shape
        return np.zeros((shape[0], shape[2]), dtype=bool)
    # Progress is the signed distance closed since the previous step. Starting at zero
    # prevents a turn away and back from counting as a new closest approach.
    closed = np.cumsum(np.asarray(progress), axis=1, dtype=np.float64)
    best = np.maximum.accumulate(np.maximum(closed, 0.0), axis=1)
    step_m = max(float(min_gain_m), 1e-6)
    milestones = np.floor(best / step_m)
    previous = np.concatenate([np.zeros_like(milestones[:, :1]), milestones[:, :-1]], axis=1)
    dt = np.broadcast_to(np.asarray(traj["dt_s"], dtype=np.float64), closed.shape[:2])
    elapsed = np.cumsum(dt, axis=1)[..., None]
    last_gain = np.maximum.accumulate(np.where(milestones > previous, elapsed, 0.0), axis=1)
    return np.any(elapsed - last_gain > limit_s, axis=1)


def _outcome_metrics(final, traj, n_worlds: int, n_blue: int) -> dict:
    """Terminal-outcome statistics shared by ``rollout_metrics`` and ``baseline``.

    Baseline survival requires a live arrival. L1: every rate is the
    share of aircraft whose single exclusive first outcome (see
    ``env.resource.OUTCOME_PRECEDENCE``) is that outcome, so rates sum to at
    most one. ``survival_rate`` is *ordinary* survival: primary completion
    only. A live timeout or a safe diversion is reported under its own key and
    is never folded into it. Raw per-event flags are kept as ``raw_*_rate``.
    """
    terms = traj["terms"]
    n = n_worlds * n_blue
    mission = _is_mission(final, traj)
    if not _is_l1(final) and not mission:
        alive = np.asarray(final.alive)
        unfinished = alive & ~np.asarray(final.reached) & ~np.asarray(final.resource.diverted)
        stalled = unfinished & _stalled_flights(traj)
        return {
            "survival_rate": float((alive & np.asarray(final.reached)).mean()),
            "raw_survival_rate": float(alive.mean()),
            "stalled_timeout_rate": float(stalled.mean()),
            "objective_rate": float(final.reached.mean()),
            "shootdown_rate": float(np.asarray(terms.shotdown).sum() / n),
        }
    out = np.asarray(final.resource.outcome)

    def share(code):
        return float((out == code).sum() / n)

    primary = share(resource_mod.OUTCOME_PRIMARY)
    diverted = share(resource_mod.OUTCOME_DIVERTED)
    if mission:
        completed = np.asarray(final.mission.completed)
        recovered = np.asarray(final.mission.recovered) | np.asarray(final.resource.diverted)
        alive = np.asarray(final.alive)
        # Never fold safe diversion/recovery into survival_rate: primary mission
        # completion while alive is ordinary survival; recovery_rate tracks both.
        successful_survival = float((completed & alive).mean())
        recovery_survival = float(((completed | recovered) & alive).mean())
    else:
        successful_survival = primary
        recovery_survival = primary + diverted
    timed_out_mask = out == resource_mod.OUTCOME_TIMEOUT
    stalled = timed_out_mask & _stalled_flights(traj)
    result = {
        "survival_rate": successful_survival,
        "objective_rate": share(resource_mod.OUTCOME_PRIMARY),
        "diversion_rate": diverted,
        "recovery_rate": recovery_survival,
        "timeout_rate": share(resource_mod.OUTCOME_TIMEOUT),
        "stalled_timeout_rate": float(stalled.mean()),
        "fuel_loss_rate": share(resource_mod.OUTCOME_FUEL),
        "shootdown_rate": share(resource_mod.OUTCOME_SHOTDOWN),
        "terrain_rate": share(resource_mod.OUTCOME_TERRAIN),
        "building_collision_rate": share(resource_mod.OUTCOME_BUILDING),
        "bounds_rate": share(resource_mod.OUTCOME_BOUNDS),
        "raw_shootdown_rate": float(np.asarray(terms.shotdown).sum() / n),
        "raw_terrain_rate": float(np.asarray(terms.terrain_violation).sum() / n),
        "raw_building_collision_rate": float(
            np.asarray(getattr(terms, "building_collision", np.zeros_like(terms.shotdown))).sum() / n
        ),
        "raw_bounds_rate": float(np.asarray(terms.bounds_violation).sum() / n),
        "raw_fuel_loss_rate": float(np.asarray(terms.out_of_fuel).sum() / n),
    }
    if mission:
        result.update({
            "primary_mission_completion_rate": float(completed.mean()),
            "safe_diversion_recovery_rate": float((recovered & alive).mean()),
            "joint_mission_survival_rate": float((completed & alive).mean()),
        })
    return result


def _physics_mission_diagnostics(
    final, traj, n_worlds: int, n_blue: int, *, live: np.ndarray | None = None
) -> dict:
    """Additional measurements for opt-in mission/weather/urban evaluation."""
    if not _is_mission(final, traj):
        return {}
    n = max(n_worlds * n_blue, 1)
    if live is None:
        live = _live_mask(traj, final)
    live_sum = max(float(live.sum()), 1.0)
    outcome = np.asarray(traj["outcome"])
    terminal = outcome != resource_mod.OUTCOME_ONGOING
    first = np.argmax(terminal, axis=1) + 1
    first = np.where(terminal.any(axis=1), first, terminal.shape[1])
    dt_s = float(np.asarray(traj["dt_s"]).reshape(-1)[0])
    ground = np.asarray(traj["ground_velocity"])
    route_length = dt_s * (np.linalg.norm(ground, axis=-1) * live).sum(axis=1)
    initial_fuel = np.asarray(final.resource.initial_fuel)
    fuel_used = initial_fuel - np.asarray(final.air.fuel)
    requested = np.asarray(traj["action_requested"])
    executed = np.asarray(traj["action_executed"])
    correction = np.linalg.norm(executed - requested, axis=-1)
    reasons = np.asarray(traj.get("cbf_reason_bits", np.zeros_like(outcome, dtype=np.uint16)))
    gust = np.linalg.norm(np.asarray(traj["gust_enu"]), axis=-1)
    stall = np.asarray(traj["terms"].stall_violation)
    ceiling = np.asarray(traj["terms"].ceiling_violation)
    return {
        "mission_duration_s": float(dt_s * first.sum() / n),
        "route_length_m": float(route_length.sum() / n),
        "fuel_used_kg": float(fuel_used.sum() / n),
        "stall_envelope_rate": float(np.any((stall + ceiling) > 0, axis=1).sum() / n),
        "max_gust_mps": float(gust.max(initial=0.0)),
        "cbf_intervention_rate": float(((correction > 1e-6) * live).sum() / live_sum),
        "cbf_correction_mean": float((correction * live).sum() / live_sum),
        "cbf_terrain_reason_rate": float((((reasons & 1) != 0) * live).sum() / live_sum),
        "cbf_urban_reason_rate": float((((reasons & 2) != 0) * live).sum() / live_sum),
        "cbf_threat_reason_rate": float((((reasons & 4) != 0) * live).sum() / live_sum),
        "cbf_bounds_reason_rate": float((((reasons & 8) != 0) * live).sum() / live_sum),
        "cbf_authority_exceedance_rate": float((((reasons & 16) != 0) * live).sum() / live_sum),
    }


def rollout_metrics(final, traj, n_worlds: int, n_blue: int) -> dict:
    """Every evaluation statistic, from one batch of full-length episodes.

    Split out of `evaluate` so a policy that is not the learner's -- a baseline,
    or a previous champion re-evaluated on the same episodes -- is measured by
    exactly the same arithmetic. `naigos.pipeline.evaluation` depends on that:
    a regression gate comparing numbers produced by two different formulas
    would be comparing the formulas.
    """
    live = _live_mask(traj, final)
    live_sum = max(live.sum(), 1)
    l1 = _is_l1(final)
    outcome = _outcome_metrics(final, traj, n_worlds, n_blue)
    resource = {}
    if l1:
        diverted = np.asarray(final.resource.diverted)
        terminal = np.asarray(final.reached) | diverted | ~np.asarray(final.alive)
        final_fuel = np.asarray(final.air.fuel)
        reserve = np.asarray(final.resource.reserve_fuel)
        resource["mean_terminal_reserve"] = float(
            np.where(terminal, final_fuel - reserve, 0.0).sum() / max(terminal.sum(), 1)
        )
    alt_agl = np.asarray(traj["alt_agl"])
    return {
        **outcome,
        **resource,
        **_physics_mission_diagnostics(final, traj, n_worlds, n_blue, live=live),
        **_exposure_metrics(traj, final, n_worlds, n_blue, live=live),
        "mean_lock": float((np.asarray(traj["terms"].lock_level) * live).sum() / live_sum),
        # alt_agl has shape (W, S, B); reduce over time (axis=1) per flight, not worlds.
        "mean_min_agl": float(alt_agl.min(axis=1).mean()),
        "mean_agl_live": float((alt_agl * live).sum() / live_sum),
        # death-cause breakdown. Without this a falling shootdown rate reads as
        # progress even when the policy has merely swapped being shot down for
        # flying into a hill.
        **({} if l1 else {
            "terrain_rate": float(np.asarray(traj["terms"].terrain_violation).sum() / (n_worlds * n_blue)),
            "bounds_rate": float(np.asarray(traj["terms"].bounds_violation).sum() / (n_worlds * n_blue)),
            "timeout_rate": float((final.alive & ~final.reached & ~final.resource.diverted).mean()),
        }),
        # A filter that is infeasible most of the time is not a backstop. Report
        # it either way; see next-steps.md S-2.
        "cbf_infeasible_rate": float(
            ((~np.asarray(traj["cbf_feasible"])) * live).sum() / live_sum
        ),
    }


def curriculum_state_from_history(history: list) -> CurriculumState | None:
    """The curriculum smoothing state carried by a run's history, or None.

    `history` is the recovery carrier for the smoothing state. Every row that a
    curriculum observation or decision touches embeds the complete post-event
    state under `curriculum_state`, and the state only ever changes at those two
    moments -- so the newest row that has one IS the live state, and a resume
    needs no separate checkpoint field to be exact.

    Reading it back from the audit trail rather than from a parallel field also
    means the two can never disagree: there is only one copy.
    """
    for row in reversed(history or []):
        if isinstance(row, dict) and isinstance(row.get("curriculum_state"), dict):
            return CurriculumState.from_dict(row["curriculum_state"])
    return None


def _resume_curriculum_state(
    history: list,
    red_cur: RedCurriculum,
    level: float,
    rec: dict,
    resume_from,
    policy: str,
) -> CurriculumState:
    """The smoothing state a resume continues from, or a refusal.

    A checkpoint written before the curriculum kept smoothing state has no
    window to restore. Silently starting an empty one would be a reinterpretation
    of that run: under the old rule its level could move on the next evaluation,
    and under the new one it cannot move until `min_evaluations` more have been
    observed. Either outcome may be what the operator wants, so the choice is
    theirs to make explicitly and it is always announced.
    """
    state = curriculum_state_from_history(history)
    if state is not None:
        # The checkpoint's `red_level` is authoritative: the demo and
        # `pipeline.evaluation` both read it, so the state follows it.
        return dataclasses.replace(state, level=red_cur.clamp(level))

    saved = rec.get("red_curriculum") or {}
    pre_smoothing = "smoothing" not in saved
    name = Path(resume_from).name if resume_from is not None else "the checkpoint"
    if red_cur.legacy_single_evaluation:
        # Legacy keeps no smoothing state, so there is nothing to migrate.
        return red_cur.initial_state(level)
    why = (
        "it was written before the curriculum kept one"
        if pre_smoothing
        else "its history has no curriculum row"
    )
    if policy == "reset":
        print(
            f"[resume] {name} carries no curriculum smoothing state ({why}). Starting an "
            f"empty window: the red level cannot move until {red_cur.min_evaluations} "
            f"fresh evaluations have been observed."
        )
        return red_cur.initial_state(level)
    raise CurriculumError(
        f"{name} carries no red-curriculum smoothing state ({why}), "
        f"and this run is configured with {red_cur.smoothing!r} smoothing and "
        f"min_evaluations={red_cur.min_evaluations}. Resuming would change what the "
        f"stored red level {level:.2f} means: under the rule that produced it a single "
        f"evaluation could move the level, and under this one it cannot move until "
        f"{red_cur.min_evaluations} evaluations agree. Choose one explicitly:\n"
        f"  * run(..., red_curriculum=RedCurriculum.legacy()) to continue under the "
        f"single-evaluation rule the checkpoint was trained with; or\n"
        f"  * TrainConfig(curriculum_resume='reset') to adopt the smoothed rule, "
        f"starting from an empty window."
    )


# The trace arrays `rollout_metrics` reads. `env.rollout` stacks about sixty of
# them over every step, world and aircraft.
_METRIC_KEYS = ("terms", "alive", "reached", "diverted", "outcome", "alt_agl", "cbf_feasible",
                "dt_s", "mission_enabled")
_MISSION_METRIC_KEYS = ("ground_velocity", "action_requested", "action_executed", "cbf_reason_bits",
                        "gust_enu")


def _metrics_only(result, cfg: EnvConfig):
    """Drop what no metric reads from a `(final, traj)` rollout result.

    Call it inside the jitted function, so XLA can skip allocating the rest.
    """
    final, traj = result
    keys = _METRIC_KEYS + (_MISSION_METRIC_KEYS if cfg.mission.enabled else ())
    return final, {k: traj[k] for k in keys}


_EVAL_JIT_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _get_eval_fn(env: NaigosEnv, *, use_cbf: bool, policy_family, policy_version: str, record: bool):
    """Cache a jitted evaluator per env so repeated evaluations don't recompile."""
    cache = _EVAL_JIT_CACHE.setdefault(env, {})
    cache_key = ("eval", bool(use_cbf), str(policy_family), str(policy_version), bool(record))
    fn = cache.get(cache_key)
    if fn is None:
        afilter = None
        if use_cbf:
            from .cbf import CBFConfig, make_policy_filter

            afilter = make_policy_filter(CBFConfig(), env.cfg, urban_surface=env.urban_surface)

        @jax.jit
        def fn(actor_params, keys, red_scales):
            pol = greedy_policy(actor_params, env.cfg, family=policy_family, version=policy_version)
            out = jax.vmap(
                lambda k: env.rollout(k, pol, action_filter=afilter, record=record, red_scales=red_scales)
            )(keys)
            return out if record else _metrics_only(out, env.cfg)

        cache[cache_key] = fn
    return fn


def _get_route_eval_fn(env: NaigosEnv, *, use_cbf: bool, policy_family, policy_version: str, record: bool):
    """Cache a jitted route-bank evaluator for greedy actors."""
    cache = _EVAL_JIT_CACHE.setdefault(env, {})
    cache_key = ("route_greedy", bool(use_cbf), str(policy_family), str(policy_version), bool(record))
    fn = cache.get(cache_key)
    if fn is None:
        afilter = None
        if use_cbf:
            from .cbf import CBFConfig, make_policy_filter

            afilter = make_policy_filter(CBFConfig(), env.cfg, urban_surface=env.urban_surface)

        @jax.jit
        def fn(actor_params, keys, routes, red_scales):
            pol = greedy_policy(actor_params, env.cfg, family=policy_family, version=policy_version)
            out = jax.vmap(
                lambda k, r: env.rollout(
                    k, pol, action_filter=afilter, route=r, record=record, red_scales=red_scales
                )
            )(keys, routes)
            return out if record else _metrics_only(out, env.cfg)

        cache[cache_key] = fn
    return fn


def evaluate(
    env: NaigosEnv,
    actor_params,
    n_worlds: int,
    key,
    use_cbf: bool = False,
    *,
    red_scales=None,
    policy_family: policies.PolicyFamily | str = policies.DEFAULT_POLICY_FAMILY,
    policy_version: str = policies.DEFAULT_POLICY_VERSION,
    recording: trec.RecordingConfig | None = None,
    record_label: str = "eval",
    record_seed: int = 0,
    record_iteration: int = 0,
    record_index: str | Path | None = None,
) -> dict:
    """Deterministic evaluation over full-length episodes.

    `red_scales`, when supplied, overrides `env.cfg`'s static curriculum levels
    so in-training evaluations track the live curriculum level without retracing.
    `recording` (opt-in) also writes the rollouts as one trajectory dataset; the
    returned metrics are the same either way.
    """
    record = trec.is_recording(recording)
    scales = red_scales_from_cfg(env.cfg) if red_scales is None else red_scales
    eval_fn = _get_eval_fn(
        env, use_cbf=use_cbf, policy_family=policy_family, policy_version=policy_version, record=record
    )
    final, traj = eval_fn(actor_params, jax.random.split(key, n_worlds), scales)
    if record:
        from .cbf import CBFConfig

        trec.record_rollouts(
            recording, env, traj.pop("evidence"), label=record_label, seed=record_seed,
            iteration=record_iteration, index_path=record_index,
            policy=trec.policy_record(
                "greedy-actor", env.cfg, family=policy_family, version=policy_version,
                artifact_sha256=trec.params_sha256(actor_params),
                cbf=dataclasses.asdict(CBFConfig()) if use_cbf else None,
            ),
            collection={"rollout_key": trec.key_words(key), "use_cbf": bool(use_cbf)},
        )
    return rollout_metrics(final, traj, n_worlds, env.cfg.n_blue)


def direct_route_policy(obs, k):
    """The naive reference: fly straight at the objective."""
    herr = jnp.arctan2(obs.ego[:, 4], obs.ego[:, 5])
    return jnp.stack([jnp.clip(herr * 2.0, -1, 1), jnp.zeros_like(herr), jnp.full_like(herr, 0.6)], -1)


def avoid_nap_policy(obs, k):
    """A competent hand-written heuristic: route around sensed envelopes and
    fly low. Beating the naive direct route is a weak claim; this is the one
    worth beating (see next-steps.md E-7)."""
    herr = jnp.arctan2(obs.ego[:, 4], obs.ego[:, 5])
    agl = obs.ego[:, 2] * 5000.0
    rng = obs.threats[..., 5] * 90_000.0 + 1e3
    env_r = obs.threats[..., 6] * 90_000.0
    danger = jnp.clip((env_r * 1.8 - rng) / (env_r + 1e-3), 0.0, 1.0) * obs.threat_mask
    push = jnp.sum(-jnp.sign(obs.threats[..., 1]) * danger, axis=-1)
    return jnp.stack([
        jnp.clip(herr * 2.0 + 3.0 * push, -1, 1),
        jnp.clip((400.0 - agl) / 300.0, -1, 1),
        jnp.full_like(herr, 0.6),
    ], -1)


def make_reserve_divert_policy(cfg: EnvConfig):
    """Observation-only L1 baseline: primary if feasible, best gate otherwise.

    The controller deliberately receives no ``EnvState``. It reads the primary
    heading and the resource margins/body-frame gate vectors already present in
    ``ResourceObservation-v1`` and still emits the same three flight controls.
    """
    if not cfg.resource.enabled:
        raise ValueError("reserve-divert requires resource-world-v1/endurance")
    base = 14 if cfg.obs_edge_features else 10

    def reserve_divert(obs, key):
        del key
        resource = obs.ego[:, base:base + cfg.resource.observation_dim]
        primary_margin = resource[:, 3]
        gates = resource[:, 6:].reshape(cfg.n_blue, 2, 7)
        margins = jnp.where(gates[..., 6] > 0.5, gates[..., 5], -jnp.inf)
        best = jnp.argmax(margins, axis=-1)
        row = jnp.arange(cfg.n_blue)
        gate_error = jnp.arctan2(gates[row, best, 1], gates[row, best, 0])
        primary_error = jnp.arctan2(obs.ego[:, 4], obs.ego[:, 5])
        heading_error = jnp.where(primary_margin >= 0.0, primary_error, gate_error)
        return jnp.stack([
            jnp.clip(2.0 * heading_error, -1.0, 1.0),
            jnp.zeros_like(heading_error),
            jnp.full_like(heading_error, 0.6),
        ], axis=-1)

    return reserve_divert


def make_weather_conservative_policy(cfg: EnvConfig):
    """Observation-only wind correction with turbulence/density conservatism.

    It consumes exactly the six local actor weather features: body-axis wind,
    turbulence magnitude, density estimate, and uncertainty. It never sees the
    privileged profile, true gust state, or future values.
    """
    if not cfg.weather.enabled:
        raise ValueError("weather-conservative requires the vehicle-weather model")
    base = (14 if cfg.obs_edge_features else 10) + cfg.resource.observation_dim

    def weather_conservative(obs, key):
        del key
        local = obs.ego[:, base:base + cfg.weather.observation_dim]
        wind_forward = local[:, 0] * 100.0
        wind_left = local[:, 1] * 100.0
        wind_up = local[:, 2] * 100.0
        turbulence = local[:, 3] * 50.0
        density = local[:, 4]
        uncertainty = local[:, 5] * 50.0
        objective_error = jnp.arctan2(obs.ego[:, 4], obs.ego[:, 5])
        crab = -jnp.arctan2(wind_left, jnp.maximum(cfg.airframe.v_init + wind_forward, 30.0))
        bank = jnp.clip(2.0 * (objective_error + crab), -0.8, 0.8)
        vertical = jnp.clip(-wind_up / jnp.maximum(cfg.airframe.roc_max, 1.0), -0.5, 0.5)
        demand = jnp.clip((turbulence + uncertainty) / 25.0 + (1.0 - density), 0.0, 1.0)
        throttle = jnp.clip(0.55 - 0.25 * demand, -1.0, 1.0)
        return jnp.stack([bank, vertical, throttle], axis=-1)

    return weather_conservative


BASELINE_POLICIES = {"direct": direct_route_policy, "avoid_nap": avoid_nap_policy}


def baseline_policies(cfg: EnvConfig) -> dict:
    """Reference controllers for ``cfg``: legacy pair, plus reserve-divert in L1."""
    pols = dict(BASELINE_POLICIES)
    if cfg.resource.enabled:
        pols["reserve_divert"] = make_reserve_divert_policy(cfg)
    if cfg.weather.enabled:
        pols["weather_conservative"] = make_weather_conservative_policy(cfg)
    return pols


def baseline(env: NaigosEnv, n_worlds: int, key) -> dict:
    """Reference controllers: the naive direct route and a competent
    hand-written avoid-plus-nap-of-the-earth heuristic (plus reserve-divert in
    L1). Use the same survival rules as policy evaluation, including the
    baseline stall check and L1's exclusive terminal outcomes."""
    out = {}
    for name, pol in baseline_policies(env.cfg).items():
        run_fn = jax.jit(lambda ks: _metrics_only(jax.vmap(lambda k2: env.rollout(k2, pol))(ks), env.cfg))
        final, traj = run_fn(jax.random.split(key, n_worlds))
        m = {
            **_outcome_metrics(final, traj, n_worlds, env.cfg.n_blue),
            **_exposure_metrics(traj, final, n_worlds, env.cfg.n_blue),
        }
        out.update({f"{name}_{k}": v for k, v in m.items()})
    return out


# --- route-geometry evaluation (next-steps.md E-3 / E-6) ---------------------

ROUTE_EVAL_PROTOCOL = "naigos-route-eval-v1"
ROUTE_EVAL_FILENAME = "route_eval.json"
# the scalars copied into history.json rows, per split, as route_<split>_<metric>
ROUTE_HISTORY_METRICS = ("survival_rate", "objective_rate", "shootdown_rate", "terrain_rate", "bounds_rate",
                         "timeout_rate", "exposure_early")


class RouteBankOverlap(ValueError):
    """A training seed falls inside the route bank's reserved seed ranges. Refused."""


def assert_route_bank_disjoint(training_seeds, rows=None) -> None:
    """Refuse if any training seed is a route-bank scenario seed or in its reserved range.

    Geometry disjointness is enforced by `config.route_protocol_problems`; this
    is the seed half. A run seeded inside a reserved range is refused even when
    it misses every current scenario, because the next bank version draws from
    the same range.
    """
    rows = env_config.route_bank() if rows is None else rows
    seeds = {int(s) for s in training_seeds}
    hits = sorted(s for s in seeds if s in {r.seed for r in rows})
    reserved = sorted(
        s for s in seeds
        for base in env_config.ROUTE_BANK_SEED_BASE.values()
        if base <= s < base + env_config.ROUTE_BANK_SEED_SPAN
    )
    bad = sorted(set(hits) | set(reserved))
    if bad:
        raise RouteBankOverlap(
            f"training seeds {bad} fall in the route bank's reserved seed ranges "
            f"{env_config.ROUTE_BANK_SEED_BASE} (+{env_config.ROUTE_BANK_SEED_SPAN}); the held-out "
            "evaluation would share episodes with training"
        )


def route_protocol(env_cfg: EnvConfig) -> dict:
    """What the route evaluation holds out, and what it still shares with training.

    Written at the head of route_eval.json so the file says what its numbers
    mean. The prose version is docs/route-generalization.md.
    """
    J = env_cfg.route_bearing_jitter_deg
    if env_cfg.route_mode == "legacy":
        train_geometry = {"west_east": [0.0, 0.0]}  # the legacy placement: due east only
    else:
        train_geometry = {
            f: [env_config.TRAIN_ROUTE_CENTERS_DEG[f] - J, env_config.TRAIN_ROUTE_CENTERS_DEG[f] + J]
            for f in env_cfg.route_train_families
        }
    return {
        "protocol": ROUTE_EVAL_PROTOCOL,
        "bank": env_config.ROUTE_BANK_VERSION,
        "bank_sha256": env_config.ROUTE_BANK_V1_SHA256,
        "training_route_mode": env_cfg.route_mode,
        "training_bearing_sectors_deg": train_geometry,
        "heldout_bearing_centres_deg": {k: list(v) for k, v in env_config.HELDOUT_ROUTE_CENTERS_DEG.items()},
        "sector_guard_deg": env_config.ROUTE_SECTOR_GUARD_DEG,
        "seed_ranges": {k: [v, v + env_config.ROUTE_BANK_SEED_SPAN] for k, v in env_config.ROUTE_BANK_SEED_BASE.items()},
        "held_out": [
            "route bearing: heldout scenarios fly bearings no training sector reaches (guard above)",
            "scenario seeds: reserved ranges no training run may use",
        ],
        "shared_with_training": [
            "theatre DEM (or the synthetic terrain generator), grid and play-box rule",
            "threat generator: kinds, spawn weights, corridor scatter, count",
            "scripted red policy and the current red curriculum level",
            "start/objective construction rule, cross-track offset law, altitudes",
            "airframe, detection, reward and constraint definitions",
        ],
    }


def _route_bank_inputs(rows):
    keys = jnp.stack([jax.random.PRNGKey(r.seed) for r in rows])
    routes = jnp.array([[np.deg2rad(r.bearing_deg), r.family_id] for r in rows], dtype=jnp.float32)
    return keys, routes


def _family_metrics(final, traj, rows, n_blue: int) -> dict:
    """Aggregate plus per-family `rollout_metrics` over one set of scenarios."""
    out = {
        "n_scenarios": len(rows),
        "aggregate": rollout_metrics(final, traj, len(rows), n_blue),
        "by_family": {},
    }
    present = {r.family for r in rows}
    for fam in (f for f in env_config.ROUTE_FAMILY_NAMES if f in present):
        idx = np.array([i for i, r in enumerate(rows) if r.family == fam])
        f_fin = jax.tree.map(lambda a: a[idx], final)
        f_traj = jax.tree.map(lambda a: a[idx], traj)
        out["by_family"][fam] = {"n_scenarios": int(len(idx)), **rollout_metrics(f_fin, f_traj, len(idx), n_blue)}
    return out


def evaluate_route_bank(
    env: NaigosEnv,
    policy,
    *,
    use_cbf: bool = False,
    red_scales=None,
    training_seeds=(),
    splits: tuple[str, ...] = ("heldout", "train_geometry"),
    recording: trec.RecordingConfig | None = None,
    record_policy=None,
    record_index: str | Path | None = None,
) -> dict:
    """Play the frozen route bank and report each split by route family.

    `recording` (opt-in, needs `record_policy`, a `trajectory_recording.policy_record`)
    writes one dataset per bank scenario: a dataset has one route and one seed.

    `policy(obs, key) -> action`; use `greedy_policy(actor_params, cfg)` for a
    learner. Every scenario is fixed by its (bearing, seed), so the result is a
    deterministic function of the policy and the env config -- the same numbers
    on every call. `train_geometry` is the in-distribution reference (training
    sectors, unseen seeds); the gap between it and `heldout` is the route
    generalization number, and only that gap is free of the seed effect.
    """
    rows_all = env_config.route_bank()
    assert_route_bank_disjoint(training_seeds, rows_all)
    rows = [r for r in rows_all if r.split in splits]
    keys, routes = _route_bank_inputs(rows)
    scales = red_scales_from_cfg(env.cfg) if red_scales is None else red_scales
    record = trec.is_recording(recording)
    if record and record_policy is None:
        raise trec.RecordingError("recording the route bank needs record_policy")
    if hasattr(policy, "_actor_params") and getattr(policy, "_policy_cfg", None) == env.cfg:
        route_fn = _get_route_eval_fn(
            env,
            use_cbf=use_cbf,
            policy_family=policy._policy_family,
            policy_version=policy._policy_version,
            record=record,
        )
        final, traj = route_fn(policy._actor_params, keys, routes, scales)
    else:
        afilter = None
        if use_cbf:
            from .cbf import CBFConfig, make_policy_filter

            afilter = make_policy_filter(CBFConfig(), env.cfg, urban_surface=env.urban_surface)
        def run_fn(ks, rs, sc):
            out = jax.vmap(
                lambda k, r: env.rollout(k, policy, action_filter=afilter, route=r, record=record, red_scales=sc)
            )(ks, rs)
            return out if record else _metrics_only(out, env.cfg)

        final, traj = jax.jit(run_fn)(keys, routes, scales)
    final, traj = jax.device_get((final, traj))
    if record:
        evidence = traj.pop("evidence")
        for i, row in enumerate(rows):
            trec.record_rollouts(
                recording, env, jax.tree.map(lambda a: a[i:i + 1], evidence),
                label=f"route-{row.scenario_id}", seed=row.seed, policy=record_policy, route=routes[i],
                index_path=record_index, scenario=f"route-bank/{env_config.ROUTE_BANK_VERSION}/{row.scenario_id}",
                collection={"bank": env_config.ROUTE_BANK_VERSION, "split": row.split, "use_cbf": bool(use_cbf)},
            )
    result: dict = {
        "protocol": ROUTE_EVAL_PROTOCOL,
        "bank": env_config.ROUTE_BANK_VERSION,
        "bank_sha256": env_config.ROUTE_BANK_V1_SHA256,
    }
    for split in splits:
        idx = np.array([i for i, r in enumerate(rows) if r.split == split])
        sub = [rows[i] for i in idx]
        result[split] = _family_metrics(
            jax.tree.map(lambda a: a[idx], final), jax.tree.map(lambda a: a[idx], traj), sub, env.cfg.n_blue
        )
    if "heldout" in result and "train_geometry" in result:
        a, b = result["train_geometry"]["aggregate"], result["heldout"]["aggregate"]
        result["generalization_gap"] = {k: a[k] - b[k] for k in ROUTE_HISTORY_METRICS}
    return result


def route_history_scalars(result: dict) -> dict:
    """The flat `route_<split>_<metric>` scalars a history row carries."""
    return {
        f"route_{split}_{k}": result[split]["aggregate"][k]
        for split in ("heldout", "train_geometry") if split in result
        for k in ROUTE_HISTORY_METRICS
    }


RESOURCE_EVAL_PROTOCOL = "naigos-resource-eval-v1"


def evaluate_resource_bank(
    env: NaigosEnv,
    policy,
    *,
    training_seeds=(),
    splits: tuple[str, ...] = ("heldout", "train_reference"),
    weights: RewardWeights | None = None,
    recording: trec.RecordingConfig | None = None,
    record_policy=None,
    record_index: str | Path | None = None,
) -> dict:
    """Play the frozen resource bank (L1) and report each split by combination.

    `recording` (opt-in, needs `record_policy`) writes one dataset per scenario,
    each under that scenario's realized resource configuration.

    Every row fixes its master seed, route and all resource parameters, so the
    result is a deterministic function of the policy and the base environment.
    Refuses training seeds inside the reserved ranges, records the bank and
    base-environment digests, checks each scenario's provenance, and runs the
    independent NumPy resource verifier (fuel, outcomes, observation, reward,
    CMDP cost, latent constancy and sampled ranges) over every episode.

    ponytail: one jit per scenario (the realized resource config is static);
    10 compiles per bank. Batch by config only if bank evaluation gets hot.
    """
    from ..env.resource_bank import (
        assert_resource_bank_disjoint,
        base_config_digest,
        config_for_scenario,
        provenance_problems,
        resource_bank,
        resource_protocol,
    )
    from . import reward as reward_mod
    from . import verifier

    if not env.cfg.resource.enabled:
        raise ValueError("evaluate_resource_bank requires resource-world-v1/endurance")
    assert_resource_bank_disjoint(training_seeds)
    weights = weights or RewardWeights()
    record = trec.is_recording(recording)
    if record and record_policy is None:
        raise trec.RecordingError("recording the resource bank needs record_policy")
    one = lambda a: np.asarray(a)[None]  # noqa: E731
    hmap = env.fixed_hmap
    base_digest = base_config_digest(env.cfg, hmap)
    result: dict = {"protocol": RESOURCE_EVAL_PROTOCOL, **resource_protocol(base_digest), "problems": []}

    for split in splits:
        finals, trajs, by_combination = [], [], {}
        for row in resource_bank(split):
            cfg = config_for_scenario(env.cfg, row)
            sub = NaigosEnv(
                cfg, hmap=hmap, red_policy=env.red_policy,
                urban_obstacles=env.urban_obstacles,
                env_origin_utm_m=env.env_origin_utm_m,
            )
            result["problems"] += provenance_problems(cfg, row, base_digest, hmap)
            key = jax.random.PRNGKey(row.seed)
            route = jnp.array([np.deg2rad(row.bearing_deg), row.family_id], dtype=jnp.float32)
            start = np.asarray(sub.reset_route(jax.random.split(key)[0], route)[0].air.pos)
            final, traj = jax.device_get(
                jax.jit(lambda k, r: sub.rollout(k, policy, route=r, record=record))(key, route)
            )
            if record:
                trec.record_rollouts(
                    recording, sub, jax.tree.map(one, traj.pop("evidence")), label=f"resource-{row.scenario_id}",
                    seed=row.seed, policy=record_policy, route=route, index_path=record_index,
                    scenario=f"resource-bank/{row.scenario_id}",
                    collection={"split": row.split, "combination": row.combination},
                )
            terms = traj["terms"]
            timeout = traj["outcome"] == resource_mod.OUTCOME_TIMEOUT
            first_timeout = timeout & ~jnp.concatenate([jnp.zeros_like(timeout[:1]), timeout[:-1]])
            report = verifier.verify_resource_trace(
                cfg, traj, start=start, weights=dataclasses.asdict(weights),
                reward=np.asarray(reward_mod.compute(terms, weights, timed_out=first_timeout)),
                cost=np.asarray(reward_mod.constraint_cost(terms)),
            )
            f1, t1 = jax.tree.map(one, final), jax.tree.map(one, traj)
            finals.append(f1)
            # the verifier above needed the full trace; the aggregate does not
            trajs.append(_metrics_only((f1, t1), cfg)[1])
            by_combination[row.combination] = {
                "scenario_id": row.scenario_id,
                "seed": row.seed,
                **rollout_metrics(f1, t1, 1, cfg.n_blue),
                "verification": {"ok": report.ok, "mismatches": report.mismatches[:20],
                                 "total_cost": report.total_cost},
            }
        cat = lambda *a: np.concatenate(a, axis=0)  # noqa: E731
        result[split] = {
            "n_scenarios": len(by_combination),
            "aggregate": rollout_metrics(
                jax.tree.map(cat, *finals), jax.tree.map(cat, *trajs), len(finals), env.cfg.n_blue
            ),
            "by_combination": by_combination,
        }
    result["verified"] = not result["problems"] and all(
        c["verification"]["ok"] for s in splits for c in result[s]["by_combination"].values()
    )
    return result


def run(
    env_cfg: EnvConfig | None = None,
    ppo_cfg: PPOConfig | None = None,
    train_cfg: TrainConfig | None = None,
    hmap=None,
    meta: dict | None = None,
    on_persist: Callable[[], None] | None = None,
    resume_from: str | Path | None = None,
    on_progress: Callable[[dict], None] | None = None,
    red_curriculum: RedCurriculum | None = None,
    urban_obstacles=None,
    env_origin_utm_m=None,
):
    """Train (see `_run`), optionally recording the PPO collector's rollouts.

    Recording is `train_cfg.recording`; it is off by default. Datasets are
    finalized only if training returns normally. Any exception leaves every open
    dataset partial (no `manifest.json`) and listed as incomplete in
    `<out_dir>/trajectory_index.json`, then propagates.
    """
    recorders: list = []
    try:
        result = _run(
            env_cfg, ppo_cfg, train_cfg, hmap, meta, on_persist, resume_from, on_progress, red_curriculum,
            urban_obstacles, env_origin_utm_m,
            _recorders=recorders,
        )
    except BaseException:
        for r in recorders:
            r.close(False)
        raise
    for r in recorders:
        r.close(True)
    return result


def _run(
    env_cfg: EnvConfig | None = None,
    ppo_cfg: PPOConfig | None = None,
    train_cfg: TrainConfig | None = None,
    hmap=None,
    meta: dict | None = None,
    on_persist: Callable[[], None] | None = None,
    resume_from: str | Path | None = None,
    on_progress: Callable[[dict], None] | None = None,
    red_curriculum: RedCurriculum | None = None,
    urban_obstacles=None,
    env_origin_utm_m=None,
    _recorders: list | None = None,
):
    """Train, and record what it cost.

    `meta`, when given, is written once as an immutable `run.json` (see
    `runmeta.write_metadata`); a second run whose specification differs is
    refused rather than allowed to overwrite it. `on_persist` is called after
    every `history.json`, `perf.json` and checkpoint write -- a Modal Volume
    needs an explicit `commit()`, and without one a six-hour run that hits its
    timeout leaves nothing behind at all. `on_progress` receives the same
    moments as a dict, so a caller can keep a status manifest current without
    the loop knowing what a manifest is.

    `resume_from` is a checkpoint path. Resuming does NOT re-seed, re-baseline
    or reset the curricula: the RNG key, both optimizer states, the multiplier's
    optimizer state, the curriculum level, the measured rates that drive both
    curricula and the accumulated history all come off the checkpoint, so the
    continued run is the same sample path the interrupted one was on. The caller
    is responsible for having decided the resume is legitimate --
    `runmeta.resume_compatibility` and `checkpoint.curriculum_compatibility` are
    the checks, and `scripts/modal_runs.py resume` is where they are applied.

    `red_curriculum` overrides the default `RedCurriculum()`. Pass
    `RedCurriculum.legacy()` to get the pre-smoothing rule, in which a single
    evaluation moves the difficulty level. Whatever is passed is what the
    checkpoint records, so `checkpoint.curriculum_compatibility` still refuses a
    resume that would splice two different curricula into one history.
    """
    if train_cfg is not None and train_cfg.curriculum_resume not in ("strict", "reset"):
        raise CurriculumError(
            f"curriculum_resume must be 'strict' or 'reset', got "
            f"{train_cfg.curriculum_resume!r}"
        )
    env_cfg = env_cfg or EnvConfig()
    ppo_cfg = ppo_cfg or PPOConfig()
    train_cfg = train_cfg or TrainConfig()
    policy_spec = policies.get_policy_spec(
        env_cfg,
        family=ppo_cfg.policy_family,
        version=ppo_cfg.policy_version,
    )
    urban_digest = None
    if env_cfg.urban.enabled:
        if urban_obstacles is None:
            raise ValueError("urban training requires the explicitly validated obstacle artifact")
        urban_digest = urban_obstacles.hashes.content_sha256
    plateau = train_cfg.plateau
    if plateau is not None and plateau.min_evaluations < 1:
        raise CurriculumError(f"plateau.min_evaluations must be at least 1, got {plateau.min_evaluations}")
    plateau_hit: str | None = None  # set once the predicate fires; the NEXT iteration is the last

    out = Path(train_cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def persist(progress: dict | None = None):
        if progress is not None and on_progress is not None:
            try:
                on_progress(progress)
            except Exception as e:  # pragma: no cover - remote storage dependent
                print(f"[progress] FAILED: {e!r}")
        if on_persist is None:
            return
        try:
            on_persist()
        except Exception as e:  # pragma: no cover - remote storage dependent
            # Never lose the training run to a storage error; the next call
            # retries, and `verify_run_dir` catches a truncated result later.
            print(f"[persist] FAILED: {e!r}")

    dev = device_report()
    print(
        f"[device] jax {dev['jax']} backend={dev['platform']} "
        f"x{dev['device_count']} {', '.join(dev['devices']) or 'unknown'}"
    )
    if meta is not None:
        meta_config = {
            **(meta.get("config") or {}),
            "policy_family": policy_spec.family.value,
            "policy_version": policy_spec.version,
            "recurrent_seq_len": int(ppo_cfg.recurrent_seq_len),
        }
        if env_cfg.resource.enabled:
            from ..env.resource_bank import assert_resource_bank_disjoint, base_config_digest, resource_protocol

            assert_resource_bank_disjoint([train_cfg.seed])
            meta_config.update(
                environment_model_id=env_cfg.resource.model,
                observation_schema_id=ckpt.RESOURCE_OBSERVATION_SCHEMA,
                resource_config=dataclasses.asdict(env_cfg.resource),
                resource_bank=resource_protocol(base_config_digest(env_cfg, hmap)),
            )
        if env_cfg.weather.enabled or env_cfg.mission.enabled or env_cfg.urban.enabled:
            identity = ckpt.environment_identity_record(
                env_cfg,
                urban_obstacle_digest=urban_digest,
                code_commit=((meta.get("code") or {}).get("commit")),
                code_dirty=((meta.get("code") or {}).get("dirty")),
            )
            identity["policy_family"] = f"{policy_spec.family.value}@{policy_spec.version}"
            meta_config.update(
                environment_model_id=env_cfg.environment_model_id,
                observation_schema_id=ckpt.observation_schema_for_cfg(env_cfg),
                actor_schema_id=ckpt.actor_schema_for_cfg(env_cfg),
                environment_identity=identity,
            )
        meta = {
            **meta,
            "config": meta_config,
            "runtime": {**(meta.get("runtime") or {}), **dev},
        }
        meta, fresh = runmeta.write_metadata(out, meta)
        print(f"[run] {'wrote' if fresh else 'matched existing'} {out / runmeta.META_FILENAME}")
        persist()

    steps_per_iter = ppo_cfg.n_envs * ppo_cfg.n_steps
    perf = {
        "device": dev,
        "n_envs": ppo_cfg.n_envs,
        "n_steps": ppo_cfg.n_steps,
        "n_blue": env_cfg.n_blue,
        "policy_family": policy_spec.family.value,
        "policy_version": policy_spec.version,
        "policy_parameter_count": policy_spec.parameter_count,
        "policy_spec_sha256": policy_spec.sha256,
        "environment_model_id": env_cfg.environment_model_id,
        "env_steps_per_iteration": steps_per_iter,
        "agent_steps_per_iteration": steps_per_iter * env_cfg.n_blue,
    }
    compile_s: list[float] = []  # iteration 1, then one entry per jit rebuild
    steady_s: list[float] = []  # every iteration that did not recompile
    recompiled = True  # iteration 1 always pays for compilation

    # Filled in below if this is a resume. Everything a resumed run writes is
    # stamped with it, because a `perf.json` whose timings cover only the second
    # half of a run must not read as the timings of the whole run.
    resume_info: dict = {"resumed": False}
    wall_offset = 0.0

    def perf_snapshot(wall_s: float) -> dict:
        # The median over the last 50 steady iterations, not the mean over all
        # of them: a single stall (eval, checkpoint write, a noisy neighbour on
        # a shared host) would otherwise set the reported throughput.
        window = steady_s[-50:]
        med = float(np.median(window)) if window else None
        peak = peak_memory_bytes()
        return {
            **perf,
            **resume_info,
            "wall_s": round(wall_s, 1),
            "first_iteration_s": round(compile_s[0], 3) if compile_s else None,
            "recompiles": max(len(compile_s) - 1, 0),
            "recompile_s_total": round(sum(compile_s[1:]), 2),
            "recompile_s_mean": round(float(np.mean(compile_s[1:])), 3) if len(compile_s) > 1 else None,
            "iterations_timed": len(steady_s),
            "steady_iteration_s_median": round(med, 4) if med else None,
            "steady_iteration_s_p90": (
                round(float(np.percentile(window, 90)), 4) if window else None
            ),
            "env_steps_per_s": round(steps_per_iter / med, 1) if med else None,
            "agent_steps_per_s": round(steps_per_iter * env_cfg.n_blue / med, 1) if med else None,
            "peak_mem_bytes": peak,
            "peak_mem_mb": round(peak / 2**20, 1) if peak is not None else None,
        }

    red_cur = red_curriculum or RedCurriculum()
    rew_cur = RewardCurriculum()
    base_w = RewardWeights()

    level = 0.0
    shootdown_rate = 1.0
    survival_rate = 0.0
    start_iter = 0
    # The smoothing state. On a fresh run it is empty, so the level cannot move
    # until `red_cur.min_evaluations` evaluations have been observed.
    cstate = red_cur.initial_state(level)

    blob = ckpt.load(resume_from) if resume_from is not None else None
    if blob is not None:
        ckpt.require_resume_compatible(
            blob, env_cfg, ppo_cfg, policy_spec, resume_from,
            urban_obstacle_digest=urban_digest,
        )
        rec = blob["recovery"]
        # Restore the curriculum state BEFORE building the env, because the env
        # is a function of the red level and the reward weights are a function
        # of the measured shootdown rate. Rebuilding either from its iteration-1
        # default and then loading parameters into it would resume the policy
        # into a different task.
        level = float(rec["red_level"])
        shootdown_rate = float(rec["shootdown_rate"])
        survival_rate = float(rec["survival_rate"])
        start_iter = int(rec["iteration"])
        wall_offset = float(rec.get("wall_s") or 0.0)

    cfg = red_cur.apply(env_cfg, level)
    current_red_scales = red_scales_from_cfg(cfg)
    env = NaigosEnv(
        cfg, hmap=hmap, urban_obstacles=urban_obstacles,
        env_origin_utm_m=env_origin_utm_m,
    )
    loss_rate = max(shootdown_rate, 1.0 - survival_rate)
    objective_rate = survival_rate
    weights, sw, ew = rew_cur.weights_for(
        base_w, shootdown_rate, loss_rate=loss_rate, objective_rate=objective_rate
    )

    # `k_init` is derived from the seed the same way on a fresh run and on a
    # resume, so the learner a resume grafts onto is structurally the learner the
    # original run built. The key chain itself is then replaced wholesale below.
    key = jax.random.PRNGKey(train_cfg.seed)
    key, k_init, k_base = jax.random.split(key, 3)
    _, sample_obs = env.reset(k_init)
    learner = init_learner(k_init, cfg, ppo_cfg, sample_obs)

    route_log: dict | None = None
    if train_cfg.route_eval:
        assert_route_bank_disjoint([train_cfg.seed])
        route_log = {"protocol": route_protocol(env_cfg), "evaluations": []}
        prior = out / ROUTE_EVAL_FILENAME
        if blob is not None and prior.exists():
            # Same rule as history.json: the file may be ahead of the checkpoint,
            # and rows past it are about to be produced again.
            old = json.loads(prior.read_text())
            if old.get("protocol") != route_log["protocol"]:
                raise ValueError(f"{prior} records a different route protocol; refusing to append to it")
            route_log["evaluations"] = [e for e in old.get("evaluations", []) if e["iter"] <= start_iter]

    def route_eval_row(it: int, phase: str, policy_name: str, policy) -> dict:
        res = evaluate_route_bank(
            env, policy, use_cbf=train_cfg.use_cbf and policy_name == "learner",
            red_scales=current_red_scales,
            training_seeds=[train_cfg.seed],
        )
        row = {"iter": it, "phase": phase, "policy": policy_name, "red_level": level, **res}
        if train_cfg.route_eval_context is not None:
            row["context"] = dict(train_cfg.route_eval_context)
        route_log["evaluations"].append(row)
        runmeta.write_json(out / ROUTE_EVAL_FILENAME, route_log)
        return res

    if blob is None:
        base = baseline(env, train_cfg.eval_worlds, k_base)
        history = [{"iter": 0, "phase": "baseline", **base}]
        if route_log is not None:
            for tag, pol in BASELINE_POLICIES.items():
                res = route_eval_row(0, "baseline", tag, pol)
                history[0].update({f"{tag}_{k}": v for k, v in route_history_scalars(res).items()})
        for tag in ("direct", "avoid_nap"):
            print(
                f"[baseline {tag:9s} @ level 0] surv {base[tag+'_survival_rate']:.3f} "
                f"obj {base[tag+'_objective_rate']:.3f} shot {base[tag+'_shootdown_rate']:.3f} "
                f"exp_early {base[tag+'_exposure_early']:.3f}"
            )
    else:
        learner = ckpt.restore_learner(
            learner, blob, expected_policy=policy_spec
        )
        key = ckpt.restore_key(blob)
        # The checkpoint's history, not the one on disk. `history.json` is
        # rewritten at every eval boundary and checkpoints are less frequent, so
        # the file can be AHEAD of the checkpoint -- those iterations are about
        # to be executed again, and keeping their old rows would leave the curve
        # non-monotonic and double-counted.
        history = list(rec["history"])
        cstate = _resume_curriculum_state(
            history, red_cur, level, rec, resume_from, train_cfg.curriculum_resume
        )
        chain = list(rec.get("resumed_from") or [])
        chain.append({
            "checkpoint": Path(resume_from).name,
            "from_iteration": start_iter,
            "at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "commit": ((meta or {}).get("code") or {}).get("commit"),
        })
        resume_info = {
            "resumed": True,
            "resumed_from_iteration": start_iter,
            "resume_chain": chain,
            "segment_first_iteration": start_iter + 1,
        }
        print(
            f"[resume] {Path(resume_from).name}: continuing at iteration {start_iter + 1} "
            f"of {train_cfg.iterations}, red level {level:.2f}, "
            f"shootdown {shootdown_rate:.3f}, {len(history)} history rows carried forward"
        )
        sm = red_cur.smoothed(cstate)
        print(
            f"[resume] curriculum: {red_cur.smoothing} smoothing over "
            f"{red_cur.evidence_n(cstate)} evaluation(s), smoothed survival "
            f"{'unmeasured' if sm is None else format(sm, '.3f')}, "
            f"{cstate.n_since_change} since the level last moved "
            f"(min {red_cur.min_evaluations} to move again)"
        )
        if start_iter >= train_cfg.iterations:
            print(
                f"[resume] the checkpoint is already at iteration {start_iter} of "
                f"{train_cfg.iterations}: nothing to continue."
            )
            return learner, history
        if plateau is not None and plateau_reason(history, plateau.red_level, plateau.min_evaluations):
            print(f"[resume] the checkpoint's history is already at its plateau (iteration {start_iter}): "
                  "nothing to continue.")
            return learner, history

    def fresh_rollout(env, it, red_scales=None):
        # Keyed on (seed, iteration) and kept off the main key chain, so a resume
        # is reproducible and draws the same per-iteration keys as the original.
        return init_rollout(
            env, ppo_cfg, jax.random.fold_in(jax.random.PRNGKey(train_cfg.seed), it), red_scales
        )

    # Opt-in trajectory recording. A resumed run's rollout is re-initialised
    # (below), so its in-flight episodes cannot continue the interrupted
    # process's: begin_segment starts new shards instead of pretending they do.
    recorder = None
    if trec.is_recording(train_cfg.recording):
        recorder = trec.TrainingRecorder(
            train_cfg.recording, env, out_dir=out, seed=train_cfg.seed, n_envs=ppo_cfg.n_envs,
            n_steps=ppo_cfg.n_steps, resumed=blob is not None,
            policy=trec.policy_record(
                "online-learner", env_cfg, family=ppo_cfg.policy_family, version=ppo_cfg.policy_version,
                recurrent_seq_len=int(ppo_cfg.recurrent_seq_len),
            ),
        )
        if _recorders is not None:
            _recorders.append(recorder)
        recorder.begin_segment(level, "resume" if blob is not None else "start")

    train_weights = weights
    weights_arr = weights_to_array(weights)
    train_step = jax.jit(make_train(env, ppo_cfg, weights, record=recorder is not None))
    # On --resume the rollout is re-initialised, not checkpointed.
    # Checkpoints save the optimizer and loss counts but not the flights in progress.
    # After --resume, new flights start, so results will not exactly match an
    # uninterrupted run.
    rollout = fresh_rollout(env, start_iter)
    t0 = time.time() - wall_offset

    for it in range(start_iter + 1, train_cfg.iterations + 1):
        key, k_step = jax.random.split(key)
        t_it = time.perf_counter()
        # The first step is slow because JAX compiles it (XLA). The first evaluation
        # compiles separately, outside this timer.
        step_out = train_step(learner, rollout, k_step, weights_arr)
        learner, rollout, metrics = step_out[:3]
        # JAX dispatch is asynchronous, so the iteration is not over until a
        # value is pulled back to the host. This conversion is that sync point,
        # which is why the timer closes after it and not before.
        metrics = {k: float(v) for k, v in metrics.items()}
        it_s = time.perf_counter() - t_it
        if recorder is not None:
            recorder.ingest(step_out[3], it)  # host transfer + file I/O, outside the timed step
        if recompiled:
            compile_s.append(it_s)
            recompiled = False
            if it == 1:
                print(f"[compile] first iteration {it_s:.1f} s (XLA compile + one step)")
        else:
            steady_s.append(it_s)

        # The final iteration always evaluates, so `history.json` ends at the
        # iteration the run claims to have reached. Without it a completed run
        # and one that stopped after its last eval boundary look identical.
        last = it == train_cfg.iterations or plateau_hit is not None
        if it % train_cfg.eval_every == 0 or it == 1 or last:
            key, k_eval = jax.random.split(key)
            ev = evaluate(
                env, learner.actor.params, train_cfg.eval_worlds, k_eval,
                train_cfg.use_cbf,
                red_scales=current_red_scales,
                policy_family=ppo_cfg.policy_family,
                policy_version=ppo_cfg.policy_version,
            )
            # Drive both curricula from the standalone (unfiltered) policy so an
            # evaluation-time CBF crutch cannot falsely promote an unsafe policy.
            if train_cfg.use_cbf:
                ev_cur = evaluate(
                    env, learner.actor.params, train_cfg.eval_worlds, k_eval,
                    use_cbf=False,
                    red_scales=current_red_scales,
                    policy_family=ppo_cfg.policy_family,
                    policy_version=ppo_cfg.policy_version,
                )
                ev = {
                    **ev,
                    "standalone_survival_rate": ev_cur["survival_rate"],
                    "standalone_objective_rate": ev_cur["objective_rate"],
                    "standalone_shootdown_rate": ev_cur["shootdown_rate"],
                }
            else:
                ev_cur = ev
            shootdown_rate = ev_cur["shootdown_rate"]
            survival_rate = ev_cur["survival_rate"]
            objective_rate = ev_cur["objective_rate"]
            loss_rate = min(
                1.0,
                ev_cur.get("shootdown_rate", 0.0)
                + ev_cur.get("terrain_rate", 0.0)
                + ev_cur.get("bounds_rate", 0.0)
                + ev_cur.get("fuel_loss_rate", 0.0)
                + ev_cur.get("building_collision_rate", 0.0),
            )
            if route_log is not None:
                # reported, never fed back: the curricula stay on the training
                # distribution's rates above
                res = route_eval_row(
                    it, "eval", "learner",
                    greedy_policy(
                        learner.actor.params, env.cfg,
                        family=ppo_cfg.policy_family,
                        version=ppo_cfg.policy_version,
                    ),
                )
                ev = {**ev, **route_history_scalars(res)}
                h, g = res["heldout"]["aggregate"], res["train_geometry"]["aggregate"]
                print(
                    f"[route {it:4d}] heldout surv {h['survival_rate']:.3f} obj {h['objective_rate']:.3f} | "
                    f"train-geometry surv {g['survival_rate']:.3f} obj {g['objective_rate']:.3f}"
                )
            # One evaluation, one sample. The curriculum is ticked on its own
            # period below; folding the measurement in HERE is what stops a tick
            # that happens to fall between evaluations from counting the same
            # measurement twice and inflating the evidence behind a promotion.
            cstate = red_cur.observe(cstate, survival_rate, iteration=it)
            snap = perf_snapshot(time.time() - t0)
            row = {
                "iter": it,
                # Every row produced after a resume says so, so a spliced curve
                # is legible as one in the raw file and not only in `perf.json`.
                **({"resumed_from_iteration": start_iter} if resume_info["resumed"] else {}),
                "wall_s": round(time.time() - t0, 1),
                "red_level": level,
                "survival_w": sw,
                "efficiency_w": ew,
                # cost of the run, logged next to the result of the run, so a
                # curve and the throughput that produced it cannot drift apart
                "iter_s": snap["steady_iteration_s_median"],
                "env_steps_per_s": snap["env_steps_per_s"],
                "peak_mem_mb": snap["peak_mem_mb"],
                "recompiles": snap["recompiles"],
                # What the curriculum saw, before any decision it drives. The
                # raw measurement is kept alongside the smoothed one so an audit
                # can tell a real plateau from a window that is merely lagging.
                "curriculum_raw_survival": red_cur.raw(cstate),
                "curriculum_smoothed_survival": red_cur.smoothed(cstate),
                "curriculum_smoothing": red_cur.smoothing,
                "curriculum_window_n": red_cur.evidence_n(cstate),
                "curriculum_evals_total": cstate.n_observations,
                "curriculum_evals_since_change": cstate.n_since_change,
                "curriculum_min_evaluations": int(red_cur.min_evaluations),
                # The recovery carrier: see `curriculum_state_from_history`.
                "curriculum_state": cstate.to_dict(),
                **({"plateau_reason": None} if plateau is not None else {}),
                # When a key is in both, the evaluation value wins. So shootdown_rate is from
                # evaluation, arrival_rate from training, and objective_rate from evaluation.
                **metrics,
                **ev,
            }
            history.append(row)
            med, eps = snap["steady_iteration_s_median"], snap["env_steps_per_s"]
            # iteration 1 has only compiled, so there is no steady-state sample
            # yet; say so rather than printing a nan.
            # Shows "still compiling" until there is a timing sample without compilation,
            # even if the first step has already finished.
            rate = f"{med:.2f} s/it {eps / 1e3:.1f}k env-step/s" if med and eps else "still compiling"
            print(
                f"[{it:4d}] R {metrics['reward']:8.1f} cost {metrics['cost']:6.3f} "
                f"lam {metrics['lambda']:5.2f} | surv {ev['survival_rate']:.3f} "
                f"obj {ev['objective_rate']:.3f} shot {ev['shootdown_rate']:.3f} "
                f"exp_e {ev['exposure_early']:.3f} agl {ev['mean_agl_live']:.0f} terr {ev['terrain_rate']:.3f} "
                f"oob {ev['bounds_rate']:.3f} | red {level:.2f} | {rate}"
            )
            (out / runmeta.HISTORY_FILENAME).write_text(json.dumps(history, indent=2))
            runmeta.write_json(out / runmeta.PERF_FILENAME, snap)
            persist({"last_iteration": it, "iterations_declared": train_cfg.iterations,
                     "event": "eval", **{k: v for k, v in resume_info.items() if k != "resume_chain"}})

        # --- curricula ------------------------------------------------------
        if it % train_cfg.curriculum_every == 0:
            # Promote on MEASURED SURVIVAL, not on (1 - shootdown_rate). BUG
            # FOUND IN TRAINING: those are not the same quantity, and a policy
            # that has swapped being shot down for flying into a ridge has a
            # *low* shootdown rate. The curriculum promoted it to level 0.5,
            # survival collapsed from 0.51 to 0.10, and the run never recovered.
            #
            # Which survival number is thresholded is the second half of that
            # bug. One evaluation of `eval_worlds` worlds has a standard error of
            # several percent, so the default path thresholds a SMOOTHED
            # statistic gated on `min_evaluations`; the single-evaluation rule
            # below is reachable only by asking for it.
            if red_cur.legacy_single_evaluation:
                new_level = red_cur.update(level, survival_rate)
                reason = (
                    "promoted" if new_level > level
                    else "demoted" if new_level < level
                    else "held"
                )
                cstate = dataclasses.replace(cstate, level=new_level, last_reason=reason)
                decision = CurriculumDecision(
                    state=cstate,
                    level_before=level,
                    level_after=new_level,
                    reason=reason,
                    raw_survival=red_cur.raw(cstate),
                    # In legacy mode the statistic IS the last measurement, so
                    # the smoothed column is truthfully the same number.
                    smoothed_survival=red_cur.smoothed(cstate),
                    window_n=red_cur.evidence_n(cstate),
                    n_observations=cstate.n_observations,
                    n_since_change=cstate.n_since_change,
                    min_evaluations=1,
                    smoothing=red_cur.smoothing,
                )
            else:
                decision = red_cur.decide(cstate, iteration=it)
                cstate = decision.state
                new_level = decision.level_after

            tele = decision.telemetry()
            if history and history[-1].get("iter") == it:
                # The evaluation row for this same iteration: the decision and
                # the measurement that drove it belong on one row.
                history[-1].update(tele)
            else:
                # A tick between evaluations still gets a row. Its
                # `curriculum_state` is what a resume reads, so skipping it would
                # lose the decision and the state it left behind.
                history.append({
                    "iter": it,
                    "phase": "curriculum",
                    **({"resumed_from_iteration": start_iter} if resume_info["resumed"] else {}),
                    "wall_s": round(time.time() - t0, 1),
                    "red_level": float(level),
                    **({"plateau_reason": None} if plateau is not None else {}),
                    **tele,
                })
                (out / runmeta.HISTORY_FILENAME).write_text(json.dumps(history, indent=2))
            sm = decision.smoothed_survival
            print(
                f"[curriculum {it:4d}] {decision.reason}: smoothed surv "
                f"{'n/a' if sm is None else format(sm, '.3f')} over "
                f"{decision.window_n} eval(s) ({decision.n_since_change} since the level "
                f"last moved) | red {decision.level_before:.2f} to {decision.level_after:.2f}"
            )

            if plateau is not None and plateau_hit is None:
                plateau_hit = plateau_reason(history, plateau.red_level, plateau.min_evaluations)
                if plateau_hit:
                    print(f"[plateau {it:4d}] {plateau_hit}; the next iteration is the last")

            weights, sw, ew = rew_cur.weights_for(
                base_w, shootdown_rate, loss_rate=loss_rate, objective_rate=objective_rate
            )
            if new_level != level:
                level = new_level
                # The red curriculum's annealed knobs are traced EnvState, not
                # EnvConfig fields `env` closes over (next-steps.md G-4), so a
                # promotion updates both the rollout and `current_red_scales` (used
                # by evaluate() and evaluate_route_bank()) without retracing.
                # Reset CMDP accumulators so easy-level episodes cannot shield
                # losses at the new difficulty level.
                current_red_scales = red_scales_from_cfg(red_cur.apply(env_cfg, level))
                rollout = fresh_rollout(env, it, current_red_scales)
                learner = reset_cost_accum(learner, decay=0.0)
                if recorder is not None:
                    recorder.begin_segment(level, "curriculum-promotion")
            # Reward weights are passed as a traced array into `train_step`, so
            # annealing them never triggers an XLA recompile.
            if weights != train_weights:
                train_weights = weights
                weights_arr = weights_to_array(weights)

        if last and plateau_hit is not None:
            # the last row says why the run ended where it did (null = hit the cap)
            history[-1]["plateau_reason"] = plateau_hit
        if it % train_cfg.checkpoint_every == 0 or last:
            # `key` is saved at the END of the iteration, after every split this
            # iteration performed, so a resume continues the same stream rather
            # than replaying part of it. Everything else needed to continue --
            # both optimizer states, the multiplier's optimizer state, both
            # curricula and the accumulated history -- goes with it; see
            # `naigos/rl/checkpoint.py` for why each one is not optional.
            saved_ckpt = ckpt.save(
                out / f"ckpt_{it:06d}",
                learner=learner,
                key=key,
                iteration=it,
                red_level=level,
                shootdown_rate=shootdown_rate,
                survival_rate=survival_rate,
                survival_w=sw,
                efficiency_w=ew,
                history=history,
                env_cfg=env_cfg,
                ppo_cfg=ppo_cfg,
                red_curriculum=red_cur,
                reward_curriculum=rew_cur,
                reward_weights_base=base_w,
                wall_s=time.time() - t0,
                run_name=(meta or {}).get("run_name"),
                code_commit=((meta or {}).get("code") or {}).get("commit"),
                resumed_from=resume_info.get("resume_chain"),
                urban_obstacle_digest=urban_digest,
                code_dirty=((meta or {}).get("code") or {}).get("dirty"),
            )
            try:
                ckpt.publish_dynamic_checkpoint(
                    saved_ckpt,
                    out,
                    meta={
                        "iter": int(it),
                        "red_level": float(level),
                        "obs_edge_features": bool(env_cfg.obs_edge_features),
                    },
                )
            except Exception as e:  # pragma: no cover - best-effort dynamic pointer
                print(f"[checkpoint] failed to update {out / ckpt.DYNAMIC_POINTER_NAME}: {e!r}")
            persist({"last_iteration": it, "iterations_declared": train_cfg.iterations,
                     "event": "checkpoint"})
        if last:
            break

    (out / runmeta.HISTORY_FILENAME).write_text(json.dumps(history, indent=2))
    final_perf = perf_snapshot(time.time() - t0)
    runmeta.write_json(out / runmeta.PERF_FILENAME, final_perf)
    persist({"last_iteration": it,
             "iterations_declared": train_cfg.iterations, "event": "final"})
    print(
        f"[perf] {final_perf['iterations_timed']} timed iterations, "
        f"median {final_perf['steady_iteration_s_median']} s/it, "
        f"{final_perf['env_steps_per_s']} env-step/s, "
        f"first iteration {final_perf['first_iteration_s']} s, "
        f"{final_perf['recompiles']} recompiles costing {final_perf['recompile_s_total']} s, "
        f"peak device memory {final_perf['peak_mem_mb']} MB"
    )
    return learner, history
