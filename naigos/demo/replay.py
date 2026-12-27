"""Learning-delta demo: replay REAL logged rollouts, untrained vs trained.

Nomos's honesty rule, kept: nothing here is scripted. Both trajectories come out
of `env.rollout` with the same env, the same seeds and the same threat field --
only the actor parameters differ. The untrained side is the freshly initialised
network, not a hand-written strawman.

    python -m naigos.demo.replay --checkpoint runs/theatre1/ckpt_000700

Produces `demo.json` (the raw trajectories + counters) and, if matplotlib is
available, a side-by-side plan view over the DEM with the threat envelopes drawn.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..env import resource as resource_mod
from ..env.flight_env import NaigosEnv
from ..rl.ppo import greedy_policy
from ..rl.train import make_reserve_divert_policy, rollout_metrics
from . import events as demo_events


def direct_route_policy(obs, key):
    """The naive baseline everything is measured against."""
    h = jnp.arctan2(obs.ego[:, 4], obs.ego[:, 5])
    return jnp.stack([jnp.clip(h * 2.0, -1, 1), jnp.zeros_like(h), jnp.full_like(h, 0.6)], -1)


def avoid_nap_policy(obs, key):
    """A competent hand-written heuristic: route around sensed lethal envelopes
    and fly low. Reported alongside the direct route because beating the naive
    baseline is a weak claim and this is the one worth beating -- it currently
    still wins on survival (see next-steps.md E-7)."""
    h = jnp.arctan2(obs.ego[:, 4], obs.ego[:, 5])
    agl = obs.ego[:, 2] * 5000.0
    rng = obs.threats[..., 5] * 90_000.0 + 1e3
    env_r = obs.threats[..., 6] * 90_000.0
    danger = jnp.clip((env_r * 1.8 - rng) / (env_r + 1e-3), 0.0, 1.0) * obs.threat_mask
    push = jnp.sum(-jnp.sign(obs.threats[..., 1]) * danger, axis=-1)
    return jnp.stack([
        jnp.clip(h * 2.0 + 3.0 * push, -1, 1),
        jnp.clip((400.0 - agl) / 300.0, -1, 1),
        jnp.full_like(h, 0.6),
    ], -1)


def _summary(final, traj, cfg):
    if cfg.resource.enabled:
        # Exclusive outcomes: primary completion, safe diversion, timeout and
        # fuel loss are separate, and ordinary survival (primary completion
        # only) never absorbs a diversion or a live timeout.
        n_worlds, n_blue = np.asarray(final.alive).shape
        m = rollout_metrics(final, traj, n_worlds, n_blue)
        outcome = np.asarray(final.resource.outcome)
        count = lambda code: int((outcome == code).sum())  # noqa: E731
        return {
            "survival_rate": m["survival_rate"],
            "objective_rate": m["objective_rate"],
            "primary_completion_rate": m["objective_rate"],
            "safe_diversion_rate": m["diversion_rate"],
            "timeout_rate": m["timeout_rate"],
            "resource_loss_rate": m["fuel_loss_rate"],
            "shootdowns": count(resource_mod.OUTCOME_SHOTDOWN),
            "terrain_losses": count(resource_mod.OUTCOME_TERRAIN),
            "bounds_losses": count(resource_mod.OUTCOME_BOUNDS),
            "mean_detection_prob": m["mean_exposure"],
            "mean_track_quality": m["mean_lock"],
            "mean_min_agl_m": m["mean_min_agl"],
            "cbf_infeasible_rate": m["cbf_infeasible_rate"],
        }
    live = np.asarray(traj["alive"]).astype(np.float32)
    denom = max(live.sum(), 1.0)
    return {
        "survival_rate": float(final.alive.mean()),
        "objective_rate": float(final.reached.mean()),
        "shootdowns": int(np.asarray(traj["terms"].shotdown).sum()),
        "terrain_losses": int(np.asarray(traj["terms"].terrain_violation).sum()),
        "bounds_losses": int(np.asarray(traj["terms"].bounds_violation).sum()),
        "mean_detection_prob": float((np.asarray(traj["terms"].exposure) * live).sum() / denom),
        "mean_track_quality": float((np.asarray(traj["terms"].lock_level) * live).sum() / denom),
        "mean_min_agl_m": float(np.asarray(traj["alt_agl"]).min(axis=0).mean()),
        "cbf_infeasible_rate": float(((~np.asarray(traj["cbf_feasible"])) * live).sum() / denom),
    }


def run(
    env: NaigosEnv,
    trained_params,
    n_worlds: int,
    seed: int,
    use_cbf: bool = False,
    *,
    policy_family="deepsets",
    policy_version="1",
    recording=None,
    record_index=None,
):
    """Roll out untrained, trained and the direct-route baseline on IDENTICAL seeds.

    ``recording`` (opt-in) also writes the TRAINED policy's rollouts as a
    trajectory dataset; the returned summaries are unchanged.
    """
    cfg = env.cfg
    keys = jax.random.split(jax.random.PRNGKey(seed), n_worlds)

    from ..rl import policies

    actor = policies.create_actor(
        cfg, family=policy_family, version=policy_version
    )
    actor_inputs = (lambda o: (
        o.ego, o.threats, o.threat_mask, o.friends, o.friend_mask
    ))(env.reset(keys[0])[1])
    memory = policies.initial_memory(
        cfg, family=policy_family, version=policy_version
    )
    untrained = actor.init(
        jax.random.PRNGKey(12345), *actor_inputs
    ) if memory is None else actor.init(
        jax.random.PRNGKey(12345), *actor_inputs, memory
    )

    afilter = None
    if use_cbf:
        from ..rl.cbf import CBFConfig, make_policy_filter

        afilter = make_policy_filter(CBFConfig(), cfg)

    out = {}
    policies = [
        ("untrained", greedy_policy(
            untrained, cfg, family=policy_family, version=policy_version
        )),
        ("trained", greedy_policy(
            trained_params, cfg, family=policy_family, version=policy_version
        )),
        ("direct_route_baseline", direct_route_policy),
        ("avoid_nap_baseline", avoid_nap_policy),
    ]
    if cfg.resource.enabled:
        policies.append(("reserve_divert_baseline", make_reserve_divert_policy(cfg)))
    from ..rl import trajectory_recording as trec

    for name, pol in policies:
        record = name == "trained" and trec.is_recording(recording)
        final, traj = jax.jit(jax.vmap(lambda k: env.rollout(k, pol, action_filter=afilter, record=record)))(keys)
        if record:
            trec.record_rollouts(
                recording, env, traj.pop("evidence"), label="replay-trained", seed=seed, index_path=record_index,
                policy=trec.policy_record(
                    "greedy-actor", cfg, family=policy_family, version=policy_version,
                    artifact_sha256=trec.params_sha256(trained_params), cbf=bool(use_cbf),
                ),
                collection={"world_seed": int(seed), "use_cbf": bool(use_cbf)},
            )
        out[name] = {"summary": _summary(final, traj, cfg), "traj": traj, "final": final}
    return out


ROWS = [
    ("sorties surviving", "survival_rate", "{:.3f}", "up"),  # L1: ordinary survival
    ("objectives reached", "objective_rate", "{:.3f}", "up"),
    ("shootdowns", "shootdowns", "{:.0f}", "down"),
    ("terrain losses", "terrain_losses", "{:.0f}", "down"),
    ("out-of-bounds losses", "bounds_losses", "{:.0f}", "down"),
    ("mean detection prob", "mean_detection_prob", "{:.3f}", "down"),
    ("mean track quality", "mean_track_quality", "{:.3f}", "down"),
    ("mean min AGL (m)", "mean_min_agl_m", "{:.0f}", None),
]

# Shown only when a result carries them (resource-world L1); one outcome per row.
ROWS_L1 = [
    ("primary completion", "primary_completion_rate", "{:.3f}", "up"),
    ("safe diversion", "safe_diversion_rate", "{:.3f}", None),
    ("timeout (live)", "timeout_rate", "{:.3f}", "down"),
    ("resource loss (fuel)", "resource_loss_rate", "{:.3f}", "down"),
]

ORDER = ["untrained", "trained", "direct_route_baseline", "avoid_nap_baseline", "reserve_divert_baseline"]
LABEL = {
    "untrained": "untrained",
    "trained": "TRAINED",
    "direct_route_baseline": "direct route",
    "avoid_nap_baseline": "avoid+nap",
    "reserve_divert_baseline": "reserve-divert",
}


def _table(results, use_cbf: bool = False) -> str:
    """The thing the demo actually prints. Raw dicts are not a result."""
    names = [n for n in ORDER if n in results]
    w = 22
    out = [
        "",
        "  " + "metric".ljust(w) + "".join(LABEL[n].rjust(15) for n in names),
        "  " + "-" * (w + 15 * len(names)),
    ]
    l1 = any("safe_diversion_rate" in results[n]["summary"] for n in names)
    for label, key, fmt, better in ROWS + (ROWS_L1 if l1 else []):
        cells = []
        for n in names:
            v = results[n]["summary"].get(key)
            cells.append(("-" if v is None else fmt.format(v)).rjust(15))
        out.append("  " + label.ljust(w) + "".join(cells))

    if use_cbf:
        cells = [f"{results[n]['summary'].get('cbf_infeasible_rate', 0.0):.3f}".rjust(15) for n in names]
        out.append("  " + "CBF QP infeasible".ljust(w) + "".join(cells))

    # the comparison the project is actually claiming
    if "trained" in results and "direct_route_baseline" in results:
        t = results["trained"]["summary"]
        d = results["direct_route_baseline"]["summary"]
        out += [
            "",
            "  vs the naive direct route:",
            f"    shootdowns          {d['shootdowns']:.0f} -> {t['shootdowns']:.0f}"
            f"   ({_ratio(d['shootdowns'], t['shootdowns'])})",
            f"    objectives reached  {d['objective_rate']:.3f} -> {t['objective_rate']:.3f}"
            f"   ({_ratio(t['objective_rate'], d['objective_rate'])})",
            f"    detection prob      {d['mean_detection_prob']:.3f} -> {t['mean_detection_prob']:.3f}",
        ]
    out.append("")
    return "\n".join(out)


def _ratio(a, b) -> str:
    if b <= 0 or a <= 0:
        return "n/a"
    return f"{a / b:.1f}x better" if a > b else f"{b / a:.1f}x worse"


def to_json(results, cfg, path: Path, env: NaigosEnv | None = None, world: int = 0, stride: int = 2,
            notes: dict | None = None, provenance: dict | None = None):
    """Dump one world's ACTUAL logged trajectories, plus everything the 3D
    viewer needs to draw the scene it happened in.

    `stride` subsamples the time axis; at dt=2 s a stride of 2 is a 4-second
    replay frame, which is smooth enough to watch and keeps the file small.
    Nothing is smoothed or interpolated -- these are the logged states.
    """
    # WHICH THEATRE THIS IS. Without it a recording is just numbers in a local
    # ENU frame, and replaying an Owens Valley rollout against a Tehran georef
    # silently relocates every aircraft to Iran -- observed exactly once, which
    # was enough.
    payload = {
        "theatre": (notes or {}).get("theatre"),
        "georef": (notes or {}).get("georef"),
        "geo_bounds": (notes or {}).get("geo_bounds"),
        "cell_m": float(cfg.terrain.cell),
        "summaries": {k: v["summary"] for k, v in results.items()},
        "worlds": {},
        "threat_kinds": [k.label for k in cfg.threat_kinds],
        "extent_m": [cfg.terrain.extent_x, cfg.terrain.extent_y],
        "dt_s": cfg.dt * stride,
        "n_blue": cfg.n_blue,
        "objective_radius_m": cfg.objective_radius,
        # What this rollout is, recorded with it: a notional simulation whose
        # threat layout was a procedural draw from `seed`, flown by a policy
        # whose training theatre is stated -- so an export on another theatre
        # says "zero-shot" rather than passing for a trained result.
        "scenario": {"label": "notional contested-airspace simulation", "notional": True,
                     "threat_layout": "procedural random draw per seed; never real-world placement"},
        **(provenance or {}),
    }

    ref = results["trained"]
    fin = ref["final"]

    # --- the scene ---------------------------------------------------------
    hmap = np.asarray(env.fixed_hmap if (env and env.fixed_hmap is not None) else fin.hmap[world])
    payload["terrain"] = {
        "nx": int(cfg.terrain.nx),
        "ny": int(cfg.terrain.ny),
        "cell_m": float(cfg.terrain.cell),
        # rounded to the metre: the viewer cannot see sub-metre relief and it
        # halves the file
        "heights": [round(float(v), 1) for v in hmap.reshape(-1)],
    }

    kinds = np.asarray(fin.threats.kind[world])
    active = np.asarray(fin.threats.active[world])
    payload["threats"] = [
        {
            "kind": int(k),
            "label": cfg.threat_kinds[int(k)].label,
            "lethal_m": float(cfg.threat_kinds[int(k)].lethal_range * cfg.red_lethal_scale),
            "detect_m": float(cfg.threat_kinds[int(k)].detect_range * cfg.red_detect_scale),
            "alt_max_m": float(cfg.threat_kinds[int(k)].alt_max),
            "active": bool(a),
            "airborne": bool(cfg.threat_kinds[int(k)].airborne),
            "mobile": bool(cfg.threat_kinds[int(k)].speed > 0),
        }
        for k, a in zip(kinds, active)
    ]
    payload["objective"] = np.asarray(fin.objective[world]).tolist()
    payload["schema_version"] = 2
    payload["lock_threshold"] = float(cfg.detection.lock_threshold)

    # Per-step kill probability of each threat, for attributing a logged kill
    # to the threat contributing the largest hazard term (naigos.demo.events).
    from ..env.threats import per_threat_params

    p_kill = np.asarray(per_threat_params(cfg, jnp.asarray(kinds))["p_kill"], dtype=np.float64)
    kill_weight = 1.0 - (1.0 - np.clip(p_kill, 0.0, 0.999)) ** cfg.dt

    # --- the rollouts ------------------------------------------------------
    for name, r in results.items():
        t = r["traj"]
        sl = slice(None, None, stride)
        alive = np.asarray(t["alive"][world])
        reached = np.asarray(t["reached"][world])
        lock_full = np.asarray(t["lock"][world])                       # (S, T, B)
        # the aircraft each threat's track matrix favours, per logged frame --
        # what a turret may point at (events.track_selection)
        track = np.stack([
            demo_events.track_selection(lock_full[s], alive[s] & ~reached[s])
            for s in range(0, alive.shape[0], stride)
        ])
        # Events from the FULL-resolution trace, not the strided one: a kill on
        # an odd step would otherwise vanish from the recording.
        evs = demo_events.replay_events(
            {
                "alive": alive, "reached": reached,
                "shotdown": np.asarray(t["terms"].shotdown[world]),
                "exposure": np.asarray(t["terms"].exposure[world]),
                "lock": lock_full,
                "pos": np.asarray(t["pos"][world]),
                "threat_pos": np.asarray(t["threat_pos"][world]),
                "firing": np.asarray(t["firing"][world]),
            },
            lock_threshold=float(cfg.detection.lock_threshold), stride=stride,
            frame_dt=cfg.dt * stride, kill_weight=kill_weight,
        )
        payload["worlds"][name] = {
            "pos": np.round(np.asarray(t["pos"][world])[sl], 1).tolist(),
            "alive": alive[sl].astype(int).tolist(),
            "reached": reached[sl].astype(int).tolist(),
            "agl": np.round(np.asarray(t["alt_agl"][world])[sl], 1).tolist(),
            # worst track any threat holds on each aircraft, per frame
            "lock": np.round(lock_full[sl].max(axis=1), 3).tolist(),
            "exposure": np.round(np.asarray(t["terms"].exposure[world])[sl], 3).tolist(),
            "threat_pos": np.round(np.asarray(t["threat_pos"][world])[sl], 1).tolist(),
            # attitude as the airframe integrated it (naigos.demo.attitude)
            "psi": np.round(np.asarray(t["psi"][world])[sl], 4).tolist(),
            "gamma": np.round(np.asarray(t["gamma"][world])[sl], 4).tolist(),
            "phi": np.round(np.asarray(t["phi"][world])[sl], 4).tolist(),
            "threat_psi": np.round(np.asarray(t["threat_psi"][world])[sl], 4).tolist(),
            "track": track.astype(int).tolist(),
            "events": evs,
        }

    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path


def plot(results, env: NaigosEnv, path: Path, world: int = 0):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed (pip install -e '.[demo]'); skipping the figure")
        return None

    cfg = env.cfg
    hmap = np.asarray(env.fixed_hmap if env.fixed_hmap is not None else results["trained"]["final"].hmap[world])
    ex, ey = cfg.terrain.extent_x / 1000.0, cfg.terrain.extent_y / 1000.0

    names = [n for n in ORDER if n in results]
    fig, axes = plt.subplots(1, len(names), figsize=(6.4 * len(names), 7), constrained_layout=True)
    for ax, name in zip(axes, names):
        r = results[name]
        ax.imshow(hmap, origin="lower", extent=[0, ex, 0, ey], cmap="terrain", alpha=0.85)

        tp = np.asarray(r["traj"]["threat_pos"][world][0])
        kinds = np.asarray(results["trained"]["final"].threats.kind[world])
        active = np.asarray(results["trained"]["final"].threats.active[world])
        for i, (p, k) in enumerate(zip(tp, kinds)):
            if not active[i]:
                continue
            lethal = cfg.threat_kinds[int(k)].lethal_range * cfg.red_lethal_scale / 1000.0
            if lethal > 0:
                ax.add_patch(plt.Circle((p[0] / 1000, p[1] / 1000), lethal, color="red", alpha=0.13, lw=0))
            ax.plot(p[0] / 1000, p[1] / 1000, "r^", ms=5)

        pos = np.asarray(r["traj"]["pos"][world])  # (S, B, 3)
        alive = np.asarray(r["traj"]["alive"][world])
        for b in range(cfg.n_blue):
            n = int(alive[:, b].sum()) if not alive[:, b].all() else len(alive)
            ax.plot(pos[:n, b, 0] / 1000, pos[:n, b, 1] / 1000, lw=1.8)
            if n < len(alive):
                ax.plot(pos[n - 1, b, 0] / 1000, pos[n - 1, b, 1] / 1000, "kx", ms=9, mew=2)

        s = r["summary"]
        ax.set_title(
            f"{LABEL[name]}\nsurvived {s['survival_rate']:.0%}   objective {s['objective_rate']:.0%}   "
            f"shootdowns {s['shootdowns']}\nmean detection prob {s['mean_detection_prob']:.3f}"
        )
        ax.set_xlabel("km east")
        ax.set_ylabel("km north")
        ax.set_xlim(0, ex)
        ax.set_ylim(0, ey)

    fig.suptitle("Naigos learning delta -- logged rollouts, identical seeds and threat field", fontsize=13)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _resolve_checkpoint_path(spec: str | Path) -> Path:
    """Resolve `--checkpoint` (including `'auto'` and `'latest'` dynamic pointers)."""
    from ..rl.checkpoint import resolve_dynamic_checkpoint

    return Path(resolve_dynamic_checkpoint(spec))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        required=True,
        help="checkpoint directory, or 'auto'/'latest' to pick the latest dynamic checkpoint",
    )
    # 48 worlds x 4 aircraft = 192 sorties. This is the number the README and
    # docs/artifacts/ report, so the default and the published table cannot drift.
    ap.add_argument("--worlds", type=int, default=48)
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic terrain instead of the cited DEM")
    ap.add_argument("--aoi", default=None, help="component snapshot under components/aoi/")
    ap.add_argument("--cell-m", type=float, default=500.0, help="terrain grid cell size (m)")
    ap.add_argument("--cbf", action="store_true", help="run the HOCBF-QP safety backstop")
    ap.add_argument("--world", type=int, default=0,
                    help="which rolled-out world demo.json logs for the 3D viewer (default 0). "
                         "The summary table always covers every world; this only picks the one drawn.")
    from ..rl import trajectory_recording as trec

    trec.add_cli_args(ap)
    a = ap.parse_args(argv)
    recording = trec.config_from_args(a)
    if recording is not None:
        recording = recording.resolved(Path(a.out) / "trajectories")

    from ..rl.checkpoint import load as load_checkpoint, policy_identity

    ckpt_path = _resolve_checkpoint_path(a.checkpoint)
    ck = load_checkpoint(ckpt_path)

    if a.synthetic:
        from ..env.config import EnvConfig

        cfg, hmap = EnvConfig(), None
    else:
        from ..env.theatre_bridge import describe, env_from_theatre

        cfg, hmap, notes = env_from_theatre(aoi=a.aoi, cell_m=a.cell_m)
        print(describe(notes))

    from ..rl.checkpoint import obs_config_from_blob, require_actor_ego_dim
    from ..rl.red_team import RedCurriculum

    cfg = cfg.replace(**obs_config_from_blob(ck))
    require_actor_ego_dim(ck["actor"], cfg, ckpt_path)
    cfg = RedCurriculum().apply(cfg, ck.get("red_level", 0.0))
    env = NaigosEnv(cfg, hmap=hmap)

    identity = policy_identity(ck)
    results = run(
        env, ck["actor"], a.worlds, a.seed, use_cbf=a.cbf,
        policy_family=identity["family"], policy_version=identity["version"],
        recording=recording, record_index=Path(a.out) / trec.INDEX_FILENAME,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print(_table(results, use_cbf=a.cbf))
    from .scenario import checkpoint_theatre

    if not 0 <= a.world < a.worlds:
        raise SystemExit(f"--world {a.world} is outside the {a.worlds} rolled-out worlds")
    print("wrote", to_json(results, cfg, out / "demo.json", env=env, world=a.world,
                           notes=(None if a.synthetic else notes),
                           provenance={"seed": a.seed, "world": a.world, "n_worlds": a.worlds,
                                       "checkpoint": checkpoint_theatre(ckpt_path)}))
    p = plot(results, env, out / "learning_delta.png")
    if p:
        print("wrote", p)

    (out / "summary.json").write_text(
        json.dumps({k: v["summary"] for k, v in results.items()}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
