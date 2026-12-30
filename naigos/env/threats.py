"""Red-side state: the threat field that blue must survive.

Threats are *the environment* from blue's point of view (prompt.md s0). Blue
never controls them and never attacks them. This module owns their state, their
kinematics and the per-kind parameter table; the behaviour that picks their
commands lives in `naigos.rl.red_team`.

Airborne kinds fly a bounded 3D track: horizontal pursuit still comes from the
red policy's `psi_cmd` / `speed_cmd`, and the vertical channel is a separate,
deterministic command built here from the SAME track picture red already uses
(`vertical_command`). Ground kinds are unaffected and stay pinned to the DEM.
See docs/interceptor-3d-dynamics.md for the modelling assumptions.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .config import EnvConfig, ThreatKindConfig
from . import terrain as terrain_mod

# every scalar field of ThreatKindConfig, gathered per-threat into (T,) arrays
# only the numeric fields go into the per-threat jax table; `label` is a string
# and `airborne` is folded in as a float so it can be indexed inside jit.
KIND_FIELDS: tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(ThreatKindConfig) if f.type in ("float", "bool")
)


class ThreatState(NamedTuple):
    pos: jax.Array  # (T, 3) local ENU metres
    psi: jax.Array  # (T,) ground/air track heading
    speed: jax.Array  # (T,)
    kind: jax.Array  # (T,) int32
    active: jax.Array  # (T,) bool
    vz: jax.Array  # (T,) m/s vertical velocity, +up. 0 for ground kinds.


class RedScales(NamedTuple):
    """The red curriculum's annealed knobs (next-steps.md G-4), as traced
    values carried in `EnvState` rather than baked into the static `EnvConfig`.

    `EnvConfig.red_detect_scale` etc. used to be the only source: annealing
    meant `dataclasses.replace`-ing the config, which changes its hash and
    forces `jax.jit` to retrace and recompile `train_step` on every promotion.
    These five numbers are the only part of a promotion that ever changes, so
    carrying them here instead lets one compiled `train_step` serve every red
    level -- a promotion becomes a value written into the rollout state, not a
    new trace.
    """

    detect: jax.Array
    lethal: jax.Array
    latency: jax.Array
    speed: jax.Array
    n_active: jax.Array  # float32; compared against jnp.arange(T) in `spawn`


def red_scales_from_cfg(cfg: EnvConfig) -> RedScales:
    """`cfg`'s own curriculum fields, as a `RedScales` -- what a fresh
    `NaigosEnv` starts from absent an explicit override."""
    return RedScales(
        detect=jnp.float32(cfg.red_detect_scale),
        lethal=jnp.float32(cfg.red_lethal_scale),
        latency=jnp.float32(cfg.red_latency_scale),
        speed=jnp.float32(cfg.red_speed_scale),
        n_active=jnp.float32(cfg.n_threat_active),
    )


@functools.lru_cache(maxsize=64)
def _base_kind_table_np(threat_kinds: tuple[ThreatKindConfig, ...]) -> dict[str, np.ndarray]:
    """Cached unscaled float32 NumPy table per static `cfg.threat_kinds` tuple."""
    out = {}
    for f in KIND_FIELDS:
        arr = np.array([float(getattr(k, f)) for k in threat_kinds], dtype=np.float32)
        arr.setflags(write=False)
        out[f] = arr
    return out


def ground_radar_difficulty(scales: RedScales) -> jax.Array:
    """Normalized [0, 1] red difficulty derived from `scales.detect` (0.55 -> 1.15)."""
    return jnp.clip((scales.detect - 0.55) / 0.60, 0.0, 1.0)


def kind_param_table(cfg: EnvConfig, scales: RedScales | None = None) -> dict[str, jax.Array]:
    """(N_THREAT_KINDS,) arrays, one per ThreatKindConfig field, with the red
    curriculum scales already applied.

    The curriculum (prompt.md s4 v2) turns red difficulty up by scaling these:
    longer detection reach, tighter lethal envelope, faster reaction, faster
    interceptors, and higher ground-missile radar elevation / vertical tracking
    ceiling in harder runs. `scales` defaults to `cfg`'s own fields -- every
    one-off caller (the demo, `scripts/`, tests) still just passes `cfg`. The
    hot training path (`naigos.env.flight_env`) passes the traced value carried
    in `EnvState` instead, so annealing it retraces this table rather than
    recompiling it (next-steps.md G-4).
    """
    if scales is None:
        scales = red_scales_from_cfg(cfg)
    base = _base_kind_table_np(cfg.threat_kinds)
    table = {f: jnp.asarray(arr) for f, arr in base.items()}
    table["detect_range"] = table["detect_range"] * scales.detect
    table["lethal_range"] = table["lethal_range"] * scales.lethal
    table["reaction_latency"] = table["reaction_latency"] * scales.latency
    table["speed"] = table["speed"] * scales.speed
    # Harder runs elevate ground SAM/missile radar emitters and raise their
    # vertical tracking ceiling so high-altitude camping stays contested.
    hard = ground_radar_difficulty(scales)
    ground_mask = 1.0 - table["airborne"]
    table["alt_max"] = table["alt_max"] * (1.0 + cfg.red_ground_alt_boost * hard * ground_mask)
    table["emitter_offset"] = (
        cfg.detection.emitter_height_m
        + ground_mask * cfg.detection.ground_emitter_boost_m * hard
    )
    return table


def per_threat_params(cfg: EnvConfig, kind: jax.Array, scales: RedScales | None = None) -> dict[str, jax.Array]:
    """Broadcast the kind table out to (T,) arrays indexed by each threat's kind."""
    table = kind_param_table(cfg, scales)
    return {f: table[f][kind] for f in table}


SPAWN_AGL = 3_000.0
"""m AGL an airborne kind is placed at, before its own envelope clamp."""

CONTACT_THRESHOLD = 0.05
"""Track quality that counts as "this threat has a contact".

Deliberately the same number `naigos.rl.red_team.scripted_red` uses to pick a
horizontal target. The vertical channel must not see a blue the horizontal
channel cannot -- that would be omniscience, not pursuit.
"""


def _clamp_altitude(z: jax.Array, ground: jax.Array, params: dict[str, jax.Array]) -> jax.Array:
    """Clamp an airborne altitude into [ground + clearance, ceiling].

    TIE-BREAK: where terrain rises so far that `ground + terrain_clearance`
    exceeds `vehicle_ceiling` the two bounds cross. Terrain wins -- the ceiling
    is lifted to the floor -- because a threat inside a mountain is a worse
    modelling failure than one briefly above its published ceiling, and `clip`
    needs a well-ordered interval to stay jit-safe.
    """
    lo = ground + params["terrain_clearance"]
    hi = jnp.maximum(params["vehicle_ceiling"], lo)
    return jnp.clip(z, lo, hi)


def spawn(
    key: jax.Array,
    cfg: EnvConfig,
    hmap: jax.Array,
    corridor: jax.Array,
    scales: RedScales | None = None,
    blue_pos: jax.Array | None = None,
    spawn_threat_clearance_m: float | jax.Array | None = None,
) -> ThreatState:
    """Place `scales.n_active` threats (`cfg.n_threat_active` if `scales` is
    not given); the remainder spawn inactive (padding).

    Threats are biased toward the straight-line corridor between the start and
    the objective so that the naive-direct-route baseline is genuinely punished
    and the policy has something to route around. `corridor` is (2, 3): the mean
    start point and the mean objective.

    If `blue_pos` is given (shape `(N, 3)` or `(N, 2)`), threats with a positive
    effective `lethal_range` are pushed out so no blue aircraft spawns within
    `eff_lethal + spawn_threat_clearance_m`. When `blue_pos` is omitted,
    `corridor[0:1, :2]` is used as the blue spawn reference.
    """
    if scales is None:
        scales = red_scales_from_cfg(cfg)
    T = cfg.n_threat
    k_pos, k_kind, k_off, k_psi = jax.random.split(key, 4)

    x_lo, x_hi = 2_000.0, cfg.terrain.extent_x - 2_000.0
    y_lo, y_hi = 2_000.0, cfg.terrain.extent_y - 2_000.0

    t = jax.random.uniform(k_pos, (T,), minval=0.12, maxval=0.88)
    base = corridor[0][None, :2] + t[:, None] * (corridor[1] - corridor[0])[None, :2]
    # lateral scatter around the corridor, wide enough that a dog-leg can work
    offset = jax.random.normal(k_off, (T, 2)) * 22_000.0
    xy = base + offset
    xy = jnp.stack(
        [
            jnp.clip(xy[:, 0], x_lo, x_hi),
            jnp.clip(xy[:, 1], y_lo, y_hi),
        ],
        axis=-1,
    )

    # kind mix comes from each kind's spawn_weight, so a theatre-derived set of
    # five classes needs no code change here.
    w = jnp.array([k.spawn_weight for k in cfg.threat_kinds], dtype=jnp.float32)
    kind = jax.random.choice(k_kind, jnp.arange(cfg.n_threat_kinds, dtype=jnp.int32), shape=(T,), p=w / w.sum())

    params = per_threat_params(cfg, kind, scales)
    eff_lethal = params["lethal_range"]
    clearance = cfg.spawn_threat_clearance_m if spawn_threat_clearance_m is None else spawn_threat_clearance_m
    min_sep = jnp.where(eff_lethal > 0.0, eff_lethal + clearance, 0.0)

    blue_xy = corridor[0:1, :2] if blue_pos is None else jnp.asarray(blue_pos, dtype=jnp.float32)[:, :2]
    corr_vec = corridor[1, :2] - corridor[0, :2]
    corr_norm = jnp.linalg.norm(corr_vec)
    corr_dir = jnp.where(
        corr_norm > 1e-3,
        corr_vec / jnp.maximum(corr_norm, 1e-3),
        jnp.array([1.0, 0.0], dtype=jnp.float32),
    )
    mean_blue = jnp.mean(blue_xy, axis=0)
    far_corner = jnp.stack([
        jnp.where(mean_blue[0] < 0.5 * cfg.terrain.extent_x, x_hi, x_lo),
        jnp.where(mean_blue[1] < 0.5 * cfg.terrain.extent_y, y_hi, y_lo),
    ])

    threat_idx = jnp.arange(T)
    target_dist = min_sep + 500.0
    for _ in range(4):
        diff = xy[:, None, :] - blue_xy[None, :, :]
        dists = jnp.linalg.norm(diff, axis=-1)
        nearest_idx = jnp.argmin(dists, axis=-1)
        nearest_dist = dists[threat_idx, nearest_idx]
        nearest_blue = blue_xy[nearest_idx]
        nearest_diff = xy - nearest_blue
        too_close = nearest_dist < min_sep

        radial_dir = jnp.where(
            (nearest_dist < 1e-3)[:, None],
            corr_dir[None, :],
            nearest_diff / jnp.maximum(nearest_dist, 1e-3)[:, None],
        )
        pushed = nearest_blue + radial_dir * target_dist[:, None]
        pushed = jnp.stack(
            [jnp.clip(pushed[:, 0], x_lo, x_hi), jnp.clip(pushed[:, 1], y_lo, y_hi)],
            axis=-1,
        )

        # If edge clipping kept a threat inside min_sep of any blue spawn,
        # deflect along the corridor toward the objective.
        pushed_min_dist = jnp.min(
            jnp.linalg.norm(pushed[:, None, :] - blue_xy[None, :, :], axis=-1),
            axis=-1,
        )
        deflected = nearest_blue + corr_dir[None, :] * target_dist[:, None]
        deflected = jnp.stack(
            [jnp.clip(deflected[:, 0], x_lo, x_hi), jnp.clip(deflected[:, 1], y_lo, y_hi)],
            axis=-1,
        )
        candidate = jnp.where((pushed_min_dist < min_sep)[:, None], deflected, pushed)

        # Final fallback on tight maps if corridor deflection is also clipped
        # within min_sep: move to the map corner farthest from the blue spawn.
        cand_min_dist = jnp.min(
            jnp.linalg.norm(candidate[:, None, :] - blue_xy[None, :, :], axis=-1),
            axis=-1,
        )
        candidate = jnp.where(
            (cand_min_dist < min_sep)[:, None],
            far_corner[None, :],
            candidate,
        )
        xy = jnp.where(too_close[:, None], candidate, xy)

    ground = terrain_mod.sample_height(hmap, cfg.terrain, xy[:, 0], xy[:, 1])
    airborne = params["airborne"] > 0.5

    # airborne kinds start on station at SPAWN_AGL, but only where the vehicle
    # could actually be: clamped into its own flight envelope over the local
    # terrain. Ground kinds keep the 5 m pedestal they always had.
    z_air = _clamp_altitude(ground + SPAWN_AGL, ground, params)
    z = jnp.where(airborne, z_air, ground + 5.0)

    active = jnp.arange(T) < scales.n_active
    psi = jax.random.uniform(k_psi, (T,), minval=-jnp.pi, maxval=jnp.pi)
    return ThreatState(
        pos=jnp.stack([xy[:, 0], xy[:, 1], z], axis=-1),
        psi=psi,
        speed=params["speed"],
        kind=kind,
        active=active,
        # level on station: nothing is tracked yet, so there is nothing to climb
        # or dive toward.
        vz=jnp.zeros((T,), dtype=jnp.float32),
    )


def vertical_command(
    cfg: EnvConfig,
    st: ThreatState,
    blue_pos: jax.Array,  # (B, 3)
    blue_alive: jax.Array,  # (B,) bool
    lock: jax.Array,  # (T, B) track quality at the START of the step
    scales: RedScales | None = None,
) -> jax.Array:
    """(T,) commanded vertical rate, m/s, +up. Zero for anything not flying.

    This is the vertical half of the scripted red pursuit, kept here rather than
    in `red_team.py` so the RedPolicy interface (psi_cmd, speed_cmd) is
    unchanged and a learned red can be dropped in later without inheriting the
    physics.

    INFORMATION DISCIPLINE. The contact is chosen exactly the way
    `scripted_red` chooses its horizontal target: the highest-track LIVING blue,
    and only if that track clears `CONTACT_THRESHOLD`. With no track the command
    is 0 -- the interceptor holds altitude. It must never climb toward a blue it
    has not detected; that would be omniscience and would make altitude a
    useless axis for blue rather than a contested one.

    The law is a one-step closure, `dz / dt`, saturated by the vehicle's own
    climb and descent limits. Deterministic, no state, no lead term: vertical
    lead prediction is Phase 2.
    """
    params = per_threat_params(cfg, st.kind, scales)

    score = jnp.where(blue_alive[None, :], lock, -1.0)  # (T, B)
    tgt = jnp.argmax(score, axis=-1)  # (T,)
    has_contact = jnp.max(score, axis=-1) > CONTACT_THRESHOLD

    dz = blue_pos[tgt, 2] - st.pos[:, 2]
    vz_des = dz / cfg.dt
    vz = jnp.clip(vz_des, -params["descent_rate_max"], params["climb_rate_max"])

    flying = st.active & (params["airborne"] > 0.5)
    return jnp.where(flying & has_contact, vz, 0.0)


def step(
    cfg: EnvConfig,
    st: ThreatState,
    hmap: jax.Array,
    psi_cmd: jax.Array,
    speed_cmd: jax.Array,
    vz_cmd: jax.Array | None = None,
    scales: RedScales | None = None,
) -> ThreatState:
    """Advance the threat field one step under commanded heading, speed and
    vertical rate.

    Ground units are pinned to the DEM surface. Airborne units integrate a
    bounded vertical rate over `cfg.dt` and are then clamped into their own
    flight envelope at the UPDATED horizontal position, so running at a ridge
    pushes the vehicle up rather than through it. `vz_cmd` defaults to level
    flight, which keeps every caller that predates the 3D model working.
    """
    params = per_threat_params(cfg, st.kind, scales)
    turn_lim = params["turn_rate"] * cfg.dt
    dpsi = jnp.arctan2(jnp.sin(psi_cmd - st.psi), jnp.cos(psi_cmd - st.psi))
    psi = st.psi + jnp.clip(dpsi, -turn_lim, turn_lim)
    psi = jnp.arctan2(jnp.sin(psi), jnp.cos(psi))

    speed = jnp.clip(speed_cmd, 0.0, params["speed"])
    dx = speed * jnp.cos(psi) * cfg.dt
    dy = speed * jnp.sin(psi) * cfg.dt

    moved = st.active & (params["speed"] > 0.0)
    x = jnp.where(moved, jnp.clip(st.pos[:, 0] + dx, 0.0, cfg.terrain.extent_x), st.pos[:, 0])
    y = jnp.where(moved, jnp.clip(st.pos[:, 1] + dy, 0.0, cfg.terrain.extent_y), st.pos[:, 1])

    # --- vertical channel --------------------------------------------------
    # sampled at the NEW (x, y): the clearance floor that matters is the ground
    # the vehicle is about to be over, not the one it just left.
    ground = terrain_mod.sample_height(hmap, cfg.terrain, x, y)
    airborne = params["airborne"] > 0.5

    if vz_cmd is None:
        vz_cmd = jnp.zeros_like(st.pos[:, 2])
    vz_lim = jnp.clip(vz_cmd, -params["descent_rate_max"], params["climb_rate_max"])
    z_air = _clamp_altitude(st.pos[:, 2] + vz_lim * cfg.dt, ground, params)

    z_new = jnp.where(airborne, z_air, ground + 5.0)
    # an inactive (padded) threat is inert in every axis
    z = jnp.where(st.active, z_new, st.pos[:, 2])

    # report the rate actually ACHIEVED, so a clamp against terrain or ceiling
    # is visible in the state instead of being silently commanded away.
    vz = jnp.where(st.active & airborne, (z - st.pos[:, 2]) / cfg.dt, 0.0)

    return st._replace(
        pos=jnp.stack([x, y, z], axis=-1),
        psi=jnp.where(moved, psi, st.psi),
        speed=jnp.where(moved, speed, 0.0),
        vz=vz,
    )


def kind_onehot(kind: jax.Array, n_kinds: int) -> jax.Array:
    return jax.nn.one_hot(kind, n_kinds, dtype=jnp.float32)
