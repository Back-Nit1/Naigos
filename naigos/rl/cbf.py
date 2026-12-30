"""Safety filter that can override the policy's action before it is flown.

The learned policy proposes an action. The filter returns the closest action it
can find that keeps the aircraft clear of the hazards it models:

  1. Threat envelopes it has sensed (horizontal). Fixed by banking or throttling.
  2. The ground (vertical). Fixed by asking for a steeper climb. The slope of the
     terrain along the flight path is included, so it reacts before the ground
     arrives.
  3. The map edge (horizontal). This one is required. Without it the filter
     dodged threats by flying off the map: out-of-bounds losses went from 28 to
     88 out of 192 flights and survival fell from 0.651 to 0.474.

The method is a higher-order control barrier function (HOCBF). For each hazard,
h is the safe distance left (h < 0 means unsafe). The controls change
acceleration, so they only show up in the second derivative of h. We define

    psi0 = h
    psi1 = hdot + a1 * psi0
    require  psi1dot + a2 * psi1 >= 0

which gives one inequality per hazard, linear in the accelerations.

The horizontal inequalities form a small quadratic program (QP): stay as close
to the policy's accelerations as possible, within what the airframe can do.

    min ||u - u_pol||^2  such that  A u >= b  and  u inside the actuator limits

It is solved by repeatedly projecting u onto each constraint in turn, for a
fixed number of rounds. That works with `jax.jit` and needs no QP library, but
it is an approximate solver (see next-steps.md, gap S-1). The ground barrier is
applied separately, after the QP.

Limits: nothing is guaranteed when the constraints cannot all be met, for
example when threat envelopes overlap with no gap between them. `filter_action`
returns a `feasible` flag for the horizontal constraints, and callers should
check it. The filter is a backstop for a good policy, not a replacement.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from ..env.config import G0, EnvConfig
from ..env import terrain as terrain_mod
from ..env import urban as urban_mod

# Bit flags saying why the filter stepped in. Several can be set at once.
CBF_REASON_TERRAIN = 1 << 0
CBF_REASON_URBAN = 1 << 1
CBF_REASON_THREAT = 1 << 2
CBF_REASON_BOUNDS = 1 << 3
CBF_REASON_AUTHORITY = 1 << 4
CBF_REASON_RESOURCE = 1 << 5
CBF_CONTRACT_ID = "cbf-weather-urban-v1"


@dataclasses.dataclass(frozen=True)
class CBFConfig:
    # How early the barriers act (units 1/s). The filter lets the aircraft close
    # on an envelope at up to alpha1 * h m/s. At 200 m/s, 0.01 therefore starts
    # to matter about 20 km out.
    alpha1: float = 0.01
    alpha2: float = 0.15  # second HOCBF gain (1/s)
    # Makes throttle changes cost more than bank changes in the QP. Turning away
    # from a missile site is cheap, slowing down inside its range is dangerous.
    w_long: float = 4.0
    margin: float = 1_500.0  # m added to every threat radius
    # The ground barrier has its own gains because climb angle responds in about
    # 1 s, far faster than the horizontal geometry changes. With shared gains the
    # filter limited descent to 8 m/s while the aircraft was 6 km above a ridge.
    # alpha1_terrain is the allowed descent rate per metre of clearance: 0.05
    # allows 0.5 m/s with 10 m to spare and 290 m/s with 5.8 km to spare.
    alpha1_terrain: float = 0.05
    alpha2_terrain: float = 0.5
    terrain_margin: float = 150.0  # m kept above the minimum height (floor_agl)
    n_iters: int = 24  # rounds of the QP solver
    a_long_max: float = 25.0  # m/s^2, strongest speed-up or slow-down
    enable_terrain: bool = True
    enable_envelope: bool = True
    enable_bounds: bool = True
    bounds_margin: float = 3_000.0  # m kept inside the map edge


def _envelope_constraints(cbf: CBFConfig, pos, vel, centers, radii, active, threat_vel=None, psi=None):
    """Build the QP constraints A u >= b that keep the aircraft out of threat circles.

    h is the distance to the circle's edge: h = |d| - r. We do not use the
    squared form |d|^2 - r^2. Its values grow with the square of the range, so
    gains tuned at 1 km are badly wrong at 100 km. In plain metres, alpha1 and
    alpha2 mean the same thing at any range.

    u = (a_long, a_lat) are accelerations along and across the aircraft's air
    heading `psi` (or horizontal velocity direction when `psi` is omitted).
    `threat_vel`, if given, is (T, 2) threat horizontal velocity so moving
    interceptors' closing rate enters hdot.
    Returns A with shape (T, 2) and b with shape (T,), one row per threat.
    """
    d = pos[:2] - centers[:, :2]  # (T, 2)
    rng = jnp.linalg.norm(d, axis=-1) + 1e-6
    dhat = d / rng[:, None]
    r = radii + cbf.margin
    h = rng - r

    v = vel[:2]
    v_rel = v[None, :] - threat_vel if threat_vel is not None else jnp.broadcast_to(v[None, :], d.shape)
    hdot = jnp.sum(dhat * v_rel, axis=-1)
    speed2 = jnp.sum(v_rel**2, axis=-1)

    if psi is not None:
        t_hat = jnp.stack([jnp.cos(psi), jnp.sin(psi)])
    else:
        t_hat = v / (jnp.linalg.norm(v) + 1e-6)
    n_hat = jnp.stack([-t_hat[1], t_hat[0]])

    # second derivative: hddot = (|v_rel|^2 - hdot^2) / range + dhat . a
    A = jnp.stack([jnp.sum(dhat * t_hat[None, :], axis=-1), jnp.sum(dhat * n_hat[None, :], axis=-1)], axis=-1)
    psi1 = hdot + cbf.alpha1 * h
    const = (speed2 - hdot**2) / rng + cbf.alpha1 * hdot + cbf.alpha2 * psi1
    b = -const

    # For unused threat slots, A = 0 and b = -1e9, which is always satisfied.
    keep = active.astype(A.dtype)[:, None]
    A = A * keep
    b = jnp.where(active, b, -1e9)
    return A, b


def _terrain_pullout_bounds(
    cbf: CBFConfig,
    cfg: EnvConfig,
    hmap,
    pos,
    psi,
    speed,
    gamma,
    ground_vel=None,
    authority=1.0,
):
    """Unclipped climb-angle demands for (soft margin, hard floor) with lookahead.

    Combines:
      1. Continuous HOCBF using the worst of local slope and forward lookahead slope.
      2. Analytical first-order-lag pull-out stopping distance over [dt, dt + 2*tau]
         against forward terrain samples so steep dives and approaching ridges
         immediately command full climb instead of continuing into CFIT.

    Returns `(gamma_cmd_soft, gamma_cmd_hard)` (both unclipped in radians).
    `gamma_cmd_hard > gamma_lim` indicates vertical saturation / unrecoverable CFIT.
    """
    auth = jnp.maximum(jnp.asarray(authority, dtype=jnp.float32), 1e-3)
    tau = jnp.maximum(cfg.airframe.tau_gamma / auth, 1e-3)
    if ground_vel is None:
        cg = jnp.cos(gamma)
        ground_vel = jnp.array([speed * cg * jnp.cos(psi), speed * cg * jnp.sin(psi), speed * jnp.sin(gamma)])
    wind_z = ground_vel[2] - speed * jnp.sin(gamma)
    horiz_vel = ground_vel[:2]
    horiz_speed = jnp.linalg.norm(horiz_vel)

    ground0 = terrain_mod.sample_height(hmap, cfg.terrain, pos[0], pos[1])
    gx, gy = terrain_mod.terrain_gradient(hmap, cfg.terrain, pos[0], pos[1])
    dir_xy = horiz_vel / jnp.maximum(horiz_speed, 1e-3)
    local_slope = gx * dir_xy[0] + gy * dir_xy[1]

    # Forward lookahead over one decision step plus two pull-out time constants.
    horizon = cfg.dt + 2.0 * tau
    ts = jnp.linspace(cfg.dt, horizon, 8, dtype=jnp.float32)
    sx = pos[0] + ts * horiz_vel[0]
    sy = pos[1] + ts * horiz_vel[1]
    grounds = terrain_mod.sample_height(hmap, cfg.terrain, sx, sy)
    runs = jnp.maximum(ts * horiz_speed, cfg.terrain.cell)
    lookahead_slope = jnp.max((grounds - ground0) / runs)
    slope = jnp.maximum(local_slope, lookahead_slope)

    # 1. Soft-margin HOCBF with wind and worst-case forward slope.
    h = pos[2] - ground0 - cfg.airframe.floor_agl - cbf.terrain_margin
    hdot = ground_vel[2] - horiz_speed * slope
    psi1 = hdot + cbf.alpha1_terrain * h
    need = -cbf.alpha1_terrain * hdot - cbf.alpha2_terrain * psi1
    denom = jnp.maximum(speed * jnp.cos(gamma) / tau, 1e-3)
    gamma_hocbf = gamma + need / denom

    # 2. Discrete pull-out clearance along [dt, dt + 2*tau] under first-order lag:
    #    z(t) ~= z0 + wind_z*t + V*(sin(gamma)*t + cos(gamma)*(gamma_cmd - gamma)*alpha(t))
    #    where alpha(t) = t - tau*(1 - exp(-t/tau)).
    beta = tau * (1.0 - jnp.exp(-ts / tau))
    alpha = jnp.maximum(ts - beta, 1e-3)
    v_cos = jnp.maximum(speed * jnp.cos(gamma), 1e-3)
    drift = (wind_z + speed * jnp.sin(gamma)) * ts
    # Hard floor must NEVER be crossed at any lookahead sample.
    z_hard = grounds + cfg.airframe.floor_agl
    gamma_hard_each = gamma + (z_hard - pos[2] - drift) / (v_cos * alpha)
    gamma_hard = jnp.max(gamma_hard_each)
    # Soft pull-out adds a speed-scaled buffer so dives arrest smoothly before the hard floor.
    z_soft = grounds + cfg.airframe.floor_agl + cbf.terrain_margin * jnp.minimum(ts / horizon, 1.0)
    gamma_soft_each = gamma + (z_soft - pos[2] - drift) / (v_cos * alpha)
    gamma_soft = jnp.maximum(gamma_hocbf, jnp.max(gamma_soft_each))
    return gamma_soft, gamma_hard


def _terrain_constraint(cbf: CBFConfig, cfg: EnvConfig, hmap, pos, psi, speed, gamma, ground_vel=None, authority=1.0):
    """Return the lowest climb angle (radians) that keeps clear of the ground."""
    gamma_soft, _ = _terrain_pullout_bounds(
        cbf, cfg, hmap, pos, psi, speed, gamma, ground_vel=ground_vel, authority=authority
    )
    return jnp.clip(gamma_soft, -cfg.airframe.gamma_max, cfg.airframe.gamma_max)


def _bounds_constraints(cbf: CBFConfig, cfg: EnvConfig, pos, vel, bounds=None, psi=None):
    """Build one QP constraint per map edge, measured as distance to the edge."""
    if bounds is None:
        bounds = jnp.array([0.0, cfg.terrain.extent_x, 0.0, cfg.terrain.extent_y])
    x0, x1, y0, y1 = bounds
    m = cbf.bounds_margin
    # Each normal points into the map, so h >= 0 means inside the margin line.
    normals = jnp.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    offsets = jnp.array([x0 + m, -(x1 - m), y0 + m, -(y1 - m)])
    h = normals @ pos[:2] - offsets  # (4,)

    v = vel[:2]
    hdot = normals @ v
    if psi is not None:
        t_hat = jnp.stack([jnp.cos(psi), jnp.sin(psi)])
    else:
        t_hat = v / (jnp.linalg.norm(v) + 1e-6)
    n_hat = jnp.stack([-t_hat[1], t_hat[0]])

    # An edge is straight, so hddot = normal . acceleration with no extra term.
    A = jnp.stack([normals @ t_hat, normals @ n_hat], axis=-1)  # (4, 2)
    psi1 = hdot + cbf.alpha1 * h
    b = -(cbf.alpha1 * hdot + cbf.alpha2 * psi1)
    return A, b


def _urban_surface_constraint(cbf, cfg, surface, hmap, pos, psi, speed, gamma, ground_vel, authority):
    """Ground barrier for urban mode, where building tops count as ground.

    Roof heights jump at walls, so a slope measured at one point is no help.
    Instead this samples the surface from here to where the aircraft will be
    after one decision step plus the climb-angle delay, takes the highest point,
    and uses the slope up to it plus discrete pull-out clearance.

    Returns `(gamma_min_clipped, building_involved, gamma_hard_unclipped)`.
    """
    auth = jnp.maximum(jnp.asarray(authority, dtype=jnp.float32), 1e-3)
    tau = jnp.maximum(cfg.airframe.tau_gamma / auth, 1e-3)
    horizon = cfg.dt + tau
    ahead = pos + horizon * ground_vel
    top0, building0, _ = urban_mod.sample(surface, hmap, cfg.terrain, pos[0], pos[1])
    # Sample along the whole path. Checking only the far end could step over a
    # narrow roof.
    count = min(cfg.urban.collision_samples, 32)
    fractions = jnp.linspace(0.0, 1.0, count + 1, dtype=jnp.float32)
    samples = pos[None, :] + fractions[:, None] * (ahead - pos)[None, :]
    tops, buildings, _ = urban_mod.sample(surface, hmap, cfg.terrain, samples[:, 0], samples[:, 1])
    peak_index = jnp.argmax(tops)
    top1 = tops[peak_index]
    building1 = buildings[peak_index]
    horizontal = jnp.maximum(jnp.linalg.norm(ahead[:2] - pos[:2]), 1.0)
    run_to_peak = jnp.maximum(fractions[peak_index] * horizontal, surface.cell_m)
    slope = (top1 - top0) / run_to_peak
    h = pos[2] - top0 - cfg.airframe.floor_agl - cbf.terrain_margin
    hdot = ground_vel[2] - jnp.linalg.norm(ground_vel[:2]) * slope
    psi1 = hdot + cbf.alpha1_terrain * h
    need = -cbf.alpha1_terrain * hdot - cbf.alpha2_terrain * psi1
    denom = speed * jnp.cos(gamma) / tau
    gamma_hocbf = gamma + need / jnp.maximum(denom, 1e-3)

    # Discrete pull-out clearance for samples at t >= dt.
    ts = jnp.maximum(fractions[1:] * horizon, cfg.dt)
    beta = tau * (1.0 - jnp.exp(-ts / tau))
    alpha = jnp.maximum(ts - beta, 1e-3)
    v_cos = jnp.maximum(speed * jnp.cos(gamma), 1e-3)
    wind_z = ground_vel[2] - speed * jnp.sin(gamma)
    drift = (wind_z + speed * jnp.sin(gamma)) * ts
    # Building impact threshold is top + capsule_radius; terrain floor is top + floor_agl.
    hard_margin = jnp.where(buildings[1:], cfg.urban.capsule_radius_m, cfg.airframe.floor_agl)
    gamma_hard = jnp.max(gamma + (tops[1:] + hard_margin - pos[2] - drift) / (v_cos * alpha))
    gamma_min = jnp.maximum(gamma_hocbf, gamma_hard)
    return jnp.clip(gamma_min, -cfg.airframe.gamma_max, cfg.airframe.gamma_max), building0 | building1, gamma_hard


def _project_qp(u0, A, b, lo, hi, n_iters: int, w=None):
    """Solve the QP: find u closest to u0 with A u >= b and lo <= u <= hi.

    Each round visits the constraints one at a time. If u breaks one, it is moved
    just far enough to satisfy it. Then u is clipped to the actuator limits.
    `w` sets how costly it is to change each component of u.

    Returns (u, feasible). `feasible` is True if the final u meets every constraint.
    """
    if w is None:
        w = jnp.ones_like(u0)
    winv = 1.0 / w

    def body(u, _):
        def one(u, i):
            a = A[i]
            na2 = jnp.sum(winv * a**2) + 1e-9
            viol = b[i] - jnp.dot(a, u)
            u = u + jnp.where(viol > 0, viol / na2, 0.0) * (winv * a)
            return u, None

        u, _ = jax.lax.scan(one, u, jnp.arange(A.shape[0]))
        return jnp.clip(u, lo, hi), None

    u, _ = jax.lax.scan(body, jnp.clip(u0, lo, hi), None, length=n_iters)
    feasible = jnp.all(A @ u >= b - 1e-3)
    return u, feasible


def reference_project_qp_numpy(u0, A, b, lo, hi, w=None):
    """Exact NumPy solver used to check `_project_qp`. Training never calls it.

    It tries u0, the closest point on each constraint line, and every
    intersection of two lines (actuator limits included), then keeps the best
    one that satisfies everything. If none does, it returns (nan, False).
    """
    import itertools
    import numpy as np

    u0 = np.asarray(u0, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    w = np.ones(2, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    AA = np.concatenate([A, np.eye(2), -np.eye(2)], axis=0)
    bb = np.concatenate([b, lo, -hi], axis=0)
    winv = 1.0 / w
    candidates = [u0]
    for a, rhs in zip(AA, bb):
        denom = np.sum(winv * a * a)
        if denom > 1e-12:
            candidates.append(u0 + (rhs - np.dot(a, u0)) * winv * a / denom)
    for i, j in itertools.combinations(range(len(bb)), 2):
        pair = AA[[i, j]]
        if abs(np.linalg.det(pair)) > 1e-12:
            candidates.append(np.linalg.solve(pair, bb[[i, j]]))
    feasible = [u for u in candidates if np.all(AA @ u >= bb - 1e-9)]
    if not feasible:
        return np.full(2, np.nan), False
    best = min(feasible, key=lambda u: float(np.sum(w * (u - u0) ** 2)))
    return np.asarray(best), True


def filter_action(
    cbf: CBFConfig,
    cfg: EnvConfig,
    hmap,
    action: jnp.ndarray,  # (3,) policy action for ONE aircraft
    pos: jnp.ndarray,  # (3,)
    psi,
    gamma,
    phi,
    speed,
    known_centers: jnp.ndarray,  # (T, 3)
    known_radii: jnp.ndarray,  # (T,)
    known_active: jnp.ndarray,  # (T,) bool -- only envelopes the aircraft KNOWS
    bounds: jnp.ndarray | None = None,
    known_vel: jnp.ndarray | None = None,  # (T, 2) sensed threat horizontal velocity
):
    """Filter one aircraft's action. Returns (safe_action, feasible).

    Actions are three numbers in [-1, 1]: bank, climb angle, speed.
    """
    af = cfg.airframe
    phi_lim = jnp.arccos(1.0 / af.n_max)

    # Account for bank actuator lag (`tau_bank`) and real speed limits (`v_stall..v_max`).
    bank_fraction = jnp.minimum(cfg.dt / jnp.maximum(af.tau_bank, 1e-3), 1.0)
    phi_cmd = action[0] * phi_lim
    phi_next = phi + (phi_cmd - phi) * bank_fraction
    a_lat_pol = G0 * jnp.tan(phi_next)
    phi_lo = phi + (-phi_lim - phi) * bank_fraction
    phi_hi = phi + (phi_lim - phi) * bank_fraction
    a_lat_lo, a_lat_hi = G0 * jnp.tan(phi_lo), G0 * jnp.tan(phi_hi)

    tau_speed = jnp.maximum(af.tau_speed, 1e-3)
    speed_cmd = af.v_stall + 0.5 * (action[2] + 1.0) * (af.v_max - af.v_stall)
    a_long_pol = (speed_cmd - speed) / tau_speed
    a_long_lo = jnp.maximum(-cbf.a_long_max, (af.v_stall - speed) / tau_speed)
    a_long_hi = jnp.minimum(cbf.a_long_max, (af.v_max - speed) / tau_speed)

    vel = jnp.array([speed * jnp.cos(gamma) * jnp.cos(psi), speed * jnp.cos(gamma) * jnp.sin(psi), speed * jnp.sin(gamma)])

    if cbf.enable_envelope:
        A, b = _envelope_constraints(
            cbf, pos, vel, known_centers, known_radii, known_active,
            threat_vel=known_vel, psi=psi,
        )
    else:
        A = jnp.zeros((known_centers.shape[0], 2))
        b = jnp.full((known_centers.shape[0],), -1e9)

    if cbf.enable_bounds:
        Ab, bb = _bounds_constraints(cbf, cfg, pos, vel, bounds=bounds, psi=psi)
        A = jnp.concatenate([A, Ab], axis=0)
        b = jnp.concatenate([b, bb], axis=0)

    lo = jnp.array([a_long_lo, a_lat_lo])
    hi = jnp.array([a_long_hi, a_lat_hi])
    w = jnp.array([cbf.w_long, 1.0])
    u, horiz_feasible = _project_qp(jnp.array([a_long_pol, a_lat_pol]), A, b, lo, hi, cbf.n_iters, w)

    # Turn the corrected accelerations back into an action.
    a_long, a_lat = u[0], u[1]
    next_phi = jnp.arctan(a_lat / G0)
    phi_safe = phi + (next_phi - phi) / jnp.maximum(bank_fraction, 1e-3)
    a0 = jnp.clip(phi_safe / phi_lim, -1.0, 1.0)
    speed_safe = jnp.clip(speed + a_long * tau_speed, af.v_stall, af.v_max)
    a2 = jnp.clip(2.0 * (speed_safe - af.v_stall) / (af.v_max - af.v_stall) - 1.0, -1.0, 1.0)

    a1 = action[1]
    vert_feasible = jnp.bool_(True)
    if cbf.enable_terrain:
        gamma_from_roc = jnp.arcsin(jnp.clip(af.roc_max / jnp.maximum(speed, af.v_stall), -1.0, 1.0))
        gamma_lim = jnp.minimum(af.gamma_max, gamma_from_roc)
        gamma_soft, gamma_hard = _terrain_pullout_bounds(
            cbf, cfg, hmap, pos, psi, speed, gamma, ground_vel=vel, authority=1.0
        )
        vert_feasible = gamma_hard <= gamma_lim + 1e-3
        a1 = jnp.maximum(a1, jnp.clip(gamma_soft / jnp.maximum(gamma_lim, 1e-3), -1.0, 1.0))

    return jnp.stack([a0, jnp.clip(a1, -1.0, 1.0), a2]), horiz_feasible & vert_feasible


def filter_action_diagnostics(
    cbf: CBFConfig,
    cfg: EnvConfig,
    hmap,
    action,
    pos,
    psi,
    gamma,
    phi,
    speed,
    known_centers,
    known_radii,
    known_active,
    estimated_wind_enu,
    estimated_density_ratio,
    bounds,
    urban_surface=None,
    known_vel=None,
):
    """Weather-aware and urban-aware version of `filter_action`.

    Differences from `filter_action`:
      - allows for actuator delay: only what can change within one step counts
      - thinner air reduces control authority
      - uses the aircraft's own estimates of wind and air density, not the truth
      - also returns bit flags (CBF_REASON_*) saying why it stepped in

    Returns (safe_action, feasible, reason_bits).
    """
    af = cfg.airframe
    rho = jnp.clip(estimated_density_ratio, 0.35, 1.25)
    authority = jnp.clip(jnp.sqrt(rho), 0.55, 1.10)
    phi_lim = jnp.arccos(1.0 / af.n_max)

    # Bank cannot jump to its command. Work out how far it can move this step,
    # using the same delay model as step_atmosphere.
    bank_fraction = jnp.minimum(cfg.dt * authority / jnp.maximum(af.tau_bank, 1e-3), 1.0)
    phi_cmd = action[0] * phi_lim
    phi_next = phi + (phi_cmd - phi) * bank_fraction
    a_lat_pol = G0 * jnp.tan(phi_next)
    phi_lo = phi + (-phi_lim - phi) * bank_fraction
    phi_hi = phi + (phi_lim - phi) * bank_fraction
    a_lat_lo, a_lat_hi = G0 * jnp.tan(phi_lo), G0 * jnp.tan(phi_hi)

    speed_cmd = af.v_stall + 0.5 * (action[2] + 1.0) * (af.v_max - af.v_stall)
    speed_fraction = jnp.minimum(cfg.dt * authority / jnp.maximum(af.tau_speed, 1e-3), 1.0)
    a_long_pol = (speed_cmd - speed) * speed_fraction / jnp.maximum(cfg.dt, 1e-3)
    a_long_lo = jnp.maximum(-cbf.a_long_max * authority, (af.v_stall - speed) * speed_fraction / jnp.maximum(cfg.dt, 1e-3))
    a_long_hi = jnp.minimum(cbf.a_long_max * authority, (af.v_max - speed) * speed_fraction / jnp.maximum(cfg.dt, 1e-3))

    c, s = jnp.cos(gamma), jnp.sin(gamma)
    air_vel = jnp.array([speed * c * jnp.cos(psi), speed * c * jnp.sin(psi), speed * s])
    ground_vel = air_vel + estimated_wind_enu
    u0 = jnp.array([a_long_pol, a_lat_pol])

    if cbf.enable_envelope:
        At, bt = _envelope_constraints(
            cbf, pos, ground_vel, known_centers, known_radii, known_active,
            threat_vel=known_vel, psi=psi,
        )
    else:
        At = jnp.zeros((known_centers.shape[0], 2))
        bt = jnp.full((known_centers.shape[0],), -1e9)
    threat_active = jnp.any(known_active & ((At @ u0) < bt - 1e-3))

    if cbf.enable_bounds:
        Ab, bb = _bounds_constraints(cbf, cfg, pos, ground_vel, bounds, psi=psi)
        bounds_active = jnp.any((Ab @ u0) < bb - 1e-3)
        A, b = jnp.concatenate([At, Ab], 0), jnp.concatenate([bt, bb], 0)
    else:
        bounds_active = jnp.bool_(False)
        A, b = At, bt

    lo = jnp.array([a_long_lo, a_lat_lo])
    hi = jnp.array([a_long_hi, a_lat_hi])
    u, horiz_feasible = _project_qp(u0, A, b, lo, hi, cbf.n_iters, jnp.array([cbf.w_long, 1.0]))

    # Convert the accelerations back into commands that produce them.
    next_phi = jnp.arctan(u[1] / G0)
    safe_phi_cmd = phi + (next_phi - phi) / jnp.maximum(bank_fraction, 1e-3)
    a0 = jnp.clip(safe_phi_cmd / phi_lim, -1.0, 1.0)
    safe_speed_cmd = speed + u[0] * cfg.dt / jnp.maximum(speed_fraction, 1e-3)
    a2 = jnp.clip(2.0 * (safe_speed_cmd - af.v_stall) / (af.v_max - af.v_stall) - 1.0, -1.0, 1.0)

    a1 = action[1]
    terrain_active = jnp.bool_(False)
    urban_active = jnp.bool_(False)
    vert_feasible = jnp.bool_(True)
    if cbf.enable_terrain:
        gamma_from_roc = jnp.arcsin(jnp.clip(af.roc_max / jnp.maximum(speed, af.v_stall), -1.0, 1.0))
        gamma_lim = jnp.minimum(af.gamma_max, gamma_from_roc) * authority
        if cfg.urban.enabled:
            if urban_surface is None:
                raise ValueError("urban CBF requires the validated urban obstacle surface")
            gamma_min, building_ahead, gamma_hard = _urban_surface_constraint(
                cbf, cfg, urban_surface, hmap, pos, psi, speed, gamma, ground_vel, authority
            )
        else:
            gamma_soft, gamma_hard = _terrain_pullout_bounds(
                cbf, cfg, hmap, pos, psi, speed, gamma, ground_vel=ground_vel, authority=authority
            )
            gamma_min = jnp.clip(gamma_soft, -af.gamma_max, af.gamma_max)
            building_ahead = jnp.bool_(False)
        vert_feasible = gamma_hard <= gamma_lim + 1e-3
        required = jnp.clip(gamma_min / jnp.maximum(gamma_lim, 1e-3), -1.0, 1.0)
        raised = required > action[1] + 1e-6
        a1 = jnp.maximum(a1, required)
        urban_active = raised & building_ahead
        terrain_active = raised & ~building_ahead

    feasible = horiz_feasible & vert_feasible
    bits = jnp.uint16(0)
    bits |= jnp.where(terrain_active, jnp.uint16(CBF_REASON_TERRAIN), jnp.uint16(0))
    bits |= jnp.where(urban_active, jnp.uint16(CBF_REASON_URBAN), jnp.uint16(0))
    bits |= jnp.where(threat_active, jnp.uint16(CBF_REASON_THREAT), jnp.uint16(0))
    bits |= jnp.where(bounds_active, jnp.uint16(CBF_REASON_BOUNDS), jnp.uint16(0))
    bits |= jnp.where(~feasible, jnp.uint16(CBF_REASON_AUTHORITY), jnp.uint16(0))
    return jnp.stack([a0, jnp.clip(a1, -1.0, 1.0), a2]), feasible, bits


def make_filter(cbf: CBFConfig, cfg: EnvConfig):
    """Return `filter_action` mapped over all friendly (blue) aircraft.

    Pass only threats the aircraft has sensed as `known_*`.
    """

    def filt(hmap, actions, air, known_centers, known_radii, known_active):
        return jax.vmap(filter_action, in_axes=(None, None, None, 0, 0, 0, 0, 0, 0, 0, 0, 0))(
            cbf, cfg, hmap, actions, air.pos, air.psi, air.gamma, air.phi, air.speed,
            known_centers, known_radii, known_active,
        )

    return filt


def make_policy_filter(cbf: CBFConfig, cfg: EnvConfig, *, urban_surface=None):
    """Build the `action_filter(state, obs, action)` used by `NaigosEnv.rollout`.

    Threats come from the observation, so the filter knows only what the aircraft
    has sensed. Position, speed, attitude and the terrain map come from the
    simulator state, because the observation has no absolute position.

    Returns (action, feasible), plus reason bits when weather or urban is enabled.
    """
    from ..env.obs import VEL_SCALE, known_envelopes

    vfilt = jax.vmap(
        filter_action,
        in_axes=(None, None, None, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, 0),
    )
    physics_diagnostics = cfg.weather.enabled or cfg.urban.enabled
    if cfg.urban.enabled and urban_surface is None:
        raise ValueError("urban CBF requires the validated urban obstacle surface")
    kind_alt_max = jnp.array([k.alt_max for k in cfg.threat_kinds], dtype=jnp.float32)

    def _sensed_kinematics(obs, blue_pos, blue_psi):
        centers, radii, active = known_envelopes(cfg, obs, blue_pos, blue_psi)
        # Reconstruct world-frame threat velocity and engagement ceiling solely from obs + cfg.
        tv_e = obs.threats[..., 3:5] * VEL_SCALE
        c, s = jnp.cos(blue_psi)[:, None], jnp.sin(blue_psi)[:, None]
        vx = tv_e[..., 0] * c - tv_e[..., 1] * s
        vy = tv_e[..., 0] * s + tv_e[..., 1] * c
        known_vel = jnp.stack([vx, vy], axis=-1)
        onehot = obs.threats[..., 9:9 + cfg.n_threat_kinds]
        alt_max = jnp.sum(onehot * kind_alt_max[None, None, :], axis=-1)
        has_kind = jnp.sum(onehot, axis=-1) > 0.5
        within_ceiling = (~has_kind) | (blue_pos[:, None, 2] <= alt_max + 500.0)
        return centers, radii, active & within_ceiling, known_vel

    # The height map differs per world but is shared by the aircraft in it. The
    # urban surface is captured once here, so nothing is read from disk inside jit.
    def diagnostics(state, action, centers, radii, active, known_vel):
        def one(a, p, ps, ga, ph, sp, ce, ra, ac, kv, wi, de):
            return filter_action_diagnostics(
                cbf, cfg, state.hmap, a, p, ps, ga, ph, sp,
                ce, ra, ac, wi, de, state.bounds, urban_surface,
                known_vel=kv,
            )

        return jax.vmap(one)(
            action, state.air.pos, state.air.psi, state.air.gamma, state.air.phi, state.air.speed,
            centers, radii, active, known_vel,
            state.weather.estimated_wind_enu, state.weather.estimated_density_ratio,
        )

    def action_filter(state, obs, action):
        centers, radii, active, known_vel = _sensed_kinematics(obs, state.air.pos, state.air.psi)
        if physics_diagnostics:
            safe, feasible, reasons = diagnostics(state, action, centers, radii, active, known_vel)
        else:
            safe, feasible = vfilt(
                cbf, cfg, state.hmap, action,
                state.air.pos, state.air.psi, state.air.gamma, state.air.phi, state.air.speed,
                centers, radii, active, state.bounds, known_vel,
            )
        # Aircraft that are down or finished keep their action unchanged. Their
        # `feasible` is forced to False, so count only flying aircraft in statistics.
        flying = (
            state.alive
            & ~state.reached
            & ~state.resource.diverted
            & ~state.mission.completed
            & ~state.mission.recovered
            & ~state.mission.failed
            & ~getattr(state, "timed_out", False)
        )
        safe = jnp.where(flying[:, None], safe, action)
        feasible = feasible & flying
        if physics_diagnostics:
            return safe, feasible, jnp.where(flying, reasons, jnp.uint16(0))
        return safe, feasible

    return action_filter
