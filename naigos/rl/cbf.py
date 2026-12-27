"""Higher-order CBF-QP runtime safety backstop.

`a_exec = filter(a_policy, state)` -- exactly the Nomos contract. Two barrier
families, both relative-degree 2 in the controls (the controls enter through the
accelerations, not the positions, so a plain first-order CBF cannot express them):

  1. **Lethal-envelope keep-out** (horizontal). h = |p_xy - c| - r for each
     *known* envelope. Actuated by bank (lateral acceleration) and throttle
     (longitudinal acceleration).
  2. **Terrain floor** (vertical). h = alt_agl - floor. Actuated by the
     flight-path angle, with the terrain gradient along track included so the
     barrier anticipates rising ground instead of reacting to it.
  3. **Map boundary** (horizontal). h = distance to the nearest edge. MEASURED
     NECESSITY: without it the filter satisfies envelope keep-out by pushing the
     aircraft off the map -- bounds losses tripled (28 -> 88 of 192 sorties) and
     net survival fell from 0.651 to 0.474, so the "backstop" made things worse.
     A keep-out filter with an incomplete set of barriers will always discharge
     the constraint into whatever it was not told about.

HOCBF construction, per barrier:
    psi0 = h
    psi1 = hdot + a1 * psi0
    enforce:  psi1dot + a2 * psi1 >= 0
which expands to a constraint **linear in the control accelerations**.

HONEST CAVEAT (the same one Nomos carries): this guarantees safety only while
the QP is feasible. At high threat density the intersection of the half-spaces
with the actuator box can be empty -- overlapping envelopes with no gap simply
cannot be flown out of. The filter's value is bounded above by how good the
learned policy already is. It is a backstop, not the plan. `filter_action`
returns a `feasible` flag; do not silently ignore it.

SOLVER: the QP is
    min ||u - u_pol||^2  s.t.  A u >= b,  u in box
solved by fixed-iteration cyclic projection onto the half-spaces and the box
(Dykstra-free alternating projections). That converges for a feasible convex
intersection, is jit-able with static shapes, and needs no external QP library.
It is NOT an exact active-set solver -- see next-steps.md gap S-1.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from ..env.config import G0, EnvConfig
from ..env import terrain as terrain_mod
from ..env import urban as urban_mod


CBF_REASON_TERRAIN = 1 << 0
CBF_REASON_URBAN = 1 << 1
CBF_REASON_THREAT = 1 << 2
CBF_REASON_BOUNDS = 1 << 3
CBF_REASON_AUTHORITY = 1 << 4
CBF_REASON_RESOURCE = 1 << 5
CBF_CONTRACT_ID = "cbf-weather-urban-v1"


@dataclasses.dataclass(frozen=True)
class CBFConfig:
    alpha1: float = 0.01  # 1/s, outer class-K gain. alpha1 * h is the closing
    # speed the barrier will tolerate, so 0.01 starts biting ~20 km out at 200 m/s.
    alpha2: float = 0.15  # 1/s, inner class-K gain
    w_long: float = 4.0  # cost weight on longitudinal (throttle) corrections
    # relative to lateral (bank) ones. Turning around a SAM is nearly free;
    # decelerating in its envelope is not, so the QP should prefer to turn.
    margin: float = 1_500.0  # m, inflate every envelope by this before filtering
    # The vertical barrier gets its OWN gains. Its natural timescale is the
    # flight-path-angle lag (~1 s), two orders of magnitude faster than the
    # horizontal closing geometry, so sharing alpha1/alpha2 with the envelope
    # barrier made the filter cap descent at 8 m/s while 6 km above the ridge.
    # alpha1_terrain reads as "allowed descent rate per metre of clearance":
    # 0.05 permits 0.5 m/s at 10 m of margin and 290 m/s at 5.8 km, so it is
    # binding exactly where it should be and inert everywhere else.
    alpha1_terrain: float = 0.05
    alpha2_terrain: float = 0.5
    terrain_margin: float = 150.0  # m above the hard AGL floor the barrier holds
    n_iters: int = 24  # projection iterations
    a_long_max: float = 25.0  # m/s^2 achievable longitudinal acceleration
    enable_terrain: bool = True
    enable_envelope: bool = True
    enable_bounds: bool = True
    bounds_margin: float = 3_000.0  # m inside the map edge the barrier holds


def _envelope_constraints(cbf: CBFConfig, pos, vel, centers, radii, active):
    """Linear constraints A u >= b from the horizontal keep-out barriers.

    Distance form, h = |d| - r, rather than the squared form. The squared form
    is algebraically simpler but numerically awful here: h and hdot then scale
    with the square of a 10^4-metre range, so a class-K gain that behaves at
    1 km is off by four orders of magnitude at 100 km and the filter either does
    nothing or saturates. The distance form keeps every term in metres and
    metres/second, so alpha1 and alpha2 have units of 1/s and mean what they say.

    u = (a_long, a_lat) in the body frame. Returns A (T, 2), b (T,).
    """
    d = pos[:2] - centers[:, :2]  # (T, 2)
    rng = jnp.linalg.norm(d, axis=-1) + 1e-6
    dhat = d / rng[:, None]
    r = radii + cbf.margin
    h = rng - r

    v = vel[:2]
    hdot = jnp.sum(dhat * v[None, :], axis=-1)

    speed2 = jnp.sum(v**2)
    t_hat = v / (jnp.linalg.norm(v) + 1e-6)
    n_hat = jnp.stack([-t_hat[1], t_hat[0]])

    # hddot = (|v|^2 - hdot^2)/rng + dhat . a
    A = jnp.stack([jnp.sum(dhat * t_hat[None, :], axis=-1), jnp.sum(dhat * n_hat[None, :], axis=-1)], axis=-1)
    psi1 = hdot + cbf.alpha1 * h
    const = (speed2 - hdot**2) / rng + cbf.alpha1 * hdot + cbf.alpha2 * psi1
    b = -const

    # inactive / unknown envelopes impose nothing: A=0, b=-inf-ish
    keep = active.astype(A.dtype)[:, None]
    A = A * keep
    b = jnp.where(active, b, -1e9)
    return A, b


def _terrain_constraint(cbf: CBFConfig, cfg: EnvConfig, hmap, pos, psi, speed, gamma):
    """Vertical barrier on AGL clearance. Returns (a_gamma_min,) as a scalar
    lower bound on the commanded flight-path angle rate contribution.

    h    = z - ground(x, y) - floor
    hdot = V sin(gamma) - V cos(gamma) * (dh/dx cos psi + dh/dy sin psi)
    The control (commanded gamma) enters hdot's derivative through the actuator
    lag, so this is again relative degree 2 and yields a lower bound on the
    commanded gamma.
    """
    ground = terrain_mod.sample_height(hmap, cfg.terrain, pos[0], pos[1])
    gx, gy = terrain_mod.terrain_gradient(hmap, cfg.terrain, pos[0], pos[1])
    slope = gx * jnp.cos(psi) + gy * jnp.sin(psi)  # m per m along track

    h = pos[2] - ground - cfg.airframe.floor_agl - cbf.terrain_margin
    # Clearance changes with vertical speed minus the rise of the ground under
    # the moving aircraft. This local slope estimate can miss a steeper face
    # beyond the current cell. The urban branch samples ahead separately.
    hdot = speed * (jnp.sin(gamma) - jnp.cos(gamma) * slope)
    psi1 = hdot + cbf.alpha1_terrain * h

    # required hddot >= -alpha1*hdot - alpha2*psi1; with gammadot = (g_cmd - g)/tau
    # and hddot ~= speed*cos(gamma)*gammadot, solve for g_cmd.
    need = -cbf.alpha1_terrain * hdot - cbf.alpha2_terrain * psi1
    denom = speed * jnp.cos(gamma) / jnp.maximum(cfg.airframe.tau_gamma, 1e-3)
    gamma_min = gamma + need / jnp.maximum(denom, 1e-3)
    return jnp.clip(gamma_min, -cfg.airframe.gamma_max, cfg.airframe.gamma_max)


def _bounds_constraints(cbf: CBFConfig, cfg: EnvConfig, pos, vel, bounds=None):
    """Four half-space barriers, one per map edge. Same distance form as the
    envelope barrier so the gains mean the same thing."""
    if bounds is None:
        bounds = jnp.array([0.0, cfg.terrain.extent_x, 0.0, cfg.terrain.extent_y])
    x0, x1, y0, y1 = bounds
    m = cbf.bounds_margin
    # outward normals of the *inside* region: h = n . p - c >= 0
    normals = jnp.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    offsets = jnp.array([x0 + m, -(x1 - m), y0 + m, -(y1 - m)])
    h = normals @ pos[:2] - offsets  # (4,)

    v = vel[:2]
    hdot = normals @ v
    t_hat = v / (jnp.linalg.norm(v) + 1e-6)
    n_hat = jnp.stack([-t_hat[1], t_hat[0]])

    # hddot = n . a, exactly linear in the control accelerations (no curvature term)
    A = jnp.stack([normals @ t_hat, normals @ n_hat], axis=-1)  # (4, 2)
    psi1 = hdot + cbf.alpha1 * h
    b = -(cbf.alpha1 * hdot + cbf.alpha2 * psi1)
    return A, b


def _urban_surface_constraint(cbf, cfg, surface, hmap, pos, psi, speed, gamma, ground_vel, authority):
    """Look-ahead vertical constraint over the validated combined top surface.

    Raster roofs are discontinuous, so a local terrain gradient is not useful at
    a facade.  The new rung instead samples the current top and the top reached
    after one decision plus gamma-actuator time constant.  The resulting
    secant slope is conservative at the artifact resolution and remains a
    fixed-shape JAX computation.  Unknown coverage retains the artifact
    contract's explicit terrain-only semantics.
    """
    horizon = cfg.dt + cfg.airframe.tau_gamma / jnp.maximum(authority, 1e-3)
    ahead = pos + horizon * ground_vel
    top0, building0, _ = urban_mod.sample(surface, hmap, cfg.terrain, pos[0], pos[1])
    # Endpoint-only lookahead would tunnel over a narrow roof for exactly the
    # same reason endpoint-only collision detection does. A bounded broad-phase
    # ray samples the validated raster between now and the delayed response.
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
    denom = speed * jnp.cos(gamma) * authority / jnp.maximum(cfg.airframe.tau_gamma, 1e-3)
    gamma_min = gamma + need / jnp.maximum(denom, 1e-3)
    return jnp.clip(gamma_min, -cfg.airframe.gamma_max, cfg.airframe.gamma_max), building0 | building1


def _project_qp(u0, A, b, lo, hi, n_iters: int, w=None):
    """min ||W^(1/2)(u - u0)||^2 s.t. A u >= b, lo <= u <= hi.

    Cyclic projection in the metric induced by the diagonal weight `w`: the
    projection onto {a.u >= b} becomes u += viol * (W^-1 a) / (a' W^-1 a).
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
    """Independent exact 2-D active-set oracle for held-out verification.

    This NumPy-only routine is never used by training.  It enumerates the
    unconstrained point, every single-boundary weighted projection, and every
    pairwise boundary intersection (including the action box), then selects the
    feasible minimum.  Empty intersections fail closed with ``(nan, false)``.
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
):
    """Return `(safe_action, feasible)`. Safe action is the closest admissible
    action to the policy's, in the same [-1, 1]^3 space.
    """
    af = cfg.airframe
    phi_lim = jnp.arccos(1.0 / af.n_max)
    a_lat_max = G0 * jnp.tan(phi_lim)

    # policy action -> requested accelerations
    phi_cmd = action[0] * phi_lim
    a_lat_pol = G0 * jnp.tan(phi_cmd)
    speed_cmd = af.v_stall + 0.5 * (action[2] + 1.0) * (af.v_max - af.v_stall)
    a_long_pol = (speed_cmd - speed) / af.tau_speed

    vel = jnp.array([speed * jnp.cos(gamma) * jnp.cos(psi), speed * jnp.cos(gamma) * jnp.sin(psi), speed * jnp.sin(gamma)])

    if cbf.enable_envelope:
        A, b = _envelope_constraints(cbf, pos, vel, known_centers, known_radii, known_active)
    else:
        A = jnp.zeros((known_centers.shape[0], 2))
        b = jnp.full((known_centers.shape[0],), -1e9)

    if cbf.enable_bounds:
        Ab, bb = _bounds_constraints(cbf, cfg, pos, vel)
        A = jnp.concatenate([A, Ab], axis=0)
        b = jnp.concatenate([b, bb], axis=0)

    lo = jnp.array([-cbf.a_long_max, -a_lat_max])
    hi = jnp.array([cbf.a_long_max, a_lat_max])
    w = jnp.array([cbf.w_long, 1.0])
    u, feasible = _project_qp(jnp.array([a_long_pol, a_lat_pol]), A, b, lo, hi, cbf.n_iters, w)

    # accelerations -> action
    a_long, a_lat = u[0], u[1]
    phi_safe = jnp.arctan(a_lat / G0)
    a0 = jnp.clip(phi_safe / phi_lim, -1.0, 1.0)
    speed_safe = jnp.clip(speed + a_long * af.tau_speed, af.v_stall, af.v_max)
    a2 = jnp.clip(2.0 * (speed_safe - af.v_stall) / (af.v_max - af.v_stall) - 1.0, -1.0, 1.0)

    a1 = action[1]
    if cbf.enable_terrain:
        gamma_from_roc = jnp.arcsin(jnp.clip(af.roc_max / jnp.maximum(speed, af.v_stall), -1.0, 1.0))
        gamma_lim = jnp.minimum(af.gamma_max, gamma_from_roc)
        gamma_min = _terrain_constraint(cbf, cfg, hmap, pos, psi, speed, gamma)
        # This vertical correction is separate from the horizontal feasibility test.
        # The normalized command can saturate before reaching the requested angle.
        a1 = jnp.maximum(a1, jnp.clip(gamma_min / gamma_lim, -1.0, 1.0))

    return jnp.stack([a0, a1, a2]), feasible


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
):
    """New-rung CBF with executable-authority and typed reason diagnostics.

    The wind input is the actor-visible local estimate (mean plus estimated
    gust), never future profile truth.  Density is likewise the onboard
    estimate.  This remains an attempted backstop: ``feasible`` reports the
    projected intersection and the authority bit is set when it is empty.
    """
    af = cfg.airframe
    rho = jnp.clip(estimated_density_ratio, 0.35, 1.25)
    authority = jnp.clip(jnp.sqrt(rho), 0.55, 1.10)
    phi_lim = jnp.arccos(1.0 / af.n_max)

    # One-step executable authority: invert the same first-order actuator lag
    # used by step_atmosphere rather than pretending the commanded bank exists
    # instantaneously.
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
    a_long_lo = jnp.maximum(-cbf.a_long_max * authority, (af.v_stall - speed) / jnp.maximum(cfg.dt, 1e-3))
    a_long_hi = jnp.minimum(cbf.a_long_max * authority, (af.v_max - speed) / jnp.maximum(cfg.dt, 1e-3))

    c, s = jnp.cos(gamma), jnp.sin(gamma)
    air_vel = jnp.array([speed * c * jnp.cos(psi), speed * c * jnp.sin(psi), speed * s])
    ground_vel = air_vel + estimated_wind_enu
    u0 = jnp.array([a_long_pol, a_lat_pol])

    if cbf.enable_envelope:
        At, bt = _envelope_constraints(cbf, pos, ground_vel, known_centers, known_radii, known_active)
    else:
        At = jnp.zeros((known_centers.shape[0], 2))
        bt = jnp.full((known_centers.shape[0],), -1e9)
    threat_active = jnp.any(known_active & ((At @ u0) < bt - 1e-3))

    if cbf.enable_bounds:
        Ab, bb = _bounds_constraints(cbf, cfg, pos, ground_vel, bounds)
        bounds_active = jnp.any((Ab @ u0) < bb - 1e-3)
        A, b = jnp.concatenate([At, Ab], 0), jnp.concatenate([bt, bb], 0)
    else:
        bounds_active = jnp.bool_(False)
        A, b = At, bt

    lo = jnp.array([a_long_lo, a_lat_lo])
    hi = jnp.array([a_long_hi, a_lat_hi])
    u, feasible = _project_qp(u0, A, b, lo, hi, cbf.n_iters, jnp.array([cbf.w_long, 1.0]))

    # Convert the achievable next-step accelerations back to command space.
    next_phi = jnp.arctan(u[1] / G0)
    safe_phi_cmd = phi + (next_phi - phi) / jnp.maximum(bank_fraction, 1e-3)
    a0 = jnp.clip(safe_phi_cmd / phi_lim, -1.0, 1.0)
    safe_speed_cmd = speed + u[0] * cfg.dt / jnp.maximum(speed_fraction, 1e-3)
    a2 = jnp.clip(2.0 * (safe_speed_cmd - af.v_stall) / (af.v_max - af.v_stall) - 1.0, -1.0, 1.0)

    a1 = action[1]
    terrain_active = jnp.bool_(False)
    urban_active = jnp.bool_(False)
    if cbf.enable_terrain:
        if cfg.urban.enabled:
            if urban_surface is None:
                raise ValueError("urban CBF requires the validated urban obstacle surface")
            gamma_min, building_ahead = _urban_surface_constraint(
                cbf, cfg, urban_surface, hmap, pos, psi, speed, gamma, ground_vel, authority
            )
        else:
            gamma_min = _terrain_constraint(cbf, cfg, hmap, pos, psi, speed, gamma)
            building_ahead = jnp.bool_(False)
        gamma_from_roc = jnp.arcsin(jnp.clip(af.roc_max / jnp.maximum(speed, af.v_stall), -1.0, 1.0))
        gamma_lim = jnp.minimum(af.gamma_max, gamma_from_roc) * authority
        # The horizontal projection already set feasible. A climb demand beyond
        # the available angle saturates here without changing that flag. A terrain
        # reason bit records an intervention, even if the climb falls short.
        required = jnp.clip(gamma_min / jnp.maximum(gamma_lim, 1e-3), -1.0, 1.0)
        raised = required > action[1] + 1e-6
        a1 = jnp.maximum(a1, required)
        urban_active = raised & building_ahead
        terrain_active = raised & ~building_ahead

    bits = jnp.uint16(0)
    bits |= jnp.where(terrain_active, jnp.uint16(CBF_REASON_TERRAIN), jnp.uint16(0))
    bits |= jnp.where(urban_active, jnp.uint16(CBF_REASON_URBAN), jnp.uint16(0))
    bits |= jnp.where(threat_active, jnp.uint16(CBF_REASON_THREAT), jnp.uint16(0))
    bits |= jnp.where(bounds_active, jnp.uint16(CBF_REASON_BOUNDS), jnp.uint16(0))
    bits |= jnp.where(~feasible, jnp.uint16(CBF_REASON_AUTHORITY), jnp.uint16(0))
    return jnp.stack([a0, jnp.clip(a1, -1.0, 1.0), a2]), feasible, bits


def make_filter(cbf: CBFConfig, cfg: EnvConfig):
    """Vectorised over the blue cohort. `known_*` come from the observation, so
    the filter only ever uses envelopes the aircraft has actually sensed --
    it is not allowed to cheat with ground truth.
    """

    def filt(hmap, actions, air, known_centers, known_radii, known_active):
        return jax.vmap(filter_action, in_axes=(None, None, None, 0, 0, 0, 0, 0, 0, 0, 0, 0))(
            cbf, cfg, hmap, actions, air.pos, air.psi, air.gamma, air.phi, air.speed,
            known_centers, known_radii, known_active,
        )

    return filt


def make_policy_filter(cbf: CBFConfig, cfg: EnvConfig, *, urban_surface=None):
    """Build an `action_filter(state, obs, action) -> (action, feasible)` for
    `NaigosEnv.rollout`.

    `a_exec = filter(a_policy, state)` -- the Nomos contract. The envelopes come
    out of the OBSERVATION, so the filter is limited to what each aircraft has
    actually sensed; it never sees the ground-truth threat list. Ego kinematics
    and the DEM come from the state, because absolute position is not in a
    local, ego-frame observation and the terrain barrier needs it.
    """
    from ..env.obs import known_envelopes

    vfilt = jax.vmap(filter_action, in_axes=(None, None, None, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    physics_diagnostics = cfg.weather.enabled or cfg.urban.enabled
    if cfg.urban.enabled and urban_surface is None:
        raise ValueError("urban CBF requires the validated urban obstacle surface")

    # hmap varies per world but not per aircraft. Keep it outside the helper so
    # a validated UrbanSurface remains a construction-time closure, never an
    # environment-state payload or a file read inside jit.
    def diagnostics(state, action, centers, radii, active):
        def one(a, p, ps, ga, ph, sp, ce, ra, ac, wi, de):
            return filter_action_diagnostics(
                cbf, cfg, state.hmap, a, p, ps, ga, ph, sp,
                ce, ra, ac, wi, de, state.bounds, urban_surface,
            )

        return jax.vmap(one)(
            action, state.air.pos, state.air.psi, state.air.gamma, state.air.phi, state.air.speed,
            centers, radii, active,
            state.weather.estimated_wind_enu, state.weather.estimated_density_ratio,
        )

    def action_filter(state, obs, action):
        centers, radii, active = known_envelopes(cfg, obs, state.air.pos, state.air.psi)
        if physics_diagnostics:
            safe, feasible, reasons = diagnostics(state, action, centers, radii, active)
        else:
            safe, feasible = vfilt(
                cbf, cfg, state.hmap, action,
                state.air.pos, state.air.psi, state.air.gamma, state.air.phi, state.air.speed,
                centers, radii, active,
            )
        # a dead or arrived aircraft is frozen anyway; leave its action alone so
        # the feasibility statistic is not polluted by aircraft that are not flying
        flying = state.alive & ~state.reached & ~state.resource.diverted
        safe = jnp.where(flying[:, None], safe, action)
        feasible = feasible & flying
        if physics_diagnostics:
            return safe, feasible, jnp.where(flying, reasons, jnp.uint16(0))
        return safe, feasible

    return action_filter
