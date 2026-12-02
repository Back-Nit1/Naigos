"""Bayesian search planner for the rescue mission. NumPy only.

It never receives a hidden position: the only inputs are the area, a prior, the
aircraft's own state, camera detections and the threats the caller can perceive.
Design, evidence and limits: docs/RESCUE_SEARCH.md.

Call `observe` once per simulation step, then `targets`.
"""

from __future__ import annotations

import math

import numpy as np

# Geometry of naigos.vision.camera.CameraConfig / project_point (square image).
# Copied, because importing naigos.vision from here is not allowed.
FOV_DEG = 70.0
MAX_RANGE_M = 6000.0
_TAN = math.tan(math.radians(FOV_DEG / 2))

# ASSUMED sensor model. None of these numbers comes from real imagery.
PD_MAX = 0.90
P_UNDETECTABLE = 0.05  # chance a group cannot be seen however often it is flown over
P_FALSE = 1e-3  # false markers per look
LOG_LR_MAX = math.log(1e4)  # most a cell can gain from sightings, so misses can undo it
LOOK_GAP_STEPS = 15  # observe() calls a cell must be out of view before a new look counts
SWEEP_SWATHS = 3.0  # how much of the ground on the way counts; tuned on benchmark seeds 1000-1149
TURN_RADIUS_M = 1500.0  # about 120 m/s at 45 degrees of bank; a faster plane needs more

_OFF_1 = np.zeros(1)
_OFF_3 = np.array([-1.0, 0.0, 1.0]) / 3.0
_FOV_HALF_RAD = math.radians(FOV_DEG / 2)
_SIN_FOV_HALF = math.sin(_FOV_HALF_RAD)


def detection_probability(x_img, y_img, slant, alt_agl, phi):
    """ASSUMED Pd of one look. Image coordinates are -1..1 across the frame."""
    altitude = 1.0 / (1.0 + (alt_agl / 4500.0) ** 4)
    blur = 1.0 - 0.7 * min(1.0, max(0.0, (abs(phi) - 0.18) / 0.35))
    off_centre = 1.0 - 0.2 * (x_img**2 + y_img**2)
    seen = (np.abs(x_img) <= 1) & (np.abs(y_img) <= 1) & (slant <= MAX_RANGE_M)
    return np.where(seen, PD_MAX * altitude * blur * off_centre, 0.0)


def look(dx, dy, psi, phi, alt_agl):
    """Pd at ground offsets (dx east, dy north). Same projection as the camera."""
    h = max(float(alt_agl), 5.0)
    c, s = math.cos(psi), math.sin(psi)
    forward, right = dx * c + dy * s, dx * s - dy * c
    cp, sp = math.cos(phi), math.sin(phi)
    z = right * sp + h * cp
    ok = z > 1.0
    z = np.where(ok, z, 1.0)
    x, y = (right * cp - h * sp) / z / _TAN, -forward / z / _TAN
    slant = np.sqrt(dx * dx + dy * dy + h * h)
    return np.where(ok, detection_probability(x, y, slant, h, phi), 0.0)


def path_length(dx, dy, psi, radius):
    """Turn-then-straight distance; inf for a point inside either turning circle."""
    c, s = math.cos(psi), math.sin(psi)
    fwd = dx * c + dy * s
    side = np.abs(-dx * s + dy * c) - radius
    d2 = fwd * fwd + side * side
    r2 = radius * radius
    reach = d2 >= r2 * (1.0 - 1e-9)
    turn = (np.arctan2(side, fwd) - np.arccos(np.minimum(radius / np.sqrt(np.maximum(d2, 1.0)), 1.0))
            + math.pi / 2)
    turn = np.mod(turn + 1e-6, 2.0 * math.pi)  # the nudge keeps dead ahead at 0, not a full circle
    return np.where(reach, radius * turn + np.sqrt(np.maximum(d2 - r2, 0.0)), np.inf)


class SearchPlanner:
    def __init__(self, bounds, n_planes, cell_m=500.0, prior=None, seed=0,
                 turn_radius_m=TURN_RADIUS_M):
        """prior: None (uniform), (x, y, uncertainty_radius_m), or a belief-shaped array."""
        self.x0, self.x1, self.y0, self.y1 = map(float, bounds)
        if not (self.x1 > self.x0 and self.y1 > self.y0 and cell_m > 0):
            raise ValueError("bounds must be (x_min, x_max, y_min, y_max) and cell_m > 0")
        self.n = int(n_planes)
        self.nx = max(1, math.ceil((self.x1 - self.x0) / cell_m))
        self.ny = max(1, math.ceil((self.y1 - self.y0) / cell_m))
        self.dx = (self.x1 - self.x0) / self.nx
        self.dy = (self.y1 - self.y0) / self.ny
        self.R = float(turn_radius_m)
        self.xc = self.x0 + (np.arange(self.nx) + 0.5) * self.dx
        self.yc = self.y0 + (np.arange(self.ny) + 0.5) * self.dy
        shape = (self.ny, self.nx)  # row 0 is the south edge

        if prior is None:
            p = np.ones(shape)
        elif np.shape(prior) == (3,):
            px, py, r = map(float, prior)
            if not r > 0:
                raise ValueError("uncertainty radius must be positive")
            g = np.exp(-2.0 * self._dist2(px, py) / r**2)  # radius = 2 sigma
            # 5 % spread over the whole area, because the report may be wrong.
            p = 0.05 / g.size + (0.95 * g / g.sum() if g.sum() > 0 else 0.0)
        else:
            p = np.array(prior, dtype=float)
            if p.shape != shape or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
                raise ValueError(f"prior must be a non-negative array of shape {shape}")
        self._prior = p / p.sum()

        self._log_miss = np.zeros(shape)  # product of (1 - Pd) over independent looks
        self._log_hit = np.zeros(shape)  # sightings
        self._resolved = np.zeros(shape, bool)
        self._look_pd = np.zeros((self.n, *shape), np.float32)
        self._look_step = np.full((self.n, *shape), -(10**6), np.int32)
        self._contact = [None] * self.n  # (x, y, confidence, step) of each plane's last sighting
        self._alt = np.full(self.n, 900.0)
        self._step = 0
        self._belief = self._findable = None

        st = self._stride = max(1, math.ceil(math.sqrt(self.nx * self.ny / 2500.0)))
        self._cj, self._ci = (a.ravel() for a in np.meshgrid(
            np.minimum(np.arange(0, self.nx, st) + st // 2, self.nx - 1),
            np.minimum(np.arange(0, self.ny, st) + st // 2, self.ny - 1)))
        self._cx, self._cy = self.xc[self._cj], self.yc[self._ci]
        # Equal scores are common on a uniform map; the seed decides between them.
        self._tie = 1.0 + 1e-3 * np.random.default_rng(seed).random(self._cx.size)
        self._goal = [None] * self.n  # (candidate index, gain when chosen)
        self._cum = np.zeros((self.ny + 1, self.nx + 1), dtype=np.float64)
        self._n_c_cols = len(range(0, self.nx, st))
        self._n_c_rows = len(range(0, self.ny, st))
        self._inv_dx = 1.0 / self.dx
        self._inv_dy = 1.0 / self.dy
        self._inv_dx_st = 1.0 / (self.dx * st)
        self._inv_dy_st = 1.0 / (self.dy * st)

    def _dist2(self, x, y):
        return (self.xc[None] - x) ** 2 + (self.yc[:, None] - y) ** 2

    # ------------------------------------------------------------- evidence
    def _window(self, x, y, r):
        j0 = max(0, min(self.nx, int(math.floor((x - r - self.x0) * self._inv_dx))))
        j1 = max(0, min(self.nx, int(math.floor((x + r - self.x0) * self._inv_dx)) + 1))
        i0 = max(0, min(self.ny, int(math.floor((y - r - self.y0) * self._inv_dy))))
        i1 = max(0, min(self.ny, int(math.floor((y + r - self.y0) * self._inv_dy)) + 1))
        return slice(i0, i1), slice(j0, j1)

    def observe(self, pos_enu, psi, phi, alt_agl, alive, detections):
        """One camera frame per plane. detections[i]: None or (est_x, est_y, confidence)."""
        self._step += 1
        self._belief = None
        for i in range(self.n):
            if not alive[i]:
                continue
            x, y = float(pos_enu[i][0]), float(pos_enu[i][1])
            psi_i, phi_i, agl_i = float(psi[i]), float(phi[i]), float(alt_agl[i])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(psi_i)
                    and math.isfinite(phi_i) and math.isfinite(agl_i)):
                continue
            h, det = max(agl_i, 5.0), detections[i]
            self._alt[i] = h
            if h < MAX_RANGE_M:
                self._miss(i, x, y, psi_i, phi_i, h, sighting=det is not None)
                if det is not None:
                    ex, ey, conf = float(det[0]), float(det[1]), float(det[2])
                    if math.isfinite(ex) and math.isfinite(ey) and math.isfinite(conf):
                        self._hit(i, ex, ey, conf, phi_i, h)

    def _miss(self, i, x, y, psi, phi, h, sighting):
        a = min(abs(phi) + _FOV_HALF_RAD, 1.5)
        # Farthest corner of the (banked) footprint, so only nearby cells are evaluated.
        reach = h * math.hypot(math.tan(a), _SIN_FOV_HALF / math.cos(a))
        reach = min(reach, math.sqrt(MAX_RANGE_M**2 - h * h))
        si, sj = self._window(x, y, reach)
        if si.start == si.stop or sj.start == sj.stop:
            return
        # 3 x 3 points per cell, so a swath narrower than a cell earns partial credit;
        # one is enough (and nine times cheaper) when the swath spans many cells.
        wide = 2 * h * _TAN > 6 * max(self.dx, self.dy)
        off = _OFF_1 if wide else _OFF_3
        m = off.size
        gx = (self.xc[sj, None] + off * self.dx).ravel() - x
        gy = (self.yc[si, None] + off * self.dy).ravel() - y
        pd = look(gx[None], gy[:, None], psi, phi, h)
        if m > 1:
            pd = pd.reshape(gy.size // m, m, gx.size // m, m).mean(axis=(1, 3))
        # Consecutive frames are one look: it is worth its best Pd, not the product.
        step, best = self._look_step[i][si, sj], self._look_pd[i][si, sj]
        old = np.where(self._step - step > LOOK_GAP_STEPS, 0.0, best)
        seen = pd > 0
        # The detector reports only the largest blob, so a frame with a sighting
        # says nothing about the rest of the ground in view.
        new = old if sighting else np.maximum(old, pd)
        self._log_miss[si, sj] += np.where(seen, np.log1p(-new) - np.log1p(-old), 0.0)
        self._look_pd[i][si, sj] = np.where(seen, new, best)
        self._look_step[i][si, sj] = np.where(seen, self._step, step)

    def _hit(self, i, ex, ey, conf, phi, h):
        if not (self.x0 <= ex <= self.x1 and self.y0 <= ey <= self.y1):
            return
        conf = min(max(conf, 0.0), 1.0)
        sigma = math.sqrt((60.0 + 0.05 * h + 100.0 * abs(phi)) ** 2 + self.dx * self.dy / 12)
        c, old = self._contact[i], 0.0
        if c and self._step - c[3] <= LOOK_GAP_STEPS and math.hypot(
                ex - c[0], ey - c[1]) < 4 * sigma:
            old = c[2]  # the same sighting continuing: only added confidence is news
        self._contact[i] = (ex, ey, max(old, conf), self._step)
        if conf <= old:
            return
        si, sj = self._window(ex, ey, 4 * sigma)
        dist2_win = (self.xc[sj][None] - ex) ** 2 + (self.yc[si][:, None] - ey) ** 2
        g = np.exp(-dist2_win / (2 * sigma**2))
        # P(report here | group in this cell) over P(report here | false alarm in the frame).
        lr = (2 * h * _TAN) ** 2 / (2 * math.pi * sigma**2) / P_FALSE
        hit = self._log_hit[si, sj] + np.log1p(lr * conf * g) - np.log1p(lr * old * g)
        # Scale, do not clip: clipping would flatten the peak into a plateau.
        self._log_hit[si, sj] = hit * min(1.0, LOG_LR_MAX / max(hit.max(initial=0.0), 1e-9))

    def mark_resolved(self, x, y, radius_m):
        """A group was recovered here, or the marker was checked and rejected."""
        d = np.sqrt(self._dist2(x, y))
        inside = d <= radius_m
        i, j = int((y - self.y0) // self.dy), int((x - self.x0) // self.dx)
        if 0 <= i < self.ny and 0 <= j < self.nx:
            inside[i, j] = True
        self._resolved |= inside
        # The sighting also raised neighbouring cells; that halo goes with it.
        self._log_hit[d <= radius_m + 4 * math.hypot(self.dx, self.dy)] = 0.0
        self._contact = [None] * self.n
        self._belief = None

    def _update(self):
        if self._belief is not None:
            return
        # An undetectable group explains misses, but cannot have caused a sighting.
        f = self._prior * (1 - P_UNDETECTABLE) * np.exp(self._log_miss + self._log_hit)
        f[self._resolved] = 0.0
        b = f + np.where(self._resolved, 0.0, self._prior * P_UNDETECTABLE)
        if b.sum() <= 0:  # the prior allows nothing that is left: anywhere else, else anywhere
            b = f = (~self._resolved if not self._resolved.all() else self._resolved).astype(float)
        self._belief, self._findable = b / b.sum(), f / b.sum()
        self._belief.flags.writeable = False

    @property
    def belief(self):
        """P(an unresolved group is here). Sums to 1; row 0 is the south edge."""
        self._update()
        return self._belief

    @property
    def coverage(self):
        """Mean probability, over the area, that a visible group would have been seen."""
        done = np.where(self._resolved, 1.0, -np.expm1(self._log_miss))
        return float(np.clip(done.mean(), 0.0, 1.0))

    # -------------------------------------------------------------- targets
    def _risk_grid(self, risk):
        a = np.asarray(risk, dtype=float)
        if a.shape == (self.ny, self.nx):
            return np.clip(np.nan_to_num(a, nan=1.0), 0.0, 1.0)
        out = np.zeros((self.ny, self.nx))
        for x, y, r in a.reshape(-1, 3):
            out[self._dist2(x, y) <= r * r] = 1.0
        return out

    def targets(self, pos_enu, psi, alive, risk=None):
        """Where each plane should fly next, (n_planes, 2).

        risk: belief-shaped grid in [0, 1], or rows of (x, y, radius), for the
        threats the planes can perceive now. A dead plane's row is its own position.
        """
        pos = np.asarray(pos_enu, dtype=float)[:, :2]
        out = np.where(np.isfinite(pos), pos, [(self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2])
        live = [i for i in range(self.n)
                if alive[i] and math.isfinite(float(pos[i, 0]))
                and math.isfinite(float(pos[i, 1])) and math.isfinite(float(psi[i]))]
        self._goal = [g if i in live else None for i, g in enumerate(self._goal)]
        self._update()
        b, rg, safe = self._findable, None, True
        if risk is not None and np.size(risk):
            rg = self._risk_grid(risk)
            b = np.where(rg >= 0.5, 0.0, b)
            safe = rg[self._ci, self._cj] < 0.5
        cum = self._cum
        np.cumsum(b, 0, out=cum[1:, 1:])
        np.cumsum(cum[1:, 1:], 1, out=cum[1:, 1:])
        n_rows_m1 = self._n_c_rows - 1
        n_cols_m1 = self._n_c_cols - 1
        for i in live:
            x, y = float(pos[i, 0]), float(pos[i, 1])
            swath = 2 * min(self._alt[i], 4500.0) * _TAN
            hi, hj = (max(self._stride, round(swath / d)) // 2 for d in (self.dy, self.dx))
            i0, i1 = np.maximum(self._ci - hi, 0), np.minimum(self._ci + hi + 1, self.ny)
            j0, j1 = np.maximum(self._cj - hj, 0), np.minimum(self._cj + hj + 1, self.nx)
            gain = np.maximum(cum[i1, j1] - cum[i0, j1] - cum[i1, j0] + cum[i0, j0], 1e-15)
            dx, dy = self._cx - x, self._cy - y
            d2 = dx * dx + dy * dy
            path = path_length(dx, dy, float(psi[i]), self.R)
            # Already under the camera: nothing to fly to.
            half_swath = swath * 0.5
            path = np.where(d2 < half_swath * half_swath, np.inf, path)
            # Constant speed, so distance stands in for time.
            # A long straight leg also earns what it sweeps on the way, which is what
            # stops a fixed-wing plane turning for every nearby scrap.
            field = gain.reshape(self._n_c_rows, self._n_c_cols)
            y_off = (y - self.y0) * self._inv_dy_st
            x_off = (x - self.x0) * self._inv_dx_st
            dy_st = dy * self._inv_dy_st
            dx_st = dx * self._inv_dx_st
            swept = 0.0
            for t in (0.25, 0.5, 0.75):
                ii = np.clip((y_off + t * dy_st).astype(np.intp), 0, n_rows_m1)
                jj = np.clip((x_off + t * dx_st).astype(np.intp), 0, n_cols_m1)
                swept = swept + field[ii, jj]
            swept *= (1.0 / 3.0)
            # Never more per swath than the end point, so a sighting is flown to, not past.
            straight = np.minimum(np.sqrt(d2) / swath, SWEEP_SWATHS)
            score = (gain + np.minimum(swept, gain) * straight) / (path + half_swath) * self._tie
            if rg is not None:
                exposure = 0.0
                for t in (0.2, 0.4, 0.6, 0.8, 1.0):
                    ii = np.clip(((y + t * dy - self.y0) * self._inv_dy).astype(np.intp), 0, self.ny - 1)
                    jj = np.clip(((x + t * dx - self.x0) * self._inv_dx).astype(np.intp), 0, self.nx - 1)
                    exposure = exposure + rg[ii, jj]
                score = np.where(safe, 1.0, 1e-12) * score * np.exp(-3.0 * exposure)
            for k in live:  # leave alone what another plane is already going to
                if k != i and self._goal[k] is not None:
                    g = self._goal[k][0]
                    gx_d = self._cx - self._cx[g]
                    gy_d = self._cy - self._cy[g]
                    lim2 = (1.5 * swath) ** 2
                    score = np.where(gx_d * gx_d + gy_d * gy_d < lim2, score * 1e-9, score)
            best, keep = int(np.argmax(score)), self._goal[i]
            # Stay with a goal unless it is spent, unreachable or clearly beaten.
            if (keep is None or not np.isfinite(path[keep[0]]) or gain[keep[0]] < 0.5 * keep[1]
                    or score[best] > 1.5 * score[keep[0]]):
                self._goal[i] = (best, gain[best])
            c = self._goal[i][0]
            out[i] = self._cx[c], self._cy[c]
            block = b[i0[c]:i1[c], j0[c]:j1[c]]
            bi, bj = divmod(int(np.argmax(block)), block.shape[1])
            if block.size > 8 and block[bi, bj] > 0.25 * block.sum():
                tx, ty = self.xc[j0[c] + bj], self.yc[i0[c] + bi]
                if np.isfinite(path_length(tx - x, ty - y, float(psi[i]), self.R)):
                    out[i] = tx, ty  # aim at the sighting, not the middle of its block
        return out
