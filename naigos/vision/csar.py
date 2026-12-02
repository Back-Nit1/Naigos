"""CSAR (Combat Search and Rescue) mission controller driven by downward EO vision.

Coordinates non-offensive survivor search, circle-back re-acquisition, SAR pose
verification, pickup loiter/docking, and friendly-boundary exfiltration.

Hard invariants:
  * Blue actions emitted by `steer_actions` are ALWAYS 3 continuous flight
    controls `(bank_cmd, gamma_cmd, throttle_cmd)` in `[-1, 1]^3`.
  * Yields control back to the evasive RL policy whenever threat lock is high
    (`max_lock > 0.35`).
  * Lives entirely outside `naigos/env/`, `naigos/rl/`, and `naigos/data/`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .camera import CameraConfig, DownwardCamera
from .detector import VisionDetection, VisionPipeline


MISSION_CATALOG: dict[str, dict[str, Any]] = {
    "csar": {
        "name": "Combat Search and Rescue (CSAR)",
        "category": "Personnel Recovery",
        "description": (
            "Locate isolated personnel via downward EO distress markers, circle back "
            "to verify SAR arm signals and LZ clearance, loiter for extraction, and exfiltrate."
        ),
        "phases": ("SEARCH", "CIRCLE_BACK", "VERIFY", "PICKUP_DOCK", "EXFIL"),
        "sensors": ("Downward EO Camera", "OpenCV HSV/Canny", "MediaPipe SAR Pose"),
        "action_space": ("bank_cmd", "gamma_cmd", "throttle_cmd"),
        "offensive_capabilities": False,
        "status": "active",
    },
    "isr": {
        "name": "Intelligence, Surveillance & Reconnaissance (ISR)",
        "category": "Reconnaissance",
        "description": (
            "Terrain-masked optical/RF corridor sweep over areas of interest without "
            "entering SAM engagement envelopes."
        ),
        "phases": ("INGRESS", "COLLECTION_ORBIT", "RECON_PASS", "EGRESS"),
        "sensors": ("Downward EO Camera", "RWR Threat Estimator"),
        "action_space": ("bank_cmd", "gamma_cmd", "throttle_cmd"),
        "offensive_capabilities": False,
        "status": "concept",
    },
    "medevac_airdrop": {
        "name": "MEDEVAC / Precision Resupply Airdrop",
        "category": "Logistics & Medical",
        "description": (
            "Verify friendly ground marker and unobstructed drop zone before low-speed "
            "precision medical or supply release."
        ),
        "phases": ("TRANSIT", "DZ_VERIFY", "DROP_RUN", "EXFIL"),
        "sensors": ("Downward EO Camera", "Canny DZ Clearance"),
        "action_space": ("bank_cmd", "gamma_cmd", "throttle_cmd"),
        "offensive_capabilities": False,
        "status": "concept",
    },
    "comms_relay": {
        "name": "Airborne Communications Relay",
        "category": "C2 Support",
        "description": (
            "Maintain high-altitude line-of-sight relay station between isolated ground "
            "teams and friendly command posts while evading interceptors."
        ),
        "phases": ("CLIMB", "STATION_KEEPING", "EVADE_REPOSITION", "RTB"),
        "sensors": ("LOS Terrain Geometry", "RWR Threat Estimator"),
        "action_space": ("bank_cmd", "gamma_cmd", "throttle_cmd"),
        "offensive_capabilities": False,
        "status": "concept",
    },
    "maritime_sar": {
        "name": "Maritime Search and Rescue",
        "category": "Personnel Recovery",
        "description": (
            "Open-water expanding-square EO search for life rafts, dye markers, and "
            "distress strobes with survivor signal verification."
        ),
        "phases": ("SEARCH_GRID", "MARKER_LOCK", "SIGNAL_VERIFY", "RESCUE_COORD"),
        "sensors": ("Downward EO Camera", "Strobe Detector"),
        "action_space": ("bank_cmd", "gamma_cmd", "throttle_cmd"),
        "offensive_capabilities": False,
        "status": "concept",
    },
    "disaster_survey": {
        "name": "Disaster Damage Survey & Mapping",
        "category": "Humanitarian Response",
        "description": (
            "Rapid nadir EO mapping over flood/earthquake corridors to detect stranded "
            "civilians and clear landing zones for relief helicopters."
        ),
        "phases": ("CORRIDOR_SCAN", "HOTSPOT_INSPECT", "LZ_ASSESSMENT", "RTB"),
        "sensors": ("Downward EO Camera", "Canny Obstacle Density", "Pose Verifier"),
        "action_space": ("bank_cmd", "gamma_cmd", "throttle_cmd"),
        "offensive_capabilities": False,
        "status": "concept",
    },
}


@dataclass
class StrandedGroup:
    """Isolated personnel group awaiting CSAR extraction."""

    group_id: int
    pos_enu: tuple[float, float, float]
    count: int = 2
    signal: str = "Y_READY"
    state: str = "hidden"  # hidden | spotted | verifying | boarding | extracted
    boarding_s: float = 0.0
    boarding_required_s: float = 6.0
    assigned_plane: int | None = None
    lz_clutter: bool = False
    strobe: bool = True


@dataclass
class PlaneMissionState:
    """Per-aircraft CSAR state machine record."""

    plane_id: int
    phase: str = "SEARCH"  # SEARCH | CIRCLE_BACK | VERIFY | PICKUP_DOCK | EXFIL
    target_group_id: int | None = None
    estimated_target_enu: tuple[float, float, float] | None = None
    passengers_aboard: int = 0
    total_rescued: int = 0
    last_detection: VisionDetection | None = None
    circle_back_steps: int = 0


def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


class CSARMissionController:
    """Stateful downward-vision CSAR mission orchestrator and evasive-friendly guide."""

    def __init__(
        self,
        bounds: Sequence[float] = (0.0, 100_000.0, 0.0, 100_000.0),
        hmap: np.ndarray | None = None,
        cell_m: float = 1_500.0,
        *,
        n_planes: int = 4,
        n_groups: int = 3,
        seed: int = 0,
        camera_config: CameraConfig | None = None,
        pose_model_path: str | Path | None = None,
        boarding_required_s: float = 6.0,
        pickup_radius_m: float = 1_200.0,
        pickup_alt_agl_m: float = 900.0,
        exfil_target_enu: tuple[float, float, float] | None = None,
        groups: Sequence[StrandedGroup] | None = None,
        terrain_cfg: Any = None,
    ):
        self.bounds = tuple(float(v) for v in bounds)
        if len(self.bounds) != 4:
            raise ValueError("bounds must be (x_min, x_max, y_min, y_max)")
        self.hmap = None if hmap is None else np.asarray(hmap, dtype=np.float32)
        self.cell_m = float(getattr(terrain_cfg, "cell", cell_m))
        self.n_planes = int(n_planes)
        self.n_groups = int(n_groups)
        self.seed = int(seed)
        self.boarding_required_s = float(boarding_required_s)
        self.pickup_radius_m = float(pickup_radius_m)
        self.pickup_alt_agl_m = float(pickup_alt_agl_m)

        self.camera = DownwardCamera(camera_config or CameraConfig())
        self.vision = VisionPipeline(
            camera_config=self.camera.config,
            pose_model_path=pose_model_path,
        )

        self._rng = np.random.default_rng(self.seed)
        self._next_group_id = 1
        self.sim_t = 0.0

        x0, x1, y0, y1 = self.bounds
        w = max(x1 - x0, 1_000.0)
        h = max(y1 - y0, 1_000.0)
        self._custom_exfil = exfil_target_enu is not None
        if exfil_target_enu is not None:
            self.exfil_target_enu = tuple(float(v) for v in exfil_target_enu)
        else:
            ex_x = x0 + 0.08 * w
            ex_y = y0 + 0.5 * h
            ex_z = self._sample_ground(ex_x, ex_y) + 1_200.0
            self.exfil_target_enu = (float(ex_x), float(ex_y), float(ex_z))

        if groups is not None:
            self.groups = list(groups)
            if self.groups:
                self._next_group_id = max(g.group_id for g in self.groups) + 1
        else:
            self.groups = []
            self._spawn_groups(self.n_groups)

        self.planes = [PlaneMissionState(plane_id=i) for i in range(self.n_planes)]
        self._patrol_idx = [i % max(1, len(self.groups)) for i in range(self.n_planes)]
        self._patrol_waypoints = self._build_patrol_waypoints()
        self._wgs84_cache: dict[tuple[int, int, tuple[float, float, float]], tuple[float, float]] = {}

    def _sample_ground(self, x: float, y: float) -> float:
        """Pure-NumPy bilinear heightmap lookup matching `naigos.env.terrain`."""
        if self.hmap is None or self.hmap.size == 0:
            return 0.0
        ny, nx = self.hmap.shape
        fx = _clamp(x / self.cell_m, 0.0, max(nx - 1.0, 0.0))
        fy = _clamp(y / self.cell_m, 0.0, max(ny - 1.0, 0.0))
        x0 = int(math.floor(fx))
        y0 = int(math.floor(fy))
        x1 = min(x0 + 1, nx - 1)
        y1 = min(y0 + 1, ny - 1)
        tx = fx - x0
        ty = fy - y0
        h00 = float(self.hmap[y0, x0])
        h10 = float(self.hmap[y0, x1])
        h01 = float(self.hmap[y1, x0])
        h11 = float(self.hmap[y1, x1])
        top = h00 * (1.0 - tx) + h10 * tx
        bot = h01 * (1.0 - tx) + h11 * tx
        return top * (1.0 - ty) + bot * ty

    def _build_patrol_waypoints(self) -> list[list[tuple[float, float]]]:
        x0, x1, y0, y1 = self.bounds
        w = max(x1 - x0, 1_000.0)
        h = max(y1 - y0, 1_000.0)
        lanes = max(1, self.n_planes)
        routes: list[list[tuple[float, float]]] = []
        for i in range(self.n_planes):
            y_frac = 0.22 + 0.56 * ((i + 0.5) / lanes)
            ya = y0 + min(0.84, max(0.16, y_frac - 0.08)) * h
            yb = y0 + min(0.84, max(0.16, y_frac + 0.08)) * h
            routes.append([
                (x0 + 0.28 * w, ya),
                (x0 + 0.55 * w, yb),
                (x0 + 0.80 * w, ya),
                (x0 + 0.55 * w, ya),
            ])
        return routes

    def _spawn_groups(self, n: int) -> None:
        x0, x1, y0, y1 = self.bounds
        w = max(x1 - x0, 1_000.0)
        h = max(y1 - y0, 1_000.0)
        min_sep = 0.12 * min(w, h)

        placed: list[tuple[float, float]] = [
            (g.pos_enu[0], g.pos_enu[1]) for g in self.groups if g.state != "extracted"
        ]
        for _ in range(n):
            gx, gy = x0 + 0.5 * w, y0 + 0.5 * h
            for _attempt in range(24):
                cx = float(self._rng.uniform(x0 + 0.25 * w, x0 + 0.82 * w))
                cy = float(self._rng.uniform(y0 + 0.20 * h, y0 + 0.80 * h))
                if all(math.hypot(cx - px, cy - py) >= min_sep for px, py in placed):
                    gx, gy = cx, cy
                    break
                gx, gy = cx, cy
            placed.append((gx, gy))
            gz = self._sample_ground(gx, gy)
            count = int(self._rng.integers(2, 5))
            self.groups.append(
                StrandedGroup(
                    group_id=self._next_group_id,
                    pos_enu=(gx, gy, gz),
                    count=count,
                    signal="Y_READY",
                    state="hidden",
                    boarding_s=0.0,
                    boarding_required_s=self.boarding_required_s,
                    assigned_plane=None,
                    lz_clutter=False,
                    strobe=True,
                )
            )
            self._next_group_id += 1

    def _get_group(self, group_id: int | None) -> StrandedGroup | None:
        if group_id is None:
            return None
        for g in self.groups:
            if g.group_id == group_id:
                return g
        return None

    def _plane_exfil_target(self, plane_pos: np.ndarray) -> tuple[float, float, float]:
        if self._custom_exfil:
            return self.exfil_target_enu
        x0, x1, y0, y1 = self.bounds
        w = max(x1 - x0, 1_000.0)
        h = max(y1 - y0, 1_000.0)
        ex_x = x0 + 0.08 * w
        ex_y = float(np.clip(plane_pos[1], y0 + 0.16 * h, y0 + 0.84 * h))
        ex_z = self._sample_ground(ex_x, ex_y) + 1_200.0
        return (float(ex_x), float(ex_y), float(ex_z))

    def _est_world_from_detection(
        self,
        plane_pos: np.ndarray,
        psi: float,
        alt_agl: float,
        det: VisionDetection,
    ) -> tuple[float, float, float]:
        fwd_m, left_m = det.est_ground_offset_m
        c_psi, s_psi = math.cos(psi), math.sin(psi)
        wx = float(plane_pos[0] + fwd_m * c_psi - left_m * s_psi)
        wy = float(plane_pos[1] + fwd_m * s_psi + left_m * c_psi)
        wz = (
            self._sample_ground(wx, wy)
            if self.hmap is not None
            else float(plane_pos[2] - alt_agl)
        )
        return (wx, wy, wz)

    def _reset_plane(self, pstate: PlaneMissionState, *, release_group: bool = True) -> None:
        if release_group and pstate.target_group_id is not None:
            g = self._get_group(pstate.target_group_id)
            if g is not None and g.state != "extracted" and g.assigned_plane == pstate.plane_id:
                g.state = "hidden"
                g.assigned_plane = None
                g.boarding_s = 0.0
        pstate.phase = "SEARCH"
        pstate.target_group_id = None
        pstate.estimated_target_enu = None
        pstate.passengers_aboard = 0
        pstate.circle_back_steps = 0

    def on_retask(self, done_mask: np.ndarray | Sequence[bool]) -> None:
        """Reset CSAR state for planes that finished a sortie or were shot down and respawned."""
        mask = np.atleast_1d(np.asarray(done_mask, dtype=bool))
        for i in range(min(self.n_planes, mask.shape[0])):
            if mask[i]:
                self._reset_plane(self.planes[i], release_group=True)
                self.planes[i].last_detection = None

    def step(
        self,
        pos_enu: np.ndarray | Sequence[Sequence[float]],
        psi: np.ndarray | Sequence[float],
        gamma: np.ndarray | Sequence[float],
        phi: np.ndarray | Sequence[float],
        speed: np.ndarray | Sequence[float],
        alt_agl: np.ndarray | Sequence[float],
        alive: np.ndarray | Sequence[bool],
        dt: float,
        render_preview: bool = False,
    ) -> dict[str, Any]:
        """Advance CSAR mission state across all planes for one simulation step."""
        del gamma, speed  # kept in signature for uniform airframe telemetry
        pos_arr = np.atleast_2d(np.asarray(pos_enu, dtype=np.float64))
        psi_arr = np.atleast_1d(np.asarray(psi, dtype=np.float64))
        phi_arr = np.atleast_1d(np.asarray(phi, dtype=np.float64))
        alt_arr = np.atleast_1d(np.asarray(alt_agl, dtype=np.float64))
        alive_arr = np.atleast_1d(np.asarray(alive, dtype=bool))
        dt_f = max(float(dt), 0.0)
        self.sim_t += dt_f

        n = min(self.n_planes, pos_arr.shape[0])
        for i in range(n):
            pstate = self.planes[i]
            if not alive_arr[i]:
                self._reset_plane(pstate, release_group=True)
                pstate.last_detection = None
                continue

            frame = self.camera.render(
                pos_arr[i],
                float(psi_arr[i]),
                float(phi_arr[i]),
                float(alt_arr[i]),
                self.groups,
                sim_t=self.sim_t,
                seed=self.seed + i * 31,
            )
            det = self.vision.analyze(
                frame,
                float(alt_arr[i]),
                phi=float(phi_arr[i]),
                encode_preview=render_preview,
            )
            pstate.last_detection = det

            if pstate.phase == "SEARCH":
                if det.marker_found:
                    est_enu = self._est_world_from_detection(
                        pos_arr[i], float(psi_arr[i]), float(alt_arr[i]), det
                    )
                    best_g = None
                    best_d = max(5_000.0, float(alt_arr[i]) * 4.0)
                    for g in self.groups:
                        if g.state == "extracted":
                            continue
                        if g.assigned_plane is not None and g.assigned_plane != i:
                            continue
                        d = math.hypot(g.pos_enu[0] - est_enu[0], g.pos_enu[1] - est_enu[1])
                        if d < best_d:
                            best_d = d
                            best_g = g
                    if best_g is not None:
                        best_g.state = "spotted"
                        best_g.assigned_plane = i
                        pstate.target_group_id = best_g.group_id
                        pstate.estimated_target_enu = est_enu
                        pstate.phase = "CIRCLE_BACK"
                        pstate.circle_back_steps = 0

            elif pstate.phase == "CIRCLE_BACK":
                g = self._get_group(pstate.target_group_id)
                if g is None or g.state == "extracted":
                    self._reset_plane(pstate, release_group=False)
                    continue
                pstate.circle_back_steps += 1
                if det.marker_found and not det.is_blurry:
                    est_enu = self._est_world_from_detection(
                        pos_arr[i], float(psi_arr[i]), float(alt_arr[i]), det
                    )
                    if math.hypot(est_enu[0] - g.pos_enu[0], est_enu[1] - g.pos_enu[1]) < 3_000.0:
                        pstate.estimated_target_enu = est_enu

                target_enu = pstate.estimated_target_enu or g.pos_enu
                dist_xy = math.hypot(target_enu[0] - pos_arr[i, 0], target_enu[1] - pos_arr[i, 1])
                if (
                    pstate.circle_back_steps >= 1
                    and dist_xy <= 1_400.0
                    and alt_arr[i] <= 1_150.0
                    and abs(float(phi_arr[i])) <= 0.48
                ):
                    pstate.phase = "VERIFY"
                    g.state = "verifying"

            elif pstate.phase == "VERIFY":
                g = self._get_group(pstate.target_group_id)
                if g is None or g.state == "extracted":
                    self._reset_plane(pstate, release_group=False)
                    continue
                if det.marker_found and not det.is_blurry:
                    est_enu = self._est_world_from_detection(
                        pos_arr[i], float(psi_arr[i]), float(alt_arr[i]), det
                    )
                    if math.hypot(est_enu[0] - g.pos_enu[0], est_enu[1] - g.pos_enu[1]) < 2_500.0:
                        pstate.estimated_target_enu = est_enu

                    if det.pose_signal in ("Y_READY", "WAVING_URGENT", "PERSON_DETECTED") and det.lz_clear:
                        pstate.phase = "PICKUP_DOCK"
                        g.state = "boarding"
                    elif det.pose_signal == "N_ABORT":
                        g.state = "spotted"
                        g.assigned_plane = None
                        self._reset_plane(pstate, release_group=False)

            elif pstate.phase == "PICKUP_DOCK":
                g = self._get_group(pstate.target_group_id)
                if g is None or g.state == "extracted":
                    self._reset_plane(pstate, release_group=False)
                    continue
                dist_xy = math.hypot(g.pos_enu[0] - pos_arr[i, 0], g.pos_enu[1] - pos_arr[i, 1])
                if dist_xy <= self.pickup_radius_m and alt_arr[i] <= self.pickup_alt_agl_m:
                    g.state = "boarding"
                    g.boarding_s += dt_f
                    if g.boarding_s >= g.boarding_required_s:
                        g.state = "extracted"
                        pstate.passengers_aboard += g.count
                        pstate.total_rescued += g.count
                        pstate.phase = "EXFIL"
                        pstate.target_group_id = None
                        pstate.estimated_target_enu = self._plane_exfil_target(pos_arr[i])

            elif pstate.phase == "EXFIL":
                exfil_pt = pstate.estimated_target_enu or self._plane_exfil_target(pos_arr[i])
                dist_exfil = math.hypot(exfil_pt[0] - pos_arr[i, 0], exfil_pt[1] - pos_arr[i, 1])
                x0, x1, _, _ = self.bounds
                reached_west = (not self._custom_exfil) and (
                    pos_arr[i, 0] <= x0 + 0.12 * max(x1 - x0, 1_000.0)
                )
                if dist_exfil <= 3_000.0 or reached_west:
                    pstate.passengers_aboard = 0
                    pstate.phase = "SEARCH"
                    pstate.target_group_id = None
                    pstate.estimated_target_enu = None
                    pstate.circle_back_steps = 0

        # Keep live demos active once every group has been extracted, while
        # bounding total retained extracted history in long-running sessions.
        if self.groups and all(g.state == "extracted" for g in self.groups):
            max_retained = max(self.n_groups * 2, 6)
            if len(self.groups) > max_retained:
                self.groups = self.groups[-max_retained:]
                self._wgs84_cache.clear()
            self._spawn_groups(self.n_groups)

        return {
            "sim_t": float(self.sim_t),
            "total_rescued": int(sum(p.total_rescued for p in self.planes)),
            "phases": [p.phase for p in self.planes],
            "group_states": [g.state for g in self.groups],
            "readouts": [
                p.last_detection.readout if p.last_detection is not None else "Downward EO offline"
                for p in self.planes
            ],
        }

    def _search_target(self, plane_idx: int, pos_xy: np.ndarray) -> tuple[float, float]:
        """Pick an unspotted group corridor or patrol waypoint inside bounds."""
        unassigned = [
            g for g in self.groups
            if g.state == "hidden" and g.assigned_plane is None
        ]
        if unassigned:
            # Prefer a distinct group per plane so aircraft fan out across search targets
            target_g = unassigned[plane_idx % len(unassigned)]
            return (target_g.pos_enu[0], target_g.pos_enu[1])

        wps = self._patrol_waypoints[plane_idx]
        idx = self._patrol_idx[plane_idx] % len(wps)
        wx, wy = wps[idx]
        if math.hypot(wx - pos_xy[0], wy - pos_xy[1]) < 2_500.0:
            idx = (idx + 1) % len(wps)
            self._patrol_idx[plane_idx] = idx
            wx, wy = wps[idx]
        return (wx, wy)

    def steer_actions(
        self,
        base_actions: np.ndarray | Sequence[Sequence[float]],
        pos_enu: np.ndarray | Sequence[Sequence[float]],
        psi: np.ndarray | Sequence[float],
        gamma: np.ndarray | Sequence[float],
        phi: np.ndarray | Sequence[float],
        speed: np.ndarray | Sequence[float],
        alt_agl: np.ndarray | Sequence[float],
        alive: np.ndarray | Sequence[bool],
        max_lock: np.ndarray | Sequence[float],
    ) -> np.ndarray:
        """Blend evasive RL actions with CSAR flight guidance in `[-1, 1]^3`.

        Never adds a 4th action channel. When `max_lock > 0.35`, yields full
        authority back to the evasive RL policy so threats are dodged first.
        """
        del phi, speed  # kept in signature for callers passing full airframe state
        base = np.clip(np.atleast_2d(np.asarray(base_actions, dtype=np.float32)), -1.0, 1.0)
        pos_arr = np.atleast_2d(np.asarray(pos_enu, dtype=np.float64))
        psi_arr = np.atleast_1d(np.asarray(psi, dtype=np.float64))
        gamma_arr = np.atleast_1d(np.asarray(gamma, dtype=np.float64))
        alt_arr = np.atleast_1d(np.asarray(alt_agl, dtype=np.float64))
        alive_arr = np.atleast_1d(np.asarray(alive, dtype=bool))
        lock_arr = np.atleast_1d(np.asarray(max_lock, dtype=np.float64))

        out = base.copy()
        n = min(self.n_planes, out.shape[0])
        for i in range(n):
            if not alive_arr[i]:
                continue
            lock_val = float(lock_arr[i])
            if lock_val > 0.35:
                continue

            pstate = self.planes[i]
            px, py = float(pos_arr[i, 0]), float(pos_arr[i, 1])
            alt_i = float(alt_arr[i])
            psi_i = float(psi_arr[i])
            gamma_i = float(gamma_arr[i])

            # Determine waypoint, altitude target, throttle, and mission blend weight
            if pstate.phase == "SEARCH":
                tx, ty = self._search_target(i, pos_arr[i, :2])
                alt_target = 900.0
                throttle_cmd = -0.15
                mission_w = 0.75
                psi_target = math.atan2(ty - py, tx - px)
                err_psi = _wrap_pi(psi_target - psi_i)
                bank_cmd = _clamp(err_psi / 0.85, -0.85, 0.85)

            elif pstate.phase == "CIRCLE_BACK":
                g = self._get_group(pstate.target_group_id)
                t_enu = pstate.estimated_target_enu or (g.pos_enu if g is not None else (px, py, 0.0))
                tx, ty = float(t_enu[0]), float(t_enu[1])
                dist = math.hypot(tx - px, ty - py)
                psi_target = math.atan2(ty - py, tx - px)
                err_psi = _wrap_pi(psi_target - psi_i)
                if dist < 950.0 and abs(err_psi) > 0.55:
                    # Smooth teardrop turn so the aircraft levels wings coming back over the marker
                    bank_cmd = 0.78 if err_psi >= 0.0 else -0.78
                elif dist < 1_500.0 and abs(err_psi) <= 0.45:
                    bank_cmd = _clamp(err_psi / 1.5, -0.28, 0.28)
                else:
                    bank_cmd = _clamp(err_psi / 0.80, -0.90, 0.90)
                alt_target = 700.0
                throttle_cmd = -0.65
                mission_w = 0.92

            elif pstate.phase == "VERIFY":
                g = self._get_group(pstate.target_group_id)
                t_enu = pstate.estimated_target_enu or (g.pos_enu if g is not None else (px, py, 0.0))
                tx, ty = float(t_enu[0]), float(t_enu[1])
                dist = math.hypot(tx - px, ty - py)
                psi_target = math.atan2(ty - py, tx - px)
                err_psi = _wrap_pi(psi_target - psi_i)
                if dist < 900.0 and abs(err_psi) <= 0.50:
                    # Level wings for sharp, non-blurry EO pose verification
                    bank_cmd = _clamp(err_psi / 1.8, -0.22, 0.22)
                else:
                    bank_cmd = _clamp(err_psi / 0.80, -0.85, 0.85)
                alt_target = 680.0
                throttle_cmd = -0.75
                mission_w = 0.95

            elif pstate.phase == "PICKUP_DOCK":
                g = self._get_group(pstate.target_group_id)
                t_enu = (g.pos_enu if g is not None else None) or pstate.estimated_target_enu or (px, py, 0.0)
                tx, ty = float(t_enu[0]), float(t_enu[1])
                dx_t = px - tx
                dy_t = py - ty
                dist = math.hypot(dx_t, dy_t)
                orbit_r = min(620.0, 0.55 * self.pickup_radius_m)
                if dist < 0.85 * self.pickup_radius_m:
                    theta = math.atan2(dy_t, dx_t)
                    radial_corr = math.atan((dist - orbit_r) / 380.0)
                    psi_target = theta + math.pi * 0.5 + radial_corr
                else:
                    psi_target = math.atan2(ty - py, tx - px)
                err_psi = _wrap_pi(psi_target - psi_i)
                bank_cmd = _clamp(err_psi / 0.70, -0.92, 0.92)
                alt_target = min(550.0, 0.65 * self.pickup_alt_agl_m)
                throttle_cmd = -0.85
                mission_w = 0.95

            else:  # EXFIL
                ex_pt = pstate.estimated_target_enu or self._plane_exfil_target(pos_arr[i])
                tx, ty = float(ex_pt[0]), float(ex_pt[1])
                psi_target = math.atan2(ty - py, tx - px)
                err_psi = _wrap_pi(psi_target - psi_i)
                bank_cmd = _clamp(err_psi / 0.80, -0.85, 0.85)
                alt_target = 1_500.0
                throttle_cmd = 0.95
                mission_w = 0.90

            # Altitude hold with safe terrain floor guard
            alt_err = alt_target - alt_i
            gamma_cmd = _clamp(alt_err / 350.0 - 0.55 * gamma_i, -0.85, 0.85)
            if alt_i < 220.0:
                gamma_cmd = max(gamma_cmd, 0.45)

            # Keep inside play area bounds softly during mission guidance
            x0, x1, y0, y1 = self.bounds
            margin = 0.08 * min(x1 - x0, y1 - y0)
            if px < x0 + margin or px > x1 - margin or py < y0 + margin or py > y1 - margin:
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                center_err = _wrap_pi(math.atan2(cy - py, cx - px) - psi_i)
                bank_cmd = _clamp(center_err / 0.75, -0.95, 0.95)

            if lock_val > 0.15:
                mission_w *= max(0.0, (0.35 - lock_val) / 0.20)

            inv_w = 1.0 - mission_w
            out[i, 0] = _clamp(inv_w * float(base[i, 0]) + mission_w * bank_cmd, -1.0, 1.0)
            out[i, 1] = _clamp(inv_w * float(base[i, 1]) + mission_w * gamma_cmd, -1.0, 1.0)
            out[i, 2] = _clamp(inv_w * float(base[i, 2]) + mission_w * throttle_cmd, -1.0, 1.0)

        return out[:, :3]

    def to_frame_payload(self, georef: Any) -> dict[str, Any]:
        """Serialize CSAR ground groups and aircraft vision telemetry for CesiumJS."""
        georef_id = id(georef)
        cache = self._wgs84_cache
        missing_idx = []
        missing_x = []
        missing_y = []
        coords: list[tuple[float, float] | None] = [None] * len(self.groups)
        for idx, g in enumerate(self.groups):
            key = (georef_id, g.group_id, g.pos_enu)
            cached = cache.get(key)
            if cached is not None:
                coords[idx] = cached
            else:
                missing_idx.append((idx, key))
                missing_x.append(g.pos_enu[0])
                missing_y.append(g.pos_enu[1])
        if missing_idx:
            lons, lats = georef.to_wgs84(
                np.asarray(missing_x, dtype=np.float64),
                np.asarray(missing_y, dtype=np.float64),
            )
            for k, (idx, key) in enumerate(missing_idx):
                val = (round(float(lons[k]), 6), round(float(lats[k]), 6))
                cache[key] = val
                coords[idx] = val

        groups_out = []
        for idx, g in enumerate(self.groups):
            lon_g, lat_g = coords[idx]  # type: ignore[misc]
            groups_out.append({
                "group_id": int(g.group_id),
                "lon": lon_g,
                "lat": lat_g,
                "alt": round(float(g.pos_enu[2]), 1),
                "count": int(g.count),
                "signal": str(g.signal),
                "state": str(g.state),
                "boarding_s": round(float(g.boarding_s), 2),
                "boarding_required_s": round(float(g.boarding_required_s), 2),
                "boarding_progress": round(
                    float(min(1.0, g.boarding_s / max(g.boarding_required_s, 1e-6))), 3
                ),
                "assigned_plane": int(g.assigned_plane) if g.assigned_plane is not None else None,
            })

        planes_out = []
        for p in self.planes:
            det = p.last_detection
            planes_out.append({
                "plane_id": int(p.plane_id),
                "phase": str(p.phase),
                "target_group_id": int(p.target_group_id) if p.target_group_id is not None else None,
                "passengers_aboard": int(p.passengers_aboard),
                "total_rescued": int(p.total_rescued),
                "circle_back_steps": int(p.circle_back_steps),
                "readout": str(det.readout) if det is not None else "Downward EO offline",
                "detection": {
                    "marker_found": bool(det.marker_found),
                    "confidence": round(float(det.confidence), 3),
                    "bearing_label": str(det.bearing_label),
                    "pose_signal": str(det.pose_signal),
                    "pose_backend": str(det.pose_backend),
                    "lz_clear": bool(det.lz_clear),
                    "is_blurry": bool(det.is_blurry),
                    "sharpness": round(float(det.sharpness), 1),
                    "strobe_detected": bool(det.strobe_detected),
                    "orange_area_px": int(det.orange_area_px),
                } if det is not None else None,
                "preview_jpeg_b64": det.annotated_jpeg_b64 if det is not None else None,
            })

        return {
            "mission_type": "CSAR",
            "total_rescued": int(sum(p.total_rescued for p in self.planes)),
            "groups": groups_out,
            "planes": planes_out,
        }
