"""Downward-facing (nadir) EO camera simulator for Naigos CSAR missions.

Renders a synthetic nadir BGR uint8 frame over procedural ENU-locked terrain,
projecting active StrandedGroup markers, survivor silhouettes, optional signal
strobes, LZ rock clutter, and bank-proportional motion blur.

`cv2` is imported lazily inside rendering functions so importing `naigos` or
`naigos.vision` never loads OpenCV until an EO frame is actually rendered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


_CV2_MOD: Any = None
_HAZE_BGR = np.array([128.0, 134.0, 130.0], dtype=np.float32)
_HEX_ANGLES = tuple(2.0 * math.pi * j / 6 for j in range(6))
_HEX_COS = tuple(math.cos(a) for a in _HEX_ANGLES)
_HEX_SIN = tuple(math.sin(a) for a in _HEX_ANGLES)
_BLUR_KERNELS: dict[int, np.ndarray] = {}


def _cv2():
    global _CV2_MOD
    if _CV2_MOD is None:
        import cv2

        _CV2_MOD = cv2
    return _CV2_MOD


def _blur_kernel(k: int) -> np.ndarray:
    ker = _BLUR_KERNELS.get(k)
    if ker is None:
        ker = np.zeros((k, k), dtype=np.float32)
        mid = k // 2
        ker[mid, :] = 1.0
        if k >= 5:
            ker[mid - 1, :] = 0.55
            ker[mid + 1, :] = 0.55
        ker /= float(ker.sum())
        _BLUR_KERNELS[k] = ker
    return ker


@dataclass(frozen=True)
class CameraConfig:
    """Nadir EO camera intrinsics and sensor horizon."""

    width: int = 160
    height: int = 160
    fov_deg: float = 70.0
    max_range_m: float = 6000.0

    def focal_length_px(self) -> float:
        half_fov = math.radians(max(1.0, min(self.fov_deg, 170.0)) * 0.5)
        return (self.width * 0.5) / math.tan(half_fov)


class DownwardCamera:
    """Procedural nadir EO camera attached to an aircraft belly."""

    def __init__(self, config: CameraConfig | None = None):
        self.config = config or CameraConfig()
        self._grid_cfg: CameraConfig | None = None
        self._xn: np.ndarray | None = None
        self._yn: np.ndarray | None = None
        self._f_px: float = 0.0
        self._tan_half_fov: float = 0.0
        self._buf_a: np.ndarray | None = None
        self._buf_b: np.ndarray | None = None
        self._buf_wx: np.ndarray | None = None
        self._buf_wy: np.ndarray | None = None
        self._buf_acc: np.ndarray | None = None
        self._buf_tmp: np.ndarray | None = None
        self._buf_cx: np.ndarray | None = None
        self._buf_cy: np.ndarray | None = None
        self._buf_bch: np.ndarray | None = None
        self._buf_gch: np.ndarray | None = None
        self._buf_rch: np.ndarray | None = None
        self._buf_img: np.ndarray | None = None
        self._buf_noise: np.ndarray | None = None
        self._ensure_grid()

    def _ensure_grid(self) -> None:
        cfg = self.config
        if self._grid_cfg == cfg:
            return
        self._grid_cfg = cfg
        f = cfg.focal_length_px()
        self._f_px = f
        self._tan_half_fov = math.tan(math.radians(cfg.fov_deg * 0.5))
        inv_f = np.float32(1.0 / f)
        u = (np.arange(cfg.width, dtype=np.float32) - np.float32(cfg.width * 0.5)) * inv_f
        v = (np.arange(cfg.height, dtype=np.float32) - np.float32(cfg.height * 0.5)) * inv_f
        self._xn, self._yn = np.meshgrid(u, v)
        shape = (cfg.height, cfg.width)
        self._buf_a = np.empty(shape, dtype=np.float32)
        self._buf_b = np.empty(shape, dtype=np.float32)
        self._buf_wx = np.empty(shape, dtype=np.float32)
        self._buf_wy = np.empty(shape, dtype=np.float32)
        self._buf_acc = np.empty(shape, dtype=np.float32)
        self._buf_tmp = np.empty(shape, dtype=np.float32)
        # int64, not int32: under NumPy 2 a Python int that does not fit the array
        # dtype raises OverflowError (seed * 83492791 exceeds int32 for any seed >= 26).
        self._buf_cx = np.empty(shape, dtype=np.int64)
        self._buf_cy = np.empty(shape, dtype=np.int64)
        self._buf_bch = np.empty(shape, dtype=np.float32)
        self._buf_gch = np.empty(shape, dtype=np.float32)
        self._buf_rch = np.empty(shape, dtype=np.float32)
        self._buf_img = np.empty((cfg.height, cfg.width, 3), dtype=np.float32)
        self._buf_noise = np.empty((cfg.height, cfg.width, 3), dtype=np.float32)

    def project_point(
        self,
        target_enu: Sequence[float] | np.ndarray,
        pos_enu: Sequence[float] | np.ndarray,
        psi: float,
        phi: float,
        alt_agl: float,
    ) -> tuple[float, float, bool]:
        """Project a world ENU point into pixel coordinates ``(u, v, in_frame)``.

        Conventions:
          * Top of image (``-v``) is aircraft forward (along ``psi``).
          * Left of image (``-u``) is aircraft left.
          * Positive ``phi`` is left-wing-down (rolling belly toward right).
        """
        h = max(float(alt_agl), 5.0)
        dx = float(target_enu[0]) - float(pos_enu[0])
        dy = float(target_enu[1]) - float(pos_enu[1])
        slant = math.sqrt(dx * dx + dy * dy + h * h)
        if slant > self.config.max_range_m:
            return -1.0, -1.0, False

        c_psi, s_psi = math.cos(psi), math.sin(psi)
        forward_m = dx * c_psi + dy * s_psi
        left_m = -dx * s_psi + dy * c_psi
        right_m = -left_m

        c_phi, s_phi = math.cos(phi), math.sin(phi)
        x_c = right_m * c_phi - h * s_phi
        y_c = -forward_m
        z_c = right_m * s_phi + h * c_phi
        if z_c <= 1.0:
            return -1.0, -1.0, False

        f = self.config.focal_length_px()
        u = self.config.width * 0.5 + f * (x_c / z_c)
        v = self.config.height * 0.5 + f * (y_c / z_c)
        in_frame = (0.0 <= u < self.config.width) and (0.0 <= v < self.config.height)
        return float(u), float(v), bool(in_frame)

    def _terrain_backdrop(
        self,
        pos_enu: np.ndarray,
        psi: float,
        phi: float,
        alt_agl: float,
        seed: int = 0,
    ) -> np.ndarray:
        """Vectorized ENU-locked procedural earth/olive/sand ground backdrop."""
        self._ensure_grid()
        cfg = self.config
        h = max(float(alt_agl), 5.0)
        xn = self._xn
        yn = self._yn
        buf_a = self._buf_a
        buf_b = self._buf_b
        wx = self._buf_wx
        wy = self._buf_wy
        acc = self._buf_acc
        tmp = self._buf_tmp
        cx = self._buf_cx
        cy = self._buf_cy
        img = self._buf_img

        c_phi = np.float32(math.cos(phi))
        s_phi = np.float32(math.sin(phi))
        # ray_d = max(-xn * s_phi + c_phi, 0.2), t = h / ray_d  (stored in buf_a)
        np.multiply(xn, -s_phi, out=buf_a)
        buf_a += c_phi
        np.maximum(buf_a, np.float32(0.2), out=buf_a)
        np.divide(np.float32(h), buf_a, out=buf_a)

        # fwd = -t * yn (stored in buf_b), left = -t * (xn * c_phi + s_phi) (stored in acc)
        np.multiply(buf_a, yn, out=buf_b)
        np.negative(buf_b, out=buf_b)
        np.multiply(xn, c_phi, out=acc)
        acc += s_phi
        acc *= buf_a
        np.negative(acc, out=acc)

        c_psi = np.float32(math.cos(psi))
        s_psi = np.float32(math.sin(psi))
        # wx = pos_enu[0] + fwd * c_psi - left * s_psi
        np.multiply(buf_b, c_psi, out=wx)
        np.multiply(acc, s_psi, out=tmp)
        wx -= tmp
        wx += np.float32(pos_enu[0])
        # wy = pos_enu[1] + fwd * s_psi + left * c_psi
        np.multiply(buf_b, s_psi, out=wy)
        np.multiply(acc, c_psi, out=tmp)
        wy += tmp
        wy += np.float32(pos_enu[1])

        # Multi-scale continuous terrain patterns locked to world ENU coordinates.
        # Scale the fine ridge frequency by ground pixel pitch so edge gradients
        # remain sharp enough for blur gating while staying low-saturation and
        # smooth enough not to trigger false Canny LZ clutter.
        m_per_px = max(1.0, 2.0 * h * self._tan_half_fov / cfg.width)
        fine_wavelength = max(14.0, 6.0 * m_per_px)
        med_wavelength = max(95.0, 18.0 * m_per_px)
        macro_wavelength = max(420.0, 45.0 * m_per_px)
        k_fine = np.float32(2.0 * math.pi / fine_wavelength)
        k_med = np.float32(2.0 * math.pi / med_wavelength)
        k_macro = np.float32(2.0 * math.pi / macro_wavelength)

        # Initialize base BGR palette in contiguous per-channel scratch buffers
        bch = self._buf_bch
        gch = self._buf_gch
        rch = self._buf_rch
        bch.fill(np.float32(58.0))
        gch.fill(np.float32(86.0))
        rch.fill(np.float32(78.0))

        # macro -> buf_a
        np.multiply(wx, k_macro * np.float32(0.45), out=buf_a)
        buf_a += np.float32(0.4)
        np.sin(buf_a, out=buf_a)
        np.multiply(wy, k_macro * np.float32(0.50), out=buf_b)
        buf_b -= np.float32(0.3)
        np.cos(buf_b, out=buf_b)
        buf_a *= buf_b
        buf_a *= np.float32(0.55)
        np.subtract(wx, wy, out=tmp)
        tmp *= k_macro * np.float32(0.7)
        np.sin(tmp, out=tmp)
        tmp *= np.float32(0.45)
        buf_a += tmp
        np.multiply(buf_a, np.float32(13.0), out=tmp); bch += tmp
        np.multiply(buf_a, np.float32(15.0), out=tmp); gch += tmp
        np.multiply(buf_a, np.float32(18.0), out=tmp); rch += tmp

        # medium -> buf_a
        np.multiply(wx, k_med * np.float32(0.73), out=buf_a)
        np.multiply(wy, k_med * np.float32(0.56), out=tmp)
        buf_a += tmp
        np.sin(buf_a, out=buf_a)
        np.multiply(wx, k_med * np.float32(0.8), out=buf_b)
        np.multiply(wy, k_med * np.float32(0.6), out=tmp)
        buf_b += tmp
        np.cos(buf_b, out=buf_b)
        buf_a += buf_b
        buf_a *= np.float32(0.5)
        np.multiply(buf_a, np.float32(7.0), out=tmp); bch += tmp
        np.multiply(buf_a, np.float32(8.0), out=tmp); gch += tmp
        np.multiply(buf_a, np.float32(9.0), out=tmp); rch += tmp

        # detail -> buf_a
        np.multiply(wx, k_fine, out=buf_a)
        buf_a += np.float32(0.7)
        np.sin(buf_a, out=buf_a)
        np.multiply(wy, k_fine, out=buf_b)
        np.cos(buf_b, out=buf_b)
        buf_a *= buf_b
        buf_a *= np.float32(0.55)
        np.subtract(wx, wy, out=tmp)
        tmp *= k_fine * np.float32(0.83)
        np.sin(tmp, out=tmp)
        tmp *= np.float32(0.45)
        buf_a += tmp
        np.multiply(buf_a, np.float32(7.0), out=tmp)
        bch += tmp
        rch += tmp
        np.multiply(buf_a, np.float32(8.0), out=tmp)
        gch += tmp

        # World-cell hash texture (smoothly modulated so ground scrolls realistically)
        inv_cell_scale = np.float32(1.0 / max(2.0, 3.0 * m_per_px))
        # int64, not int32: under NumPy 2 a Python int that does not fit the array
        # dtype raises OverflowError (seed * 83492791 exceeds int32 for any seed >= 26),
        # which killed the live sim thread on the first CSAR step for plane 1.
        np.multiply(wx, inv_cell_scale, out=buf_a)
        np.floor(buf_a, out=buf_a)
        np.copyto(cx, buf_a, casting="unsafe")
        np.multiply(wy, inv_cell_scale, out=buf_b)
        np.floor(buf_b, out=buf_b)
        np.copyto(cy, buf_b, casting="unsafe")
        cx *= np.int64(73856093)
        cy *= np.int64(19349663)
        cx ^= cy
        cx ^= np.int64(seed * 83492791)
        cx &= np.int64(0xFF)
        np.copyto(buf_a, cx, casting="unsafe")
        buf_a *= np.float32(10.0 / 255.0)
        buf_a -= np.float32(5.0)
        np.multiply(buf_a, np.float32(0.7), out=tmp); bch += tmp
        np.multiply(buf_a, np.float32(0.8), out=tmp)
        gch += tmp
        rch += tmp

        # Pack contiguous channels into img buffer once
        img[:, :, 0] = bch
        img[:, :, 1] = gch
        img[:, :, 2] = rch

        # Atmospheric haze blend with altitude (keeps low saturation, earth/olive/sand)
        haze = np.float32(min(0.18, max(0.0, (h - 300.0) / 18000.0)))
        if haze > 0.0:
            img *= np.float32(1.0) - haze
            img += _HAZE_BGR * haze

        rng = np.random.default_rng(seed + int(abs(pos_enu[0]) * 0.1 + abs(pos_enu[1]) * 0.1) % 10007)
        rng.standard_normal(size=img.shape, dtype=np.float32, out=self._buf_noise)
        self._buf_noise *= np.float32(1.5)
        img += self._buf_noise
        np.clip(img, np.float32(12.0), np.float32(235.0), out=img)
        return img.astype(np.uint8)

    @staticmethod
    def _draw_soldier(
        cv2,
        img: np.ndarray,
        fx: int,
        fy: int,
        fig_h: int,
        signal: str,
    ) -> None:
        """Draw a stranded survivor silhouette in standard SAR signaling posture."""
        h_img, w_img = img.shape[:2]
        if not (4 <= fx < w_img - 4 and 4 <= fy < h_img - 4):
            return

        suit_bgr = (212, 224, 232)
        head_bgr = (196, 214, 230)
        shadow_bgr = (34, 42, 38)
        th_limb = max(2, fig_h // 10)
        th_torso = max(2, fig_h // 7)
        head_r = max(2, int(round(0.11 * fig_h)))

        # Subtle ground shadow offset slightly down-right
        sx_off = max(1, th_limb // 2 + 1)
        sy_off = max(1, th_limb // 2 + 1)

        head_pt = (fx, fy - int(round(0.34 * fig_h)))
        neck_pt = (fx, fy - int(round(0.24 * fig_h)))
        sh_pt = (fx, fy - int(round(0.17 * fig_h)))
        hip_pt = (fx, fy + int(round(0.14 * fig_h)))
        l_foot = (fx - int(round(0.17 * fig_h)), fy + int(round(0.46 * fig_h)))
        r_foot = (fx + int(round(0.17 * fig_h)), fy + int(round(0.46 * fig_h)))

        sig = (signal or "Y_READY").upper()
        if sig == "Y_READY":
            l_hand = (fx - int(round(0.38 * fig_h)), fy - int(round(0.47 * fig_h)))
            r_hand = (fx + int(round(0.38 * fig_h)), fy - int(round(0.47 * fig_h)))
        elif sig == "WAVING_URGENT":
            l_hand = (fx - int(round(0.40 * fig_h)), fy - int(round(0.47 * fig_h)))
            r_hand = (fx + int(round(0.36 * fig_h)), fy - int(round(0.02 * fig_h)))
        elif sig == "N_ABORT":
            l_hand = (fx - int(round(0.34 * fig_h)), fy + int(round(0.17 * fig_h)))
            r_hand = (fx + int(round(0.34 * fig_h)), fy + int(round(0.17 * fig_h)))
        else:
            l_hand = (fx - int(round(0.14 * fig_h)), fy + int(round(0.10 * fig_h)))
            r_hand = (fx + int(round(0.14 * fig_h)), fy + int(round(0.10 * fig_h)))

        def _off(pt):
            return (pt[0] + sx_off, pt[1] + sy_off)

        # Draw soft drop shadow first, then high-contrast SAR figure
        cv2.line(img, _off(neck_pt), _off(hip_pt), shadow_bgr, th_torso, cv2.LINE_AA)
        cv2.line(img, _off(sh_pt), _off(l_hand), shadow_bgr, th_limb, cv2.LINE_AA)
        cv2.line(img, _off(sh_pt), _off(r_hand), shadow_bgr, th_limb, cv2.LINE_AA)
        cv2.line(img, _off(hip_pt), _off(l_foot), shadow_bgr, th_limb, cv2.LINE_AA)
        cv2.line(img, _off(hip_pt), _off(r_foot), shadow_bgr, th_limb, cv2.LINE_AA)
        cv2.circle(img, _off(head_pt), head_r, shadow_bgr, -1, cv2.LINE_AA)

        cv2.line(img, neck_pt, hip_pt, suit_bgr, th_torso, cv2.LINE_AA)
        cv2.line(img, sh_pt, l_hand, suit_bgr, th_limb, cv2.LINE_AA)
        cv2.line(img, sh_pt, r_hand, suit_bgr, th_limb, cv2.LINE_AA)
        cv2.line(img, hip_pt, l_foot, suit_bgr, th_limb, cv2.LINE_AA)
        cv2.line(img, hip_pt, r_foot, suit_bgr, th_limb, cv2.LINE_AA)
        cv2.circle(img, head_pt, head_r, head_bgr, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_lz_clutter(
        cv2,
        img: np.ndarray,
        ux: int,
        uy: int,
        marker_r: int,
        soldier_boxes: Sequence[tuple[int, int, int, int]],
        outer_r: int,
        seed: int,
    ) -> None:
        """Draw rocks/debris in the LZ annulus around the marker site."""
        rng = np.random.default_rng(seed)
        h_img, w_img = img.shape[:2]
        n_rocks = 42
        ang_jitter = rng.uniform(-0.20, 0.20, size=n_rocks)
        rads = rng.uniform(marker_r + 6, max(marker_r + 22, outer_r), size=n_rocks)
        rock_rs = rng.integers(3, 7, size=n_rocks)
        scales = rng.uniform(0.65, 1.35, size=(n_rocks, 6))
        poly = np.empty((6, 1, 2), dtype=np.int32)
        step_ang = (2.0 * math.pi) / n_rocks
        for i in range(n_rocks):
            ang = step_ang * i + float(ang_jitter[i])
            rad = float(rads[i])
            rx = int(round(ux + rad * math.cos(ang)))
            ry = int(round(uy + rad * math.sin(ang)))
            if not (3 <= rx < w_img - 3 and 3 <= ry < h_img - 3):
                continue
            # Keep clear of soldier bounding boxes so pose verification stays clean
            if any(x0 - 9 <= rx <= x1 + 9 and y0 - 9 <= ry <= y1 + 9 for x0, y0, x1, y1 in soldier_boxes):
                continue
            rock_r = int(rock_rs[i])
            sc_row = scales[i]
            for j in range(6):
                rr = rock_r * float(sc_row[j])
                poly[j, 0, 0] = int(round(rx + rr * _HEX_COS[j]))
                poly[j, 0, 1] = int(round(ry + rr * _HEX_SIN[j]))
            rock_col = (28, 32, 34) if (i % 2 == 0) else (118, 124, 126)
            edge_col = (12, 14, 16) if (i % 2 == 0) else (138, 142, 144)
            cv2.fillPoly(img, [poly], rock_col)
            cv2.polylines(img, [poly], True, edge_col, 1, cv2.LINE_AA)

    def render(
        self,
        pos_enu: Sequence[float] | np.ndarray,
        psi: float,
        phi: float,
        alt_agl: float,
        groups: Sequence[Any] = (),
        *,
        sim_t: float = 0.0,
        strobe_on: bool | None = None,
        lz_clutter: bool = False,
        seed: int = 0,
    ) -> np.ndarray:
        """Render a nadir BGR uint8 image ``(H, W, 3)`` from the aircraft belly."""
        cv2 = _cv2()
        pos = np.asarray(pos_enu, dtype=np.float64)
        h = max(float(alt_agl), 5.0)
        img = self._terrain_backdrop(pos, float(psi), float(phi), h, seed=seed)

        cfg = self.config
        m_per_px = max(0.5, 2.0 * h * math.tan(math.radians(cfg.fov_deg * 0.5)) / cfg.width)

        for g in groups:
            g_state = g.get("state", "hidden") if isinstance(g, dict) else getattr(g, "state", "hidden")
            if g_state == "extracted":
                continue

            g_pos = g["pos_enu"] if isinstance(g, dict) else g.pos_enu
            dx = float(g_pos[0]) - float(pos[0])
            dy = float(g_pos[1]) - float(pos[1])
            slant = math.sqrt(dx * dx + dy * dy + h * h)
            if slant > cfg.max_range_m:
                continue

            u_f, v_f, in_frame = self.project_point(g_pos, pos, float(psi), float(phi), h)
            if not in_frame:
                continue

            ux = int(round(u_f))
            uy = int(round(v_f))

            # VS-17 fluorescent orange distress panel scaled by altitude
            r_m = int(np.clip(round(28.0 / m_per_px), 2, 18))
            g_id = int(g["group_id"] if isinstance(g, dict) else getattr(g, "group_id", 0))
            g_count = int(g["count"] if isinstance(g, dict) else getattr(g, "count", 2))
            g_signal = g["signal"] if isinstance(g, dict) else getattr(g, "signal", "Y_READY")
            g_clutter = bool(
                lz_clutter or (g.get("lz_clutter", False) if isinstance(g, dict) else getattr(g, "lz_clutter", False))
            )
            g_strobe = bool(
                g.get("strobe", True) if isinstance(g, dict) else getattr(g, "strobe", True)
            )

            # Determine soldier figure positions when within verification range
            in_verify_range = (h <= 1150.0) and (slant <= 1650.0)
            fig_h = int(np.clip(round(10_500.0 / max(h, 180.0)), 16, 44)) if in_verify_range else 0
            soldier_positions: list[tuple[int, int, int]] = []
            soldier_boxes: list[tuple[int, int, int, int]] = []
            if in_verify_range:
                offset_x = r_m + max(8, int(round(0.62 * fig_h)))
                fx_primary = ux + offset_x
                if fx_primary + int(round(0.45 * fig_h)) >= cfg.width - 3:
                    fx_primary = ux - offset_x
                soldier_positions.append((fx_primary, uy, fig_h))
                soldier_boxes.append((
                    fx_primary - int(0.45 * fig_h),
                    uy - int(0.50 * fig_h),
                    fx_primary + int(0.45 * fig_h),
                    uy + int(0.50 * fig_h),
                ))
                if g_count >= 2:
                    fx_second = ux - offset_x if fx_primary > ux else ux + offset_x
                    if 6 + int(0.4 * fig_h) < fx_second < cfg.width - 6 - int(0.4 * fig_h):
                        fh2 = max(14, int(fig_h * 0.9))
                        soldier_positions.append((fx_second, uy, fh2))
                        soldier_boxes.append((
                            fx_second - int(0.45 * fh2),
                            uy - int(0.50 * fh2),
                            fx_second + int(0.45 * fh2),
                            uy + int(0.50 * fh2),
                        ))

            # Optional LZ clutter/rocks placed around the marker + soldier site
            if g_clutter:
                outer_r = max(r_m + 36, min(cfg.width // 2 - 4, r_m * 3 + 30))
                self._draw_lz_clutter(
                    cv2, img, ux, uy, r_m, soldier_boxes, outer_r, seed=seed + g_id * 97 + 13
                )

            # Draw fluorescent orange VS-17 distress marker (BGR = (0, 95, 255), Hue ~ 11)
            x0 = max(0, ux - r_m)
            y0 = max(0, uy - r_m)
            x1 = min(cfg.width - 1, ux + r_m)
            y1 = min(cfg.height - 1, uy + r_m)
            if x1 >= x0 and y1 >= y0:
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 95, 255), -1)
                if r_m >= 5:
                    # Subtle inner panel highlight for realistic VS-17 folded tarp look
                    cv2.line(img, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), (8, 125, 255), 1)

            # Draw stranded soldier figure(s) beside the marker when in verification range
            for fx, fy, fh in soldier_positions:
                self._draw_soldier(cv2, img, fx, fy, fh, g_signal)

            # Optional periodic bright white-yellow signal strobe flash
            pulse = ((sim_t % 4.0) < 1.2) if strobe_on is None else bool(strobe_on)
            if g_strobe and pulse:
                sx = int(np.clip(ux - max(1, r_m // 2), 1, cfg.width - 2))
                sy = int(np.clip(uy - max(1, r_m // 2), 1, cfg.height - 2))
                sr = max(2, min(4, r_m // 2 + 1))
                cv2.circle(img, (sx, sy), sr, (210, 255, 255), -1)

        # Bank-proportional motion + roll smear blur when |phi| is elevated
        abs_phi = abs(float(phi))
        if abs_phi > 0.18:
            strength = min(1.0, (abs_phi - 0.18) / 0.35)
            k = 3 + 2 * int(round(strength * 4.0))
            kernel = _blur_kernel(k)
            blurred = cv2.filter2D(img, -1, kernel)
            blurred = cv2.GaussianBlur(blurred, (k | 1, k | 1), sigmaX=1.0 + 1.8 * strength)
            alpha = 0.65 + 0.35 * strength
            img = cv2.addWeighted(blurred, alpha, img, 1.0 - alpha, 0.0)

        return img
