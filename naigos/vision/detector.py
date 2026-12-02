"""OpenCV + MediaPipe downward EO detection and pose verification pipeline.

`cv2` and `mediapipe` are imported lazily inside analysis functions/methods so
importing `naigos` or `naigos.vision` never forces OpenCV or MediaPipe to load
until vision inference runs.

Offline-only & honest:
  * Never downloads `.task` model files at runtime.
  * When a valid local `pose_landmarker.task` path is provided, runs MediaPipe
    `PoseLandmarker` and reports `pose_backend = "mediapipe_tasks"`.
  * Otherwise, constructs a real `mp.Image(image_format=mp.ImageFormat.SRGB, ...)`
    and runs a deterministic OpenCV silhouette / arm-pose verifier, reporting
    `pose_backend = "cv_silhouette_fallback"`.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera import CameraConfig


_CV2_MOD = None
_MP_MOD = None
_ORANGE_LO = np.array([3, 125, 130], dtype=np.uint8)
_ORANGE_HI = np.array([23, 255, 255], dtype=np.uint8)
_K3 = np.ones((3, 3), dtype=np.uint8)
_K5 = np.ones((5, 5), dtype=np.uint8)
_K7 = np.ones((7, 7), dtype=np.uint8)
_K9 = np.ones((9, 9), dtype=np.uint8)


def _cv2():
    global _CV2_MOD
    if _CV2_MOD is None:
        import cv2

        _CV2_MOD = cv2
    return _CV2_MOD


def _mp():
    global _MP_MOD
    if _MP_MOD is None:
        import mediapipe as mp

        _MP_MOD = mp
    return _MP_MOD


@dataclass
class VisionDetection:
    """Structured downward EO sensor output for one aircraft frame."""

    marker_found: bool
    confidence: float
    bearing_label: str
    rel_x_norm: float
    rel_y_norm: float
    est_ground_offset_m: tuple[float, float]
    orange_area_px: int
    bbox: tuple[int, int, int, int] | None
    strobe_detected: bool
    sharpness: float
    is_blurry: bool
    lz_clear: bool
    pose_signal: str
    pose_backend: str
    readout: str
    annotated_jpeg_b64: str | None = None


def _bearing_label_from_norm(bx: float, by: float) -> str:
    """Classify relative target direction in cockpit terms.

    `bx` in [-1, 1]: -left, +right. `by` in [-1, 1]: -ahead, +behind.
    """
    r = math.hypot(bx, by)
    if r <= 0.22:
        return "directly below"
    ax, ay = abs(bx), abs(by)
    if by < -0.18:
        if bx < -0.18 and ax >= 0.45 * ay and ay >= 0.45 * ax:
            return "ahead-left"
        if bx > 0.18 and ax >= 0.45 * ay and ay >= 0.45 * ax:
            return "ahead-right"
        if ay >= ax:
            return "ahead"
        return "to my left" if bx < 0.0 else "to my right"
    if by > 0.28 and ay >= 0.8 * ax:
        return "behind"
    return "to my left" if bx < 0.0 else "to my right"


def _format_readout(
    *,
    marker_found: bool,
    is_blurry: bool,
    bearing_label: str,
    dist_m: float,
    pose_signal: str,
    lz_clear: bool,
) -> str:
    if is_blurry:
        if marker_found:
            return (
                f"EO frame blurry — level wings for second look "
                f"(orange cue {bearing_label}, ~{max(10, int(round(dist_m / 10.0) * 10))} m)"
            )
        return "EO frame blurry — level wings for second look"
    if not marker_found:
        return "Downward EO clear — scanning search area"
    lz_txt = "LZ clear" if lz_clear else "LZ obstructed"
    if pose_signal == "Y_READY":
        return f"Distress marker {bearing_label} — SAR 'Y' signal confirmed, {lz_txt}"
    if pose_signal == "WAVING_URGENT":
        return f"Distress marker {bearing_label} — urgent waving signal, {lz_txt}"
    if pose_signal == "N_ABORT":
        return f"Distress marker {bearing_label} — SAR 'N' abort signal observed"
    if pose_signal == "PERSON_DETECTED":
        return f"Distress marker {bearing_label} — survivor silhouette detected, {lz_txt}"
    if bearing_label == "directly below":
        return "Possible orange distress marker directly below — descend to verify signal"
    approx_m = max(10, int(round(dist_m / 10.0) * 10))
    return f"Possible orange distress marker {bearing_label} (~{approx_m} m) — recommend circle-back"


class VisionPipeline:
    """OpenCV + MediaPipe downward EO perception and SAR pose verifier."""

    def __init__(
        self,
        camera_config: CameraConfig | None = None,
        pose_model_path: str | Path | None = None,
        blur_threshold: float = 55.0,
        lz_edge_density_threshold: float = 0.042,
        min_orange_area_px: int = 4,
    ):
        self.camera_config = camera_config or CameraConfig()
        self.pose_model_path = Path(pose_model_path) if pose_model_path is not None else None
        self.blur_threshold = float(blur_threshold)
        self.lz_edge_density_threshold = float(lz_edge_density_threshold)
        self.min_orange_area_px = int(min_orange_area_px)
        self._landmarker = None
        self._landmarker_checked = False

    def close(self) -> None:
        """Release any loaded MediaPipe PoseLandmarker C++ resources."""
        if self._landmarker is not None:
            close_fn = getattr(self._landmarker, "close", None)
            if callable(close_fn):
                close_fn()
            self._landmarker = None
        self._landmarker_checked = False

    def __enter__(self) -> "VisionPipeline":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _get_landmarker(self, mp):
        """Lazily load local MediaPipe PoseLandmarker if a .task path exists."""
        if self._landmarker_checked:
            return self._landmarker
        self._landmarker_checked = True
        if self.pose_model_path is not None and self.pose_model_path.is_file():
            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.pose_model_path)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.35,
                min_pose_presence_confidence=0.35,
            )
            self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        return self._landmarker

    @staticmethod
    def _classify_pose_from_landmarks(mp, pose_landmarks) -> str:
        """Classify SAR arm signal from MediaPipe normalized landmarks."""
        lm = pose_landmarks[0]
        PL = mp.tasks.vision.PoseLandmark
        l_sh = lm[PL.LEFT_SHOULDER]
        r_sh = lm[PL.RIGHT_SHOULDER]
        l_wr = lm[PL.LEFT_WRIST]
        r_wr = lm[PL.RIGHT_WRIST]

        l_up = l_wr.y < (l_sh.y - 0.04)
        r_up = r_wr.y < (r_sh.y - 0.04)
        if l_up and r_up:
            return "Y_READY"
        if l_up or r_up:
            return "WAVING_URGENT"
        if l_wr.y > (l_sh.y + 0.08) and r_wr.y > (r_sh.y + 0.08):
            return "N_ABORT"
        return "PERSON_DETECTED"

    @staticmethod
    def _classify_pose_cv_silhouette(person_mask: np.ndarray) -> str:
        """Deterministic arm-raise classifier on a cropped binary person silhouette."""
        ph, pw = person_mask.shape
        if ph < 10 or pw < 6:
            return "NONE"

        ys, xs = np.nonzero(person_mask)
        if len(ys) < 16:
            return "NONE"

        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = person_mask[y0:y1, x0:x1] > 0
        ch, cw = crop.shape
        if ch < 10 or cw < 6:
            return "NONE"

        # Standing figure with arms down at sides has narrow aspect (cw / ch < 0.50)
        if cw < 0.50 * ch:
            return "PERSON_DETECTED"

        top_end = max(3, int(round(0.36 * ch)))
        mid_start = top_end
        mid_end = max(mid_start + 2, int(round(0.78 * ch)))

        left_col = max(1, int(round(0.28 * cw)))
        right_col = min(cw - 1, int(round(0.72 * cw)))

        upper = crop[:top_end, :]
        upper_left = float(upper[:, :left_col].mean()) if left_col > 0 else 0.0
        upper_right = float(upper[:, right_col:].mean()) if right_col < cw else 0.0

        mid = crop[mid_start:mid_end, :]
        mid_left = float(mid[:, :left_col].mean()) if left_col > 0 else 0.0
        mid_right = float(mid[:, right_col:].mean()) if right_col < cw else 0.0

        l_raised = upper_left >= 0.045
        r_raised = upper_right >= 0.045

        if l_raised and r_raised:
            return "Y_READY"
        if l_raised != r_raised:
            return "WAVING_URGENT"
        if mid_left >= 0.055 and mid_right >= 0.055:
            return "N_ABORT"
        return "PERSON_DETECTED"

    def _detect_person_and_pose(
        self,
        cv2,
        mp,
        frame_bgr: np.ndarray,
        gray: np.ndarray,
        hsv: np.ndarray,
        orange_mask: np.ndarray,
        bbox: tuple[int, int, int, int],
        cx: float,
        cy: float,
    ) -> tuple[str, str, np.ndarray]:
        """Find survivor ROI beside the marker, build mp.Image, and classify pose.

        Returns `(pose_signal, pose_backend, full_person_mask)`.
        """
        h_img, w_img = gray.shape
        bx, by, bw, bh = bbox
        rx = max(34, int(bw * 3.5) + 22)
        ry = max(28, int(bh * 3.0) + 18)
        px0 = max(0, int(round(cx)) - rx)
        px1 = min(w_img, int(round(cx)) + rx)
        py0 = max(0, int(round(cy)) - ry)
        py1 = min(h_img, int(round(cy)) + ry)

        full_person_mask = np.zeros_like(gray, dtype=np.uint8)
        if px1 - px0 < 12 or py1 - py0 < 12:
            return "NONE", "none", full_person_mask

        patch_gray = gray[py0:py1, px0:px1]
        patch_hsv = hsv[py0:py1, px0:px1]
        patch_orange = cv2.dilate(orange_mask[py0:py1, px0:px1], _K5)
        strobe_patch = ((patch_hsv[:, :, 2] >= 242) & (patch_hsv[:, :, 1] <= 115)).astype(np.uint8) * 255
        strobe_patch = cv2.dilate(strobe_patch, _K3)

        bg_pixels = patch_gray[(patch_orange == 0) & (strobe_patch == 0)]
        bg_med = float(np.median(bg_pixels)) if bg_pixels.size > 0 else float(np.median(patch_gray))

        # High-contrast bright SAR uniform first; fall back to dark silhouette on bright ground.
        cand_bright = ((patch_gray.astype(np.int16) - int(round(bg_med))) > 78).astype(np.uint8) * 255
        cand_bright[patch_orange > 0] = 0
        cand_bright[strobe_patch > 0] = 0

        best_cnt = None
        best_score = -1.0
        best_mask_patch = None
        all_person_contours = []

        for cand in (cand_bright,):
            cleaned = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, _K3)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 24.0:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if h < 11 or w < 5:
                    continue
                aspect = h / max(w, 1)
                if aspect < 0.65 or aspect > 4.0:
                    continue
                mcx = px0 + x + w * 0.5
                mcy = py0 + y + h * 0.5
                dist = math.hypot(mcx - cx, mcy - cy)
                if dist > max(44.0, max(bw, bh) * 3.0 + 18.0):
                    continue
                all_person_contours.append(cnt)
                score = area / max(dist, 8.0)
                if score > best_score:
                    best_score = score
                    best_cnt = (x, y, w, h, cnt)
                    best_mask_patch = cleaned

        if best_cnt is None and bg_med > 150.0:
            # Fallback for dark silhouettes on very bright backgrounds
            cand_dark = ((int(round(bg_med)) - patch_gray.astype(np.int16)) > 78).astype(np.uint8) * 255
            cand_dark[patch_orange > 0] = 0
            cand_dark[strobe_patch > 0] = 0
            cleaned = cv2.morphologyEx(cand_dark, cv2.MORPH_CLOSE, _K3)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 24.0:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if h < 11 or w < 5:
                    continue
                aspect = h / max(w, 1)
                if aspect < 0.65 or aspect > 4.0:
                    continue
                mcx = px0 + x + w * 0.5
                mcy = py0 + y + h * 0.5
                dist = math.hypot(mcx - cx, mcy - cy)
                if dist > max(44.0, max(bw, bh) * 3.0 + 18.0):
                    continue
                all_person_contours.append(cnt)
                score = area / max(dist, 8.0)
                if score > best_score:
                    best_score = score
                    best_cnt = (x, y, w, h, cnt)
                    best_mask_patch = cleaned

        if best_cnt is None or best_mask_patch is None:
            return "NONE", "none", full_person_mask

        x, y, w, h, cnt = best_cnt
        # Draw all detected survivor contours onto full-image mask so LZ check excludes survivors
        all_patch = np.zeros_like(best_mask_patch)
        cv2.drawContours(all_patch, all_person_contours, -1, 255, -1)
        full_person_mask[py0:py1, px0:px1] = all_patch
        selected_patch = np.zeros_like(best_mask_patch)
        cv2.drawContours(selected_patch, [cnt], -1, 255, -1)

        pad = 6
        cx0 = max(0, px0 + x - pad)
        cy0 = max(0, py0 + y - pad)
        cx1 = min(w_img, px0 + x + w + pad)
        cy1 = min(h_img, py0 + y + h + pad)
        rgb_crop = np.ascontiguousarray(cv2.cvtColor(frame_bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB))

        # Always construct a real MediaPipe Image on the survivor ROI
        if mp is None:
            mp = _mp()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)
        landmarker = self._get_landmarker(mp)
        if landmarker is not None:
            result = landmarker.detect(mp_image)
            if result.pose_landmarks:
                pose_signal = self._classify_pose_from_landmarks(mp, result.pose_landmarks)
                return pose_signal, "mediapipe_tasks", full_person_mask

        # Deterministic offline OpenCV silhouette / arm-pose fallback
        person_crop_mask = selected_patch[y:y + h, x:x + w]
        pose_signal = self._classify_pose_cv_silhouette(person_crop_mask)
        backend = "cv_silhouette_fallback" if pose_signal != "NONE" else "none"
        return pose_signal, backend, full_person_mask

    def analyze(
        self,
        frame_bgr: np.ndarray,
        alt_agl: float,
        phi: float = 0.0,
        *,
        encode_preview: bool = False,
    ) -> VisionDetection:
        """Analyze a nadir BGR uint8 frame and return structured detection + readout."""
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < 8 or frame.shape[1] < 8:
            raise ValueError(
                f"expected non-empty (H, W, 3) BGR image with H,W >= 8, got shape {frame.shape}"
            )
        if frame.dtype != np.uint8:
            raise ValueError(f"expected uint8 BGR image, got dtype {frame.dtype}")
        frame_bgr = np.ascontiguousarray(frame)

        cv2 = _cv2()

        h_img, w_img = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        is_blurry = bool(sharpness < self.blur_threshold)

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # Fluorescent orange VS-17 marker: BGR (0, 95, 255) -> OpenCV HSV ~(11, 255, 255)
        orange_mask = cv2.inRange(hsv, _ORANGE_LO, _ORANGE_HI)
        orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, _K3)

        contours, _ = cv2.findContours(orange_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_cnt = None
        best_area = 0
        best_local_mask = None
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            # Mask strictly to this contour so neighboring orange patches never inflate area/centroid
            local_cnt = cnt - np.array([[[bx, by]]], dtype=cnt.dtype)
            local_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(local_mask, [local_cnt], -1, 255, -1)
            local_mask = cv2.bitwise_and(local_mask, orange_mask[by:by + bh, bx:bx + bw])
            px_area = int(cv2.countNonZero(local_mask))
            if px_area >= self.min_orange_area_px and px_area > best_area:
                best_area = px_area
                best_cnt = (cnt, (bx, by, bw, bh))
                best_local_mask = local_mask

        if best_cnt is None:
            readout = _format_readout(
                marker_found=False,
                is_blurry=is_blurry,
                bearing_label="none",
                dist_m=0.0,
                pose_signal="NONE",
                lz_clear=True,
            )
            preview_b64 = self._encode_preview(
                cv2, frame_bgr, marker_found=False, bbox=None, lz_clear=True,
                pose_signal="NONE", readout=readout,
            ) if encode_preview else None
            return VisionDetection(
                marker_found=False,
                confidence=0.0,
                bearing_label="none",
                rel_x_norm=0.0,
                rel_y_norm=0.0,
                est_ground_offset_m=(0.0, 0.0),
                orange_area_px=0,
                bbox=None,
                strobe_detected=False,
                sharpness=sharpness,
                is_blurry=is_blurry,
                lz_clear=True,
                pose_signal="NONE",
                pose_backend="none",
                readout=readout,
                annotated_jpeg_b64=preview_b64,
            )

        cnt, bbox = best_cnt
        bx, by, bw, bh = bbox
        moments = cv2.moments(best_local_mask)
        if moments["m00"] > 1e-6:
            cx = bx + moments["m10"] / moments["m00"]
            cy = by + moments["m01"] / moments["m00"]
        else:
            cx = bx + bw * 0.5
            cy = by + bh * 0.5

        rel_x_norm = float(np.clip((cx - w_img * 0.5) / (w_img * 0.5), -1.0, 1.0))
        rel_y_norm = float(np.clip((cy - h_img * 0.5) / (h_img * 0.5), -1.0, 1.0))

        # Exact inverse pinhole projection accounting for bank angle phi
        f_px = self.camera_config.focal_length_px()
        xn = (cx - w_img * 0.5) / f_px
        yn = (cy - h_img * 0.5) / f_px
        c_phi, s_phi = math.cos(float(phi)), math.sin(float(phi))
        ray_r = xn * c_phi + s_phi
        ray_f = -yn
        ray_d = max(-xn * s_phi + c_phi, 0.15)
        h_agl = max(float(alt_agl), 5.0)
        t_ray = h_agl / ray_d
        forward_m = float(t_ray * ray_f)
        left_m = float(-t_ray * ray_r)
        dist_m = math.hypot(forward_m, left_m)

        # Body-relative bearing normalized to half-swath at current altitude
        swath_half = max(10.0, h_agl * math.tan(math.radians(self.camera_config.fov_deg * 0.5)))
        bx_body_norm = float(np.clip(-left_m / swath_half, -1.0, 1.0))
        by_body_norm = float(np.clip(-forward_m / swath_half, -1.0, 1.0))
        bearing_label = _bearing_label_from_norm(bx_body_norm, by_body_norm)

        # Survivor pose verification (only when EO frame is sharp)
        if not is_blurry:
            pose_signal, pose_backend, person_mask = self._detect_person_and_pose(
                cv2, None, frame_bgr, gray, hsv, orange_mask, bbox, cx, cy
            )
        else:
            pose_signal, pose_backend = "NONE", "none"
            person_mask = np.zeros_like(gray, dtype=np.uint8)

        # Bright white-yellow strobe check near marker (excluding survivor uniform pixels)
        sr = max(8, max(bw, bh) + 5)
        sx0 = max(0, int(round(cx)) - sr)
        sx1 = min(w_img, int(round(cx)) + sr)
        sy0 = max(0, int(round(cy)) - sr)
        sy1 = min(h_img, int(round(cy)) + sr)
        roi_hsv = hsv[sy0:sy1, sx0:sx1]
        roi_person = person_mask[sy0:sy1, sx0:sx1] > 0
        strobe_px = int(
            np.count_nonzero((roi_hsv[:, :, 2] >= 242) & (roi_hsv[:, :, 1] <= 115) & (~roi_person))
        )
        strobe_detected = bool(2 <= strobe_px <= max(36, bw * bh + 20))

        # LZ clearance check via Canny edge density in annulus around marker/survivor
        lz_r = max(28, int(2.2 * max(bw, bh)) + 22)
        lx0 = max(0, int(round(cx)) - lz_r)
        lx1 = min(w_img, int(round(cx)) + lz_r)
        ly0 = max(0, int(round(cy)) - lz_r)
        ly1 = min(h_img, int(round(cy)) + lz_r)
        edges = cv2.Canny(gray[ly0:ly1, lx0:lx1], 55, 135)

        excl_orange = cv2.dilate(orange_mask[ly0:ly1, lx0:lx1], _K7) > 0
        excl_person = cv2.dilate(person_mask[ly0:ly1, lx0:lx1], _K9) > 0
        # Exclude strobe pixels inside marker area as well
        excl_strobe = (hsv[ly0:ly1, lx0:lx1, 2] >= 242) & (hsv[ly0:ly1, lx0:lx1, 1] <= 115)
        excl_strobe = cv2.dilate(excl_strobe.astype(np.uint8) * 255, _K5) > 0
        lz_eval_mask = ~(excl_orange | excl_person | excl_strobe)
        if np.any(lz_eval_mask):
            edge_density = float((edges[lz_eval_mask] > 0).mean())
        else:
            edge_density = 0.0
        lz_clear = bool(edge_density < self.lz_edge_density_threshold)

        # Confidence combines orange pixel support, sharpness, and pose/strobe confirmation
        area_conf = min(1.0, best_area / 36.0)
        sharp_conf = min(1.0, sharpness / max(self.blur_threshold * 1.5, 1.0))
        bonus = 0.15 if pose_signal != "NONE" else (0.08 if strobe_detected else 0.0)
        confidence = float(np.clip(0.55 * area_conf + 0.30 * sharp_conf + bonus, 0.05, 1.0))

        readout = _format_readout(
            marker_found=True,
            is_blurry=is_blurry,
            bearing_label=bearing_label,
            dist_m=dist_m,
            pose_signal=pose_signal,
            lz_clear=lz_clear,
        )
        preview_b64 = self._encode_preview(
            cv2, frame_bgr, marker_found=True, bbox=bbox, lz_clear=lz_clear,
            pose_signal=pose_signal, readout=readout,
        ) if encode_preview else None

        return VisionDetection(
            marker_found=True,
            confidence=confidence,
            bearing_label=bearing_label,
            rel_x_norm=rel_x_norm,
            rel_y_norm=rel_y_norm,
            est_ground_offset_m=(forward_m, left_m),
            orange_area_px=best_area,
            bbox=bbox,
            strobe_detected=strobe_detected,
            sharpness=sharpness,
            is_blurry=is_blurry,
            lz_clear=lz_clear,
            pose_signal=pose_signal,
            pose_backend=pose_backend,
            readout=readout,
            annotated_jpeg_b64=preview_b64,
        )

    @staticmethod
    def _encode_preview(
        cv2,
        frame_bgr: np.ndarray,
        *,
        marker_found: bool,
        bbox: tuple[int, int, int, int] | None,
        lz_clear: bool,
        pose_signal: str,
        readout: str,
    ) -> str:
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        cx, cy = w // 2, h // 2
        # Crosshair reticle
        cv2.line(vis, (cx - 7, cy), (cx + 7, cy), (190, 235, 190), 1)
        cv2.line(vis, (cx, cy - 7), (cx, cy + 7), (190, 235, 190), 1)
        if marker_found and bbox is not None:
            bx, by, bw, bh = bbox
            color = (40, 230, 80) if lz_clear else (0, 140, 255)
            cv2.rectangle(vis, (max(0, bx - 2), max(0, by - 2)),
                          (min(w - 1, bx + bw + 2), min(h - 1, by + bh + 2)), color, 1)
            tag = pose_signal if pose_signal != "NONE" else "VS-17"
            cv2.putText(vis, tag, (max(2, bx - 2), max(11, by - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)
        hud = "EO LOCK" if marker_found else "EO SCAN"
        cv2.putText(vis, hud, (4, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 245, 220), 1, cv2.LINE_AA)
        # OpenCV Hershey fonts are ASCII-only; replace Unicode em-dash so it never renders as '???'
        ascii_readout = readout.replace("\u2014", "-").encode("ascii", "ignore").decode("ascii")
        cv2.putText(vis, ascii_readout[:28], (4, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (220, 230, 230), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            return ""
        return base64.b64encode(buf).decode("ascii")
