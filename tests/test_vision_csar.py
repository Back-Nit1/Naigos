"""Offline tests for the OpenCV + MediaPipe downward vision and CSAR controller."""

from __future__ import annotations

import ast
import base64
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from naigos.data.geodetic import GeoRef
from naigos.env.config import EnvConfig, TerrainConfig
from naigos.env.flight_env import NaigosEnv
from naigos.env.terrain import sample_height
from naigos.vision import (
    MISSION_CATALOG,
    CSARMissionController,
    CameraConfig,
    DownwardCamera,
    PlaneMissionState,
    StrandedGroup,
    VisionDetection,
    VisionPipeline,
)

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "naigos"


def _imported_modules(path: Path) -> set[str]:
    out: set[str] = set()
    tree = ast.parse(path.read_text())
    rel = path.relative_to(REPO)
    parts = rel.with_suffix("").parts
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                out.add(node.module or "")
            else:
                base = parts[: len(parts) - node.level]
                out.add(".".join([*base, node.module] if node.module else list(base)))
    return out


def test_vision_import_does_not_eagerly_load_cv2_or_mediapipe():
    code = (
        "import sys; import naigos; import naigos.vision; "
        "assert 'cv2' not in sys.modules; "
        "assert 'mediapipe' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_pyproject_vision_extra_is_optional_and_excluded_from_all():
    doc = tomllib.loads((REPO / "pyproject.toml").read_text())
    core_deps = " ".join(doc["project"]["dependencies"])
    assert "opencv" not in core_deps and "mediapipe" not in core_deps
    opt = doc["project"]["optional-dependencies"]
    assert "vision" in opt
    vision_str = " ".join(opt["vision"])
    assert "opencv-python>=4.10" in vision_str
    assert "mediapipe>=0.10" in vision_str
    all_str = " ".join(opt["all"])
    assert "vision" not in all_str


@pytest.mark.parametrize("package", ["env", "rl", "data"])
def test_simulation_packages_never_import_vision_cv2_or_mediapipe(package: str):
    offenders = []
    forbidden_roots = {"cv2", "mediapipe"}
    for path in sorted((PKG / package).rglob("*.py")):
        for mod in _imported_modules(path):
            parts = mod.split(".")
            if parts[0] in forbidden_roots or "vision" in parts:
                offenders.append(f"{path.relative_to(REPO)} -> {mod}")
    assert not offenders, f"simulation imports vision stack: {offenders}"


def test_blank_terrain_produces_no_detection():
    cam = DownwardCamera()
    pipe = VisionPipeline()
    for psi in (0.0, 1.1, -2.3):
        for alt in (400.0, 1200.0, 2400.0):
            frame = cam.render([45_000.0, 52_000.0, alt + 200.0], psi, 0.0, alt, groups=[])
            assert frame.shape == (160, 160, 3)
            assert frame.dtype == np.uint8
            det = pipe.analyze(frame, alt)
            assert det.marker_found is False
            assert det.bearing_label == "none"
            assert det.pose_signal == "NONE"
            assert det.pose_backend == "none"
            assert "scanning" in det.readout.lower()


def test_out_of_range_marker_is_not_detected():
    cam = DownwardCamera(CameraConfig(max_range_m=6000.0))
    pipe = VisionPipeline()
    far_group = StrandedGroup(group_id=1, pos_enu=(68_000.0, 50_000.0, 100.0))
    frame = cam.render([50_000.0, 50_000.0, 2600.0], 0.0, 0.0, 2500.0, groups=[far_group])
    det = pipe.analyze(frame, 2500.0)
    assert det.marker_found is False


@pytest.mark.parametrize(
    ("psi", "fwd_m", "left_m", "expected_label", "sign_x", "sign_y"),
    [
        (0.0, 0.0, 0.0, "directly below", 0, 0),
        (0.0, 0.0, 280.0, "to my left", -1, 0),
        (0.0, 0.0, -280.0, "to my right", 1, 0),
        (0.0, 280.0, 0.0, "ahead", 0, -1),
        (0.0, -280.0, 0.0, "behind", 0, 1),
        (0.0, 240.0, 240.0, "ahead-left", -1, -1),
        (0.0, 240.0, -240.0, "ahead-right", 1, -1),
        (math.pi / 2.0, 0.0, 280.0, "to my left", -1, 0),
        (math.pi / 2.0, 280.0, 0.0, "ahead", 0, -1),
    ],
)
def test_directional_marker_bearings_and_readouts(
    psi: float,
    fwd_m: float,
    left_m: float,
    expected_label: str,
    sign_x: int,
    sign_y: int,
):
    cam = DownwardCamera()
    pipe = VisionPipeline()
    pos = np.array([50_000.0, 50_000.0, 1_500.0])
    alt = 1_400.0  # high enough that pose is NONE on search pass, or verifies offset cleanly
    gx = pos[0] + fwd_m * math.cos(psi) - left_m * math.sin(psi)
    gy = pos[1] + fwd_m * math.sin(psi) + left_m * math.cos(psi)
    grp = StrandedGroup(group_id=1, pos_enu=(gx, gy, 100.0))

    frame = cam.render(pos, psi, 0.0, alt, groups=[grp], sim_t=0.5)
    det = pipe.analyze(frame, alt)
    assert det.marker_found is True
    assert det.bearing_label == expected_label
    assert det.orange_area_px >= 4
    assert det.bbox is not None
    if sign_x < 0:
        assert det.rel_x_norm < -0.15
        assert det.est_ground_offset_m[1] > 150.0
    elif sign_x > 0:
        assert det.rel_x_norm > 0.15
        assert det.est_ground_offset_m[1] < -150.0
    if sign_y < 0:
        assert det.rel_y_norm < -0.15
        assert det.est_ground_offset_m[0] > 150.0
    elif sign_y > 0:
        assert det.rel_y_norm > 0.15
        assert det.est_ground_offset_m[0] < -150.0
    if expected_label == "directly below":
        assert abs(det.rel_x_norm) < 0.15 and abs(det.rel_y_norm) < 0.15
    assert expected_label in det.readout.lower()


def test_high_bank_angle_reduces_sharpness_and_triggers_blur_gate():
    cam = DownwardCamera()
    pipe = VisionPipeline()
    pos = [50_000.0, 50_000.0, 500.0]
    grp = StrandedGroup(group_id=1, pos_enu=(50_000.0, 50_000.0, 100.0))

    sharp_frame = cam.render(pos, 0.0, 0.0, 400.0, groups=[grp])
    blur_frame = cam.render(pos, 0.0, 0.48, 400.0, groups=[grp])

    det_sharp = pipe.analyze(sharp_frame, 400.0, phi=0.0)
    det_blur = pipe.analyze(blur_frame, 400.0, phi=0.48)

    assert det_sharp.is_blurry is False
    assert det_blur.sharpness < det_sharp.sharpness * 0.25
    assert det_blur.is_blurry is True
    assert "blurry" in det_blur.readout.lower()
    assert "level wings" in det_blur.readout.lower()


def test_mediapipe_image_constructed_and_sar_poses_classified(monkeypatch):
    import mediapipe as mp

    constructed_images: list[tuple[tuple[int, ...], object]] = []
    orig_image = mp.Image

    def spy_image(*, image_format, data):
        img = orig_image(image_format=image_format, data=data)
        constructed_images.append((tuple(data.shape), image_format))
        return img

    monkeypatch.setattr(mp, "Image", spy_image)

    cam = DownwardCamera()
    pipe = VisionPipeline()
    pos = [50_000.0, 50_000.0, 500.0]

    for signal in ("Y_READY", "WAVING_URGENT", "N_ABORT", "PERSON_DETECTED"):
        grp = StrandedGroup(group_id=1, pos_enu=(50_000.0, 50_000.0, 100.0), signal=signal, count=2)
        frame = cam.render(pos, 0.0, 0.0, 400.0, groups=[grp], sim_t=0.5)
        det = pipe.analyze(frame, 400.0)
        assert det.marker_found is True
        assert det.pose_signal == signal
        assert det.pose_backend == "cv_silhouette_fallback"
        if signal == "Y_READY":
            assert "SAR 'Y' signal confirmed" in det.readout

    assert len(constructed_images) >= 4
    assert all(fmt == mp.ImageFormat.SRGB and shape[2] == 3 for shape, fmt in constructed_images)


def test_mediapipe_tasks_landmark_classifier_branch():
    import mediapipe as mp

    PL = mp.tasks.vision.PoseLandmark
    landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(33)]
    landmarks[PL.LEFT_SHOULDER] = SimpleNamespace(x=0.4, y=0.45)
    landmarks[PL.RIGHT_SHOULDER] = SimpleNamespace(x=0.6, y=0.45)
    landmarks[PL.LEFT_WRIST] = SimpleNamespace(x=0.25, y=0.20)
    landmarks[PL.RIGHT_WRIST] = SimpleNamespace(x=0.75, y=0.22)

    class FakeLandmarker:
        def detect(self, mp_image):
            assert isinstance(mp_image, mp.Image)
            return SimpleNamespace(pose_landmarks=[landmarks])

    cam = DownwardCamera()
    pipe = VisionPipeline()
    pipe._landmarker = FakeLandmarker()
    pipe._landmarker_checked = True

    grp = StrandedGroup(group_id=1, pos_enu=(50_000.0, 50_000.0, 100.0), signal="Y_READY")
    frame = cam.render([50_000.0, 50_000.0, 500.0], 0.0, 0.0, 400.0, groups=[grp])
    det = pipe.analyze(frame, 400.0)
    assert det.pose_signal == "Y_READY"
    assert det.pose_backend == "mediapipe_tasks"


def test_lz_clearance_strobe_and_annotated_preview():
    import cv2

    cam = DownwardCamera()
    pipe = VisionPipeline()
    pos = [50_000.0, 50_000.0, 500.0]

    clean_grp = StrandedGroup(group_id=1, pos_enu=(50_000.0, 50_000.0, 100.0), lz_clutter=False)
    clutter_grp = StrandedGroup(group_id=2, pos_enu=(50_000.0, 50_000.0, 100.0), lz_clutter=True)

    f_clean_strobe = cam.render(pos, 0.0, 0.0, 400.0, groups=[clean_grp], strobe_on=True)
    f_clean_dark = cam.render(pos, 0.0, 0.0, 400.0, groups=[clean_grp], strobe_on=False)
    f_clutter = cam.render(pos, 0.0, 0.0, 400.0, groups=[clutter_grp], strobe_on=True)

    d_clean = pipe.analyze(f_clean_strobe, 400.0, encode_preview=True)
    d_dark = pipe.analyze(f_clean_dark, 400.0, encode_preview=False)
    d_clutter = pipe.analyze(f_clutter, 400.0, encode_preview=False)

    assert d_clean.lz_clear is True
    assert d_clean.strobe_detected is True
    assert d_dark.strobe_detected is False
    assert d_clutter.lz_clear is False
    assert "obstructed" in d_clutter.readout.lower()

    assert d_clean.annotated_jpeg_b64 is not None
    raw = base64.b64decode(d_clean.annotated_jpeg_b64)
    assert raw.startswith(b"\xff\xd8")
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (160, 160, 3)


def test_mission_catalog_is_strictly_non_offensive():
    assert set(MISSION_CATALOG) == {
        "csar",
        "isr",
        "medevac_airdrop",
        "comms_relay",
        "maritime_sar",
        "disaster_survey",
    }
    for entry in MISSION_CATALOG.values():
        assert entry["offensive_capabilities"] is False
        assert tuple(entry["action_space"]) == ("bank_cmd", "gamma_cmd", "throttle_cmd")


def test_csar_controller_full_flight_lifecycle_and_payload():
    cfg = EnvConfig(
        n_blue=1,
        n_threat=4,
        n_threat_active=0,
        terrain=TerrainConfig(nx=64, ny=64, cell=1500.0),
        max_steps=300,
    )
    env = NaigosEnv(cfg)
    state, _ = env.reset(jax.random.PRNGKey(7))
    hmap = np.asarray(state.hmap)

    px, py, _ = np.asarray(state.air.pos[0])
    gx, gy = float(px + 18_000.0), float(py)
    gz = float(sample_height(state.hmap, cfg.terrain, jnp.array(gx), jnp.array(gy)))
    grp = StrandedGroup(group_id=1, pos_enu=(gx, gy, gz), count=3, signal="Y_READY", state="hidden")

    ctrl = CSARMissionController(
        bounds=np.asarray(state.bounds),
        hmap=hmap,
        terrain_cfg=cfg.terrain,
        n_planes=1,
        n_groups=1,
        groups=[grp],
        boarding_required_s=6.0,
    )

    phases_seen: list[str] = []
    for _ in range(250):
        ground = np.asarray(sample_height(state.hmap, cfg.terrain, state.air.pos[:, 0], state.air.pos[:, 1]))
        alt_agl = np.asarray(state.air.pos[:, 2]) - ground
        res = ctrl.step(
            state.air.pos,
            state.air.psi,
            state.air.gamma,
            state.air.phi,
            state.air.speed,
            alt_agl,
            state.alive,
            cfg.dt,
            render_preview=True,
        )
        ph = res["phases"][0]
        if not phases_seen or phases_seen[-1] != ph:
            phases_seen.append(ph)

        base = np.zeros((1, 3), dtype=np.float32)
        actions = ctrl.steer_actions(
            base,
            state.air.pos,
            state.air.psi,
            state.air.gamma,
            state.air.phi,
            state.air.speed,
            alt_agl,
            state.alive,
            np.zeros((1,)),
        )
        assert actions.shape == (1, 3)
        assert np.all(actions >= -1.0) and np.all(actions <= 1.0)

        state, _, _, _, _ = env.step(state, jnp.asarray(actions))
        if ctrl.planes[0].total_rescued >= 3 and ph == "SEARCH" and len(phases_seen) >= 6:
            break

    assert phases_seen == ["SEARCH", "CIRCLE_BACK", "VERIFY", "PICKUP_DOCK", "EXFIL", "SEARCH"]
    assert ctrl.planes[0].total_rescued == 3
    assert ctrl.planes[0].passengers_aboard == 0
    # Once all groups were extracted, controller respawned a fresh batch
    assert any(g.state == "hidden" for g in ctrl.groups)

    georef = GeoRef(utm_epsg=32639, origin_easting_m=500_000.0, origin_northing_m=3_900_000.0)
    payload = ctrl.to_frame_payload(georef)
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["mission_type"] == "CSAR"
    assert decoded["total_rescued"] == 3
    assert len(decoded["groups"]) >= 1
    assert "lon" in decoded["groups"][0] and "lat" in decoded["groups"][0]
    assert decoded["planes"][0]["preview_jpeg_b64"] is not None


def test_steer_actions_yields_to_rl_policy_under_high_threat_lock():
    ctrl = CSARMissionController(bounds=(0.0, 50_000.0, 0.0, 50_000.0), n_planes=2, n_groups=2)
    ctrl.planes[0] = PlaneMissionState(
        plane_id=0,
        phase="CIRCLE_BACK",
        target_group_id=1,
        estimated_target_enu=(30_000.0, 25_000.0, 0.0),
    )
    ctrl.planes[1] = PlaneMissionState(
        plane_id=1,
        phase="PICKUP_DOCK",
        target_group_id=2,
        estimated_target_enu=(32_000.0, 25_000.0, 0.0),
    )
    base = np.array([[0.75, -0.40, 0.90], [-0.65, 0.30, -0.50]], dtype=np.float32)
    pos = np.array([[20_000.0, 25_000.0, 600.0], [31_500.0, 25_000.0, 500.0]])
    psi = np.array([0.0, 0.0])
    gamma = np.array([0.0, 0.0])
    phi = np.array([0.0, 0.0])
    speed = np.array([150.0, 90.0])
    alt_agl = np.array([600.0, 500.0])
    alive = np.array([True, True])

    # Plane 0 has high threat lock (> 0.35): must yield completely to evasive base action
    # Plane 1 has zero lock: should use CSAR guidance (not identical to base)
    actions = ctrl.steer_actions(base, pos, psi, gamma, phi, speed, alt_agl, alive, np.array([0.55, 0.0]))
    assert actions.shape == (2, 3)
    assert np.all(actions >= -1.0) and np.all(actions <= 1.0)
    np.testing.assert_allclose(actions[0], base[0], atol=1e-6)
    assert not np.allclose(actions[1], base[1], atol=1e-3)


def test_analyze_rejects_invalid_frame_shapes_and_dtypes():
    with VisionPipeline() as pipe:
        with pytest.raises(ValueError, match="BGR image"):
            pipe.analyze(np.zeros((160, 160), dtype=np.uint8), 500.0)
        with pytest.raises(ValueError, match="BGR image"):
            pipe.analyze(np.zeros((4, 4, 3), dtype=np.uint8), 500.0)
        with pytest.raises(ValueError, match="uint8"):
            pipe.analyze(np.zeros((160, 160, 3), dtype=np.float32), 500.0)


def test_contour_exact_orange_centroid_not_skewed_by_second_patch():
    import cv2

    img = np.full((160, 160, 3), (65, 92, 82), dtype=np.uint8)
    # L-shaped / concave primary orange patch around (40..66, 40..66)
    cv2.rectangle(img, (40, 40), (66, 48), (0, 95, 255), -1)
    cv2.rectangle(img, (40, 40), (48, 66), (0, 95, 255), -1)
    # Smaller separate orange patch tucked inside the L's bounding rectangle
    cv2.rectangle(img, (58, 58), (64, 64), (0, 95, 255), -1)

    det = VisionPipeline().analyze(img, alt_agl=500.0)
    assert det.marker_found is True
    # Exact area of the L-shaped contour is 27*9 + 18*9 = 405 px (not +49 from the inner box)
    assert 390 <= det.orange_area_px <= 420


def test_csar_on_retask_releases_group_and_clears_passengers():
    group = StrandedGroup(
        group_id=1,
        pos_enu=(25_000.0, 25_000.0, 100.0),
        count=3,
        state="boarding",
        boarding_s=3.0,
        assigned_plane=0,
    )
    ctrl = CSARMissionController(
        bounds=(0.0, 50_000.0, 0.0, 50_000.0), n_planes=2, groups=[group]
    )
    ctrl.planes[0].phase = "PICKUP_DOCK"
    ctrl.planes[0].target_group_id = 1
    ctrl.planes[0].passengers_aboard = 2

    ctrl.on_retask(np.array([True, False]))
    assert ctrl.planes[0].phase == "SEARCH"
    assert ctrl.planes[0].passengers_aboard == 0
    assert ctrl.planes[0].target_group_id is None
    assert group.assigned_plane is None
    assert group.state == "hidden"
    assert group.boarding_s == 0.0
