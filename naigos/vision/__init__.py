"""Optional downward-facing OpenCV + MediaPipe EO vision and CSAR mission package.

Isolated from `naigos.env`, `naigos.rl`, and `naigos.data`. Heavy vision libraries
(`cv2`, `mediapipe`) are imported lazily inside camera/detector execution paths.
"""

from .camera import CameraConfig, DownwardCamera
from .csar import (
    MISSION_CATALOG,
    CSARMissionController,
    PlaneMissionState,
    StrandedGroup,
)
from .detector import VisionDetection, VisionPipeline

__all__ = [
    "CameraConfig",
    "DownwardCamera",
    "VisionDetection",
    "VisionPipeline",
    "MISSION_CATALOG",
    "StrandedGroup",
    "PlaneMissionState",
    "CSARMissionController",
]
