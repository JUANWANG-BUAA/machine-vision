"""Small AprilTag pose-estimation SDK for external video-stream integration.

Typical use:

    from release import AprilTagEstimator, load_config

    estimator = AprilTagEstimator(load_config())
    result = estimator.process_frame(frame_bgr)
"""

from .config import CameraConfig, DetectionConfig, PoseConfig, TagConfig, VisionConfig, load_config
from .estimator import AprilTagEstimator, estimate_frame
from .schemas import FrameResult, PoseResult, TagResult

__all__ = [
    "AprilTagEstimator",
    "CameraConfig",
    "DetectionConfig",
    "FrameResult",
    "PoseConfig",
    "PoseResult",
    "TagConfig",
    "TagResult",
    "VisionConfig",
    "estimate_frame",
    "load_config",
]
