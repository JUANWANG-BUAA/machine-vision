"""release 包内部的 AprilTag 检测薄适配层。

所有检测原语都在 vision.detector 中实现；这里只负责把 VisionConfig
翻译成 vision.detector 的显式参数。
"""

from __future__ import annotations

from typing import Tuple

from vision.detector import create_aruco_detector
from vision.detector import detect_tags as _vision_detect_tags
from vision.detector import preprocess_image  # re-export（向后兼容）

from .config import VisionConfig

__all__ = ["create_detector", "detect_tags", "preprocess_image"]


def create_detector(config: VisionConfig):
    """根据配置创建 OpenCV ArUco/AprilTag 检测器。"""
    return create_aruco_detector(
        config.tag.family_id,
        corner_refine=config.detection.corner_refine,
    )


def detect_tags(frame_bgr, detector, config: VisionConfig) -> Tuple[list, object]:
    """检测一帧图像中的标签，返回 OpenCV 原始 corners 和 ids。"""
    corners, ids, _ = _vision_detect_tags(
        frame_bgr, detector, preprocess=config.detection.preprocess
    )
    return corners, ids
