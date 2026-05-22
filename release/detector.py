"""release 包内部的 AprilTag 检测工具。"""

from __future__ import annotations

from typing import Tuple

import cv2

from .config import VisionConfig


def create_detector(config: VisionConfig):
    """根据配置创建 OpenCV ArUco/AprilTag 检测器。"""
    dictionary = cv2.aruco.getPredefinedDictionary(config.tag.family_id)
    params = cv2.aruco.DetectorParameters()
    if config.detection.corner_refine and hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        # 亚像素角点精化通常能提升 PnP 稳定性，但也会让角点不再是整数。
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(dictionary, params)


def preprocess_image(frame_bgr, method: str):
    """检测前预处理。默认 none 更快，低质量画面可尝试 bilateral/gaussian/median。"""
    if method == "none":
        return frame_bgr
    if method == "bilateral":
        return cv2.bilateralFilter(frame_bgr, 9, 75, 75)
    if method == "gaussian":
        return cv2.GaussianBlur(frame_bgr, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(frame_bgr, 5)
    return frame_bgr


def detect_tags(frame_bgr, detector, config: VisionConfig) -> Tuple[list, object]:
    """检测一帧图像中的标签，返回 OpenCV 原始 corners 和 ids。"""
    filtered = preprocess_image(frame_bgr, config.detection.preprocess)
    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    return corners, ids
