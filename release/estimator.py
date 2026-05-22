"""外部视频流使用的 AprilTag 位姿估计接口。

外部系统通常只需要创建一次 AprilTagEstimator，然后对每一帧调用
process_frame(frame_bgr)。这个文件是 release 包最重要的入口。
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from .config import VisionConfig, load_config
from .detector import create_detector, detect_tags
from .pnp import solve_pose
from .schemas import FrameResult, TagResult


class _UndistortCache:
    """去畸变映射缓存。

    initUndistortRectifyMap 比较耗时，视频流中分辨率和相机参数通常不变，
    因此缓存 remap 所需的 map1/map2，避免每帧重复计算。
    """

    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self._key = None
        self._map1 = None
        self._map2 = None
        self._new_K = None

    def apply(self, frame_bgr, K, dist_coeffs):
        h, w = frame_bgr.shape[:2]
        if dist_coeffs is None or np.asarray(dist_coeffs).size == 0:
            return frame_bgr, K

        key = (
            w,
            h,
            tuple(np.asarray(K, dtype=np.float64).reshape(-1)),
            tuple(np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)),
            self.alpha,
        )
        if key != self._key:
            self._new_K, _ = cv2.getOptimalNewCameraMatrix(
                K, dist_coeffs, (w, h), self.alpha, (w, h)
            )
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                K, dist_coeffs, None, self._new_K, (w, h), cv2.CV_16SC2
            )
            self._key = key

        undistorted = cv2.remap(
            frame_bgr, self._map1, self._map2, interpolation=cv2.INTER_LINEAR
        )
        return undistorted, self._new_K


class AprilTagEstimator:
    """可复用的视频帧 AprilTag 位姿估计器。

    外部系统应构造一次，然后在视频循环里反复调用 process_frame(frame_bgr)。
    """

    def __init__(self, config: Optional[VisionConfig] = None):
        self.config = config or load_config()
        self.detector = create_detector(self.config)
        self._undistorter = _UndistortCache(self.config.camera.undistort_alpha)

    def _prepare_frame(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        K = self.config.camera.scaled_K(w, h)
        dist_coeffs = self.config.camera.dist_coeffs
        if self.config.camera.undistort and dist_coeffs is not None:
            # 如果配置要求去畸变，则先把图像矫正到新相机矩阵 K 下。
            # 后续 PnP 使用矫正后的图像，因此不再传 dist_coeffs。
            frame_bgr, K = self._undistorter.apply(frame_bgr, K, dist_coeffs)
            dist_coeffs_for_pose = None
            undistorted = True
        else:
            # 不去畸变时，PnP 直接使用原始图像和畸变系数。
            dist_coeffs_for_pose = dist_coeffs
            undistorted = False

        return frame_bgr, K, dist_coeffs_for_pose, undistorted

    def process_frame(self, frame_bgr, timestamp: Optional[float] = None) -> FrameResult:
        """从一帧 BGR 图像估计 AprilTag 位姿。

        Args:
            frame_bgr: OpenCV BGR 图像数组。
            timestamp: 可选时间戳；为空时使用 time.time()。
        """
        if frame_bgr is None or not hasattr(frame_bgr, "shape"):
            return FrameResult(
                detected=False,
                tags=[],
                image_width=0,
                image_height=0,
                timestamp=timestamp or time.time(),
                error="invalid_frame",
            )

        frame_bgr, K, dist_coeffs_for_pose, undistorted = self._prepare_frame(frame_bgr)
        h, w = frame_bgr.shape[:2]
        ts = time.time() if timestamp is None else timestamp

        corners_list, ids = detect_tags(frame_bgr, self.detector, self.config)
        if ids is None or len(ids) == 0:
            return FrameResult(
                detected=False,
                tags=[],
                image_width=w,
                image_height=h,
                timestamp=ts,
                camera={
                    "K": K,
                    "dist_coeffs_used_for_pose": dist_coeffs_for_pose,
                    "undistorted": undistorted,
                    "reference_width": self.config.camera.image_width,
                    "reference_height": self.config.camera.image_height,
                },
                metadata={
                    "tag_family": self.config.tag.family,
                    "tag_size_m": self.config.tag.size_m,
                    "preprocess": self.config.detection.preprocess,
                },
                error="tag_not_detected",
            )

        target_ids = self.config.tag.target_ids
        tags = []
        for raw_corners, raw_id in zip(corners_list, ids.reshape(-1)):
            tag_id = int(raw_id)
            if target_ids is not None and tag_id not in target_ids:
                continue

            # OpenCV ArUco 返回角点顺序为 TL/TR/BR/BL，本包保持这个顺序。
            corners = raw_corners.reshape(4, 2).astype(np.float64)
            center = np.mean(corners, axis=0)
            pose = solve_pose(
                corners,
                K,
                self.config.tag.size_m,
                self.config.pose.pnp_flag,
                dist_coeffs=dist_coeffs_for_pose,
            )
            tags.append(TagResult(
                tag_id=tag_id,
                corners=corners,
                center_px=center,
                pose=pose,
            ))

        camera_info = {
            "K": K,
            "dist_coeffs_used_for_pose": dist_coeffs_for_pose,
            "undistorted": undistorted,
            "reference_width": self.config.camera.image_width,
            "reference_height": self.config.camera.image_height,
        }
        metadata = {
            "camera_name": self.config.camera.name,
            "tag_family": self.config.tag.family,
            "tag_size_m": self.config.tag.size_m,
            "target_ids": target_ids,
            "preprocess": self.config.detection.preprocess,
            "corner_refine": self.config.detection.corner_refine,
        }

        if not tags:
            return FrameResult(
                detected=False,
                tags=[],
                image_width=w,
                image_height=h,
                timestamp=ts,
                camera=camera_info,
                metadata=metadata,
                error="target_tag_not_detected",
            )

        return FrameResult(
            detected=True,
            tags=tags,
            image_width=w,
            image_height=h,
            timestamp=ts,
            camera=camera_info,
            metadata=metadata,
            error=None,
        )


def estimate_frame(frame_bgr, config: Optional[VisionConfig] = None) -> FrameResult:
    """单帧便捷函数。

    视频循环中推荐复用 AprilTagEstimator，避免每帧重新创建 detector。
    """
    return AprilTagEstimator(config).process_frame(frame_bgr)
