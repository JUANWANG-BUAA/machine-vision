"""外部视频流使用的 AprilTag 位姿估计接口。

外部系统通常只需要创建一次 AprilTagEstimator，然后对每一帧调用
process_frame(frame_bgr)。这个文件是 release 包最重要的入口。
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np
from vision.camera import UndistortCache

from .config import VisionConfig, load_config
from .detector import create_detector, detect_tags
from .pnp import PoseSmoother, solve_pose
from .schemas import FrameResult, TagResult


class AprilTagEstimator:
    """可复用的视频帧 AprilTag 位姿估计器。

    外部系统应构造一次，然后在视频循环里反复调用 process_frame(frame_bgr)。
    """

    def __init__(self, config: Optional[VisionConfig] = None):
        self.config = config or load_config()
        self.detector = create_detector(self.config)
        self._undistorter = UndistortCache(self.config.camera.undistort_alpha)
        self._last_roi = None
        self._miss_count = 0
        self._frame_index = 0
        self._pose_smoothers = {}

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

    @staticmethod
    def _normalize_roi(roi, image_width: int, image_height: int):
        """把外部传入的 ROI 裁剪到图像范围内。

        roi 格式为 (x, y, w, h)。返回 None 表示使用整帧。
        """
        if roi is None:
            return None
        if len(roi) != 4:
            raise ValueError("roi must be a tuple/list: (x, y, w, h)")
        x, y, w, h = [int(round(v)) for v in roi]
        x = max(0, min(x, image_width - 1))
        y = max(0, min(y, image_height - 1))
        w = max(1, min(w, image_width - x))
        h = max(1, min(h, image_height - y))
        return (x, y, w, h)

    @staticmethod
    def _tag_quality(corners) -> Tuple[tuple, float, float]:
        """计算 bbox、四边形面积和平均边长。"""
        pts = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        x0 = float(np.min(pts[:, 0]))
        y0 = float(np.min(pts[:, 1]))
        x1 = float(np.max(pts[:, 0]))
        y1 = float(np.max(pts[:, 1]))
        area = float(abs(cv2.contourArea(pts.astype(np.float32))))
        edge_lens = [
            np.linalg.norm(pts[i] - pts[(i + 1) % 4])
            for i in range(4)
        ]
        return (x0, y0, x1 - x0, y1 - y0), area, float(np.mean(edge_lens))

    @staticmethod
    def _expand_bbox_to_roi(bbox, image_width: int, image_height: int,
                            expand: float):
        """把 tag bbox 外扩成下一帧动态 ROI。"""
        x, y, w, h = [float(v) for v in bbox]
        cx = x + w / 2.0
        cy = y + h / 2.0
        nw = max(1.0, w * expand)
        nh = max(1.0, h * expand)
        nx = cx - nw / 2.0
        ny = cy - nh / 2.0
        return AprilTagEstimator._normalize_roi(
            (nx, ny, nw, nh), image_width, image_height
        )

    @staticmethod
    def _expand_bboxes_to_roi(bboxes, image_width: int, image_height: int,
                              expand: float):
        """把多个 tag bbox 合并后外扩成下一帧动态 ROI。"""
        if not bboxes:
            return None
        boxes = np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
        x0 = np.min(boxes[:, 0])
        y0 = np.min(boxes[:, 1])
        x1 = np.max(boxes[:, 0] + boxes[:, 2])
        y1 = np.max(boxes[:, 1] + boxes[:, 3])
        return AprilTagEstimator._expand_bbox_to_roi(
            (x0, y0, x1 - x0, y1 - y0), image_width, image_height, expand
        )

    def reset_tracking(self):
        """清空动态 ROI 跟踪状态。外部切换目标或场景时可调用。"""
        self._last_roi = None
        self._miss_count = 0
        self._frame_index = 0
        self._pose_smoothers.clear()

    def _apply_distance_correction(self, pose):
        """按配置对 distance/depth 做可选线性校正。"""
        cfg = self.config.distance_correction
        if not cfg.enabled:
            return pose
        if abs(cfg.slope) < 1e-12:
            pose.error = "distance_correction slope is zero"
            return pose

        apply_to = cfg.apply_to.lower()
        if pose.distance_m is not None and apply_to in ("distance", "both"):
            pose.distance_corrected_m = (
                pose.distance_m - cfg.intercept_m
            ) / cfg.slope
        if pose.depth_m is not None and apply_to in ("depth", "both"):
            pose.depth_corrected_m = (
                pose.depth_m - cfg.intercept_m
            ) / cfg.slope
        return pose

    def _select_tags(self, tags):
        """根据配置排序并限制输出 tag 数量。"""
        sort_by = self.config.selection.sort_by.lower()
        if sort_by == "tag_id":
            tags.sort(key=lambda tag: tag.tag_id)
        elif sort_by == "area":
            tags.sort(key=lambda tag: tag.area_px2, reverse=True)
        elif sort_by == "distance":
            tags.sort(key=lambda tag: (
                tag.pose.distance_m is None,
                float("inf") if tag.pose.distance_m is None else tag.pose.distance_m,
            ))

        max_tags = self.config.selection.max_tags
        if max_tags is not None and max_tags > 0:
            tags = tags[:max_tags]
        return tags

    def process_frame(self, frame_bgr, timestamp: Optional[float] = None,
                      roi=None) -> FrameResult:
        """从一帧 BGR 图像估计 AprilTag 位姿。

        Args:
            frame_bgr: OpenCV BGR 图像数组。
            timestamp: 可选时间戳；为空时使用 time.time()。
            roi: 可选检测区域，格式为 (x, y, w, h)。输出角点仍为原图坐标。
        """
        t_start = time.perf_counter()
        if frame_bgr is None or not hasattr(frame_bgr, "shape"):
            return FrameResult(
                detected=False,
                tags=[],
                image_width=0,
                image_height=0,
                timestamp=timestamp or time.time(),
                metadata={"timing_ms": {"total": 0.0}},
                error="invalid_frame",
            )

        t0 = time.perf_counter()
        frame_bgr, K, dist_coeffs_for_pose, undistorted = self._prepare_frame(frame_bgr)
        t_prepare = time.perf_counter() - t0
        h, w = frame_bgr.shape[:2]
        ts = time.time() if timestamp is None else timestamp
        roi_source = "full"
        self._frame_index += 1
        full_scan_interval = self.config.detection.dynamic_roi_full_scan_interval
        force_full_scan = (
            roi is None
            and self.config.detection.dynamic_roi_enabled
            and full_scan_interval > 0
            and self._frame_index % full_scan_interval == 0
        )
        if roi is not None:
            roi_norm = self._normalize_roi(roi, w, h)
            roi_source = "argument"
        elif force_full_scan:
            roi_norm = None
            roi_source = "full_scan"
        elif self.config.detection.dynamic_roi_enabled and self._last_roi is not None:
            roi_norm = self._normalize_roi(self._last_roi, w, h)
            roi_source = "dynamic"
        elif self.config.detection.roi is not None:
            roi_norm = self._normalize_roi(self.config.detection.roi, w, h)
            roi_source = "config"
        else:
            roi_norm = None

        if roi_norm is None:
            detect_frame = frame_bgr
            roi_offset = np.array([0.0, 0.0], dtype=np.float64)
        else:
            x, y, rw, rh = roi_norm
            detect_frame = frame_bgr[y:y + rh, x:x + rw]
            roi_offset = np.array([x, y], dtype=np.float64)

        t0 = time.perf_counter()
        corners_list, ids = detect_tags(detect_frame, self.detector, self.config)
        t_detect = time.perf_counter() - t0
        if ids is None or len(ids) == 0:
            if self.config.detection.dynamic_roi_enabled:
                self._miss_count += 1
                if self._miss_count >= self.config.detection.dynamic_roi_miss_fallback:
                    self._last_roi = None
            total = time.perf_counter() - t_start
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
                    "roi": roi_norm,
                    "roi_source": roi_source,
                    "dynamic_roi": {
                        "enabled": self.config.detection.dynamic_roi_enabled,
                        "frame_index": self._frame_index,
                        "full_scan_interval": full_scan_interval,
                        "miss_count": self._miss_count,
                        "next_roi": self._last_roi,
                    },
                    "timing_ms": {
                        "prepare": round(t_prepare * 1000.0, 3),
                        "detect": round(t_detect * 1000.0, 3),
                        "pnp": 0.0,
                        "total": round(total * 1000.0, 3),
                    },
                },
                error="tag_not_detected",
            )

        target_ids = self.config.tag.target_ids
        tags = []
        pnp_seconds = 0.0
        for raw_corners, raw_id in zip(corners_list, ids.reshape(-1)):
            tag_id = int(raw_id)
            if target_ids is not None and tag_id not in target_ids:
                continue

            # OpenCV ArUco 返回角点顺序为 TL/TR/BR/BL，本包保持这个顺序。
            corners = raw_corners.reshape(4, 2).astype(np.float64) + roi_offset
            center = np.mean(corners, axis=0)
            bbox, area, avg_edge = self._tag_quality(corners)
            t0 = time.perf_counter()
            smoother = self._pose_smoothers.setdefault(
                tag_id,
                PoseSmoother(alpha=max(0.0, min(1.0, self.config.pose.smooth_alpha))),
            )
            pose = solve_pose(
                corners,
                K,
                self.config.tag.size_m,
                self.config.pose,
                dist_coeffs=dist_coeffs_for_pose,
                smoother=smoother,
            )
            pnp_seconds += time.perf_counter() - t0
            pose = self._apply_distance_correction(pose)
            tags.append(TagResult(
                tag_id=tag_id,
                corners=corners,
                center_px=center,
                bbox=bbox,
                area_px2=area,
                avg_edge_px=avg_edge,
                roi=roi_norm,
                pose=pose,
            ))

        tracked_tags = tags
        tags = self._select_tags(tags)

        camera_info = {
            "K": K,
            "dist_coeffs_used_for_pose": dist_coeffs_for_pose,
            "undistorted": undistorted,
            "reference_width": self.config.camera.image_width,
            "reference_height": self.config.camera.image_height,
            "scale_x": float(w) / float(self.config.camera.image_width),
            "scale_y": float(h) / float(self.config.camera.image_height),
        }
        total = time.perf_counter() - t_start
        metadata = {
            "camera_name": self.config.camera.name,
            "tag_family": self.config.tag.family,
            "tag_size_m": self.config.tag.size_m,
            "target_ids": target_ids,
            "preprocess": self.config.detection.preprocess,
            "corner_refine": self.config.detection.corner_refine,
            "roi_source": roi_source,
            "selection": {
                "sort_by": self.config.selection.sort_by,
                "max_tags": self.config.selection.max_tags,
            },
            "distance_correction": {
                "enabled": self.config.distance_correction.enabled,
                "slope": self.config.distance_correction.slope,
                "intercept_m": self.config.distance_correction.intercept_m,
                "apply_to": self.config.distance_correction.apply_to,
            },
            "roi": roi_norm,
            "dynamic_roi": {
                "enabled": self.config.detection.dynamic_roi_enabled,
                "expand": self.config.detection.dynamic_roi_expand,
                "miss_fallback": self.config.detection.dynamic_roi_miss_fallback,
                "full_scan_interval": full_scan_interval,
                "frame_index": self._frame_index,
                "miss_count": self._miss_count,
                "next_roi": self._last_roi,
            },
            "timing_ms": {
                "prepare": round(t_prepare * 1000.0, 3),
                "detect": round(t_detect * 1000.0, 3),
                "pnp": round(pnp_seconds * 1000.0, 3),
                "total": round(total * 1000.0, 3),
            },
        }

        if not tags:
            if self.config.detection.dynamic_roi_enabled:
                self._miss_count += 1
                if self._miss_count >= self.config.detection.dynamic_roi_miss_fallback:
                    self._last_roi = None
                metadata["dynamic_roi"]["miss_count"] = self._miss_count
                metadata["dynamic_roi"]["next_roi"] = self._last_roi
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

        if self.config.detection.dynamic_roi_enabled:
            self._miss_count = 0
            self._last_roi = self._expand_bboxes_to_roi(
                [tag.bbox for tag in tracked_tags],
                w,
                h,
                self.config.detection.dynamic_roi_expand,
            )
            metadata["dynamic_roi"]["miss_count"] = self._miss_count
            metadata["dynamic_roi"]["next_roi"] = self._last_roi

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


def estimate_frame(frame_bgr, config: Optional[VisionConfig] = None,
                   roi=None) -> FrameResult:
    """单帧便捷函数。

    视频循环中推荐复用 AprilTagEstimator，避免每帧重新创建 detector。
    """
    return AprilTagEstimator(config).process_frame(frame_bgr, roi=roi)
