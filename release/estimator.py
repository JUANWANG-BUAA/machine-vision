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
from .roi import RoiTracker
from .schemas import FrameResult, TagResult


class AprilTagEstimator:
    """可复用的视频帧 AprilTag 位姿估计器。

    外部系统应构造一次，然后在视频循环里反复调用 process_frame(frame_bgr)。
    """

    def __init__(self, config: Optional[VisionConfig] = None):
        self.config = config or load_config()
        self.detector = create_detector(self.config)
        self._undistorter = UndistortCache(self.config.camera.undistort_alpha)
        det = self.config.detection
        self._roi_tracker = RoiTracker(
            enabled=det.dynamic_roi_enabled,
            expand=det.dynamic_roi_expand,
            miss_fallback=det.dynamic_roi_miss_fallback,
            full_scan_interval=det.dynamic_roi_full_scan_interval,
            config_roi=det.roi,
        )
        self._pose_smoothers = {}

    # ── pipeline 各阶段 ─────────────────────────────────────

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
    def _tag_geometry(corners) -> Tuple[tuple, float, float]:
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

    def _solve_tag_poses(self, corners_list, ids, roi_offset, roi_norm,
                         K, dist_coeffs_for_pose):
        """逐 tag 做 PnP 和距离校正，返回 (tags, pnp_seconds)。

        只按 target_ids 过滤；选择排序/截断由 _select_tags 负责。
        """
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
            bbox, area, avg_edge = self._tag_geometry(corners)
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
        return tags, pnp_seconds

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

    # ── 装配（三条返回路径共用）─────────────────────────────

    def _build_camera_info(self, K, dist_coeffs_for_pose, undistorted,
                           w: int, h: int) -> dict:
        return {
            "K": K,
            "dist_coeffs_used_for_pose": dist_coeffs_for_pose,
            "undistorted": undistorted,
            "reference_width": self.config.camera.image_width,
            "reference_height": self.config.camera.image_height,
            "scale_x": float(w) / float(self.config.camera.image_width),
            "scale_y": float(h) / float(self.config.camera.image_height),
        }

    def _build_metadata(self, roi_norm, roi_source: str,
                        t_prepare: float, t_detect: float,
                        pnp_seconds: float, total: float) -> dict:
        """组装 metadata。调用前必须先更新 RoiTracker，保证状态一致。"""
        cfg = self.config
        return {
            "camera_name": cfg.camera.name,
            "tag_family": cfg.tag.family,
            "tag_size_m": cfg.tag.size_m,
            "target_ids": cfg.tag.target_ids,
            "preprocess": cfg.detection.preprocess,
            "corner_refine": cfg.detection.corner_refine,
            "roi": roi_norm,
            "roi_source": roi_source,
            "selection": {
                "sort_by": cfg.selection.sort_by,
                "max_tags": cfg.selection.max_tags,
            },
            "distance_correction": {
                "enabled": cfg.distance_correction.enabled,
                "slope": cfg.distance_correction.slope,
                "intercept_m": cfg.distance_correction.intercept_m,
                "apply_to": cfg.distance_correction.apply_to,
            },
            "dynamic_roi": self._roi_tracker.state_dict(),
            "timing_ms": {
                "prepare": round(t_prepare * 1000.0, 3),
                "detect": round(t_detect * 1000.0, 3),
                "pnp": round(pnp_seconds * 1000.0, 3),
                "total": round(total * 1000.0, 3),
            },
        }

    # ── 对外 API ───────────────────────────────────────────

    def reset_tracking(self):
        """清空动态 ROI 跟踪状态。外部切换目标或场景时可调用。"""
        self._roi_tracker.reset()
        self._pose_smoothers.clear()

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
                timestamp=time.time() if timestamp is None else timestamp,
                metadata={"timing_ms": {"total": 0.0}},
                error="invalid_frame",
            )

        # 1. prepare：缩放 K、可选去畸变
        t0 = time.perf_counter()
        frame_bgr, K, dist_coeffs_for_pose, undistorted = self._prepare_frame(frame_bgr)
        t_prepare = time.perf_counter() - t0
        h, w = frame_bgr.shape[:2]
        ts = time.time() if timestamp is None else timestamp

        # 2. ROI 决策（委托 RoiTracker）
        roi_norm, roi_source = self._roi_tracker.next_roi(roi, w, h)
        if roi_norm is None:
            detect_frame = frame_bgr
            roi_offset = np.array([0.0, 0.0], dtype=np.float64)
        else:
            x, y, rw, rh = roi_norm
            detect_frame = frame_bgr[y:y + rh, x:x + rw]
            roi_offset = np.array([x, y], dtype=np.float64)

        # 3. 检测
        t0 = time.perf_counter()
        corners_list, ids = detect_tags(detect_frame, self.detector, self.config)
        t_detect = time.perf_counter() - t0

        camera_info = self._build_camera_info(
            K, dist_coeffs_for_pose, undistorted, w, h)

        if ids is None or len(ids) == 0:
            # 早退：无任何检测。先更新 tracker 再读状态造 metadata。
            self._roi_tracker.on_miss()
            total = time.perf_counter() - t_start
            return FrameResult(
                detected=False,
                tags=[],
                image_width=w,
                image_height=h,
                timestamp=ts,
                camera=camera_info,
                metadata=self._build_metadata(
                    roi_norm, roi_source, t_prepare, t_detect, 0.0, total),
                error="tag_not_detected",
            )

        # 4. 逐 tag PnP + 5. 距离校正（target_ids 过滤在此完成）
        tags, pnp_seconds = self._solve_tag_poses(
            corners_list, ids, roi_offset, roi_norm, K, dist_coeffs_for_pose)

        # tracked_tags 保留选择排序/截断前的完整集合，用于更新动态 ROI。
        tracked_tags = tags
        # 6. 选择排序
        tags = self._select_tags(tags)

        if not tags:
            # 早退：检测到的 tag 都被 target_ids 过滤掉。
            self._roi_tracker.on_miss()
            total = time.perf_counter() - t_start
            return FrameResult(
                detected=False,
                tags=[],
                image_width=w,
                image_height=h,
                timestamp=ts,
                camera=camera_info,
                metadata=self._build_metadata(
                    roi_norm, roi_source, t_prepare, t_detect,
                    pnp_seconds, total),
                error="target_tag_not_detected",
            )

        # 先更新 tracker（用完整 tracked 集合），再读状态造 metadata。
        self._roi_tracker.on_detected([tag.bbox for tag in tracked_tags], w, h)

        # 7. 装配
        total = time.perf_counter() - t_start
        return FrameResult(
            detected=True,
            tags=tags,
            image_width=w,
            image_height=h,
            timestamp=ts,
            camera=camera_info,
            metadata=self._build_metadata(
                roi_norm, roi_source, t_prepare, t_detect, pnp_seconds, total),
            error=None,
        )
