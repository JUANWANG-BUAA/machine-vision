"""release 包稳定输出结构。

FrameResult/TagResult/PoseResult 是外部系统应该依赖的数据结构。
需要跨进程或网络传输时，可以调用 to_dict() 转成 JSON 兼容对象。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


SCHEMA_VERSION = "apriltag.release.result.v1"


def _clean(value: Any) -> Any:
    """把 numpy 数组和 numpy 标量转换成 JSON 可序列化的 Python 对象。"""
    if value is None:
        return None
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


@dataclass
class PoseResult:
    """单个标签的 PnP 位姿结果。

    depth_m 是 tvec[2]，代表相机光轴方向的前向深度；小车控制通常优先使用它。
    distance_m 是 ||tvec||，代表相机到标签中心的欧几里得距离。
    """

    ok: bool
    distance_m: Optional[float]
    depth_m: Optional[float]
    tvec: Optional[List[float]]
    rvec: Optional[List[float]]
    reprojection_error_px: Optional[float]
    pnp_flag: str
    distance_corrected_m: Optional[float] = None
    depth_corrected_m: Optional[float] = None
    candidates: Optional[int] = None
    held: bool = False
    jump_rot_deg: Optional[float] = None
    jump_trans_m: Optional[float] = None
    error: Optional[str] = None

    @property
    def effective_distance_m(self) -> Optional[float]:
        """Distance after optional correction, else the raw distance.

        Uses explicit ``is not None`` checks so a corrected value of 0.0
        is not mistaken for "missing".
        """
        if self.distance_corrected_m is not None:
            return self.distance_corrected_m
        return self.distance_m

    @property
    def effective_depth_m(self) -> Optional[float]:
        """Depth after optional correction, else the raw depth."""
        if self.depth_corrected_m is not None:
            return self.depth_corrected_m
        return self.depth_m

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "distance_m": self.distance_m,
            "depth_m": self.depth_m,
            "distance_corrected_m": self.distance_corrected_m,
            "depth_corrected_m": self.depth_corrected_m,
            "tvec": _clean(self.tvec),
            "rvec": _clean(self.rvec),
            "reprojection_error_px": self.reprojection_error_px,
            "pnp_flag": self.pnp_flag,
            "candidates": self.candidates,
            "held": self.held,
            "jump_rot_deg": self.jump_rot_deg,
            "jump_trans_m": self.jump_trans_m,
            "error": self.error,
        }


@dataclass
class TagResult:
    """单个 AprilTag 的检测和位姿结果。"""

    tag_id: int
    corners: np.ndarray  # (4, 2) float64，TL/TR/BR/BL 顺序，原图坐标
    center_px: np.ndarray  # (2,) float64
    bbox: Tuple[float, float, float, float]  # (x, y, w, h)
    area_px2: float
    avg_edge_px: float
    roi: Optional[Tuple[int, int, int, int]]  # 本帧检测使用的 ROI
    pose: PoseResult

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tag_id": int(self.tag_id),
            "corners": _clean(self.corners),
            "center_px": _clean(self.center_px),
            "bbox": _clean(self.bbox),
            "area_px2": self.area_px2,
            "avg_edge_px": self.avg_edge_px,
            "roi": _clean(self.roi),
            "pose": self.pose.to_dict(),
        }


@dataclass
class FrameResult:
    """单帧图像的完整检测结果。

    camera 键集合（三条返回路径一致）：
        K, dist_coeffs_used_for_pose, undistorted,
        reference_width, reference_height, scale_x, scale_y

    metadata 键集合（三条返回路径一致）：
        camera_name, tag_family, tag_size_m, target_ids, preprocess,
        corner_refine, roi, roi_source,
        selection {sort_by, max_tags},
        distance_correction {enabled, slope, intercept_m, apply_to},
        dynamic_roi {enabled, expand, miss_fallback, full_scan_interval,
                     frame_index, miss_count, next_roi},
        timing_ms {prepare, detect, pnp, total}

    roi_source 取值：full / argument / full_scan / dynamic / config。
    无效输入帧（invalid_frame）只返回最小 metadata：timing_ms {total}。
    """

    detected: bool
    tags: List[TagResult]
    image_width: int
    image_height: int
    timestamp: Optional[float] = None
    camera: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp": self.timestamp,
            "image": {
                "width": self.image_width,
                "height": self.image_height,
            },
            "detected": bool(self.detected),
            "tags": [tag.to_dict() for tag in self.tags],
            "camera": _clean(self.camera),
            "metadata": _clean(self.metadata),
            "error": self.error,
        }
