"""release 包的配置加载模块。

这里不依赖主项目的 pipeline_config.json。外部系统只需要提供一个
release/default_config.json 同结构的配置文件；视觉算法复用项目的 vision/。
"""

from __future__ import annotations

import json
import os
import warnings
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from vision.detector import TAG_FAMILIES as _VISION_TAG_FAMILIES


DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "default_config.json")

CONFIG_SCHEMA_VERSION = "apriltag.release.config.v1"


# Tag family 名到 OpenCV 常量的映射：以 vision.detector.TAG_FAMILIES（短名，
# 如 "tag36h11"）为准，再补充配置文件历史上使用的 "DICT_*" 原名。
TAG_FAMILIES = dict(_VISION_TAG_FAMILIES)
for _name in dir(cv2.aruco):
    if not _name.startswith("DICT_"):
        continue
    _const = getattr(cv2.aruco, _name)
    if isinstance(_const, int):
        TAG_FAMILIES.setdefault(_name, _const)
del _name, _const


def merge_dict(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """深合并两个 dict，返回新 dict（不修改入参）。updates 优先。"""
    result = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_dict(result[key], value)
        else:
            result[key] = value
    return result


@dataclass(frozen=True)
class CameraConfig:
    """相机配置。

    image_width/image_height 是标定时的参考分辨率。运行时如果视频帧分辨率
    不同，会通过 scaled_K() 按比例缩放内参矩阵。
    """

    name: str
    image_width: int
    image_height: int
    K: np.ndarray
    dist_coeffs: Optional[np.ndarray]
    undistort: bool = True
    undistort_alpha: float = 1.0

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "CameraConfig":
        dist = data.get("dist_coeffs")
        return CameraConfig(
            name=str(data.get("name", "camera")),
            image_width=int(data["image_width"]),
            image_height=int(data["image_height"]),
            K=np.asarray(data["K"], dtype=np.float64).reshape(3, 3),
            dist_coeffs=None if dist is None else np.asarray(dist, dtype=np.float64),
            undistort=bool(data.get("undistort", True)),
            undistort_alpha=float(data.get("undistort_alpha", 1.0)),
        )

    def scaled_K(self, width: int, height: int) -> np.ndarray:
        """把标定分辨率下的 K 缩放到当前输入帧分辨率。"""
        sx = float(width) / float(self.image_width)
        sy = float(height) / float(self.image_height)
        K = self.K.copy()
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        return K


@dataclass(frozen=True)
class TagConfig:
    """AprilTag 物理和检测目标配置。"""

    family: str
    size_m: float
    target_ids: Optional[List[int]]

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "TagConfig":
        target_ids = data.get("target_ids")
        if target_ids is not None:
            target_ids = [int(x) for x in target_ids]
        return TagConfig(
            family=str(data.get("family", "DICT_APRILTAG_36h11")),
            size_m=float(data.get("size_m", 0.1)),
            target_ids=target_ids,
        )

    @property
    def family_id(self) -> int:
        """返回 OpenCV 需要的 tag family 常量。"""
        if self.family in TAG_FAMILIES:
            return TAG_FAMILIES[self.family]
        key = self.family.lower()
        if key in TAG_FAMILIES:
            return TAG_FAMILIES[key]
        raise ValueError(
            f"Unsupported tag family: {self.family}. "
            f"Available: {sorted(TAG_FAMILIES)}"
        )


@dataclass(frozen=True)
class DetectionConfig:
    """检测参数。

    preprocess 控制检测前滤波方式；corner_refine 控制是否启用亚像素角点精化。
    """

    preprocess: str = "none"
    corner_refine: bool = True
    roi: Optional[List[int]] = None
    dynamic_roi_enabled: bool = False
    dynamic_roi_expand: float = 1.5
    dynamic_roi_miss_fallback: int = 3
    dynamic_roi_full_scan_interval: int = 10

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "DetectionConfig":
        roi = data.get("roi")
        if roi is not None:
            if len(roi) != 4:
                raise ValueError("detection.roi must be null or [x, y, w, h]")
            roi = [int(x) for x in roi]
        dynamic_roi = data.get("dynamic_roi", {})
        return DetectionConfig(
            preprocess=str(data.get("preprocess", "none")),
            corner_refine=bool(data.get("corner_refine", True)),
            roi=roi,
            dynamic_roi_enabled=bool(dynamic_roi.get("enabled", False)),
            dynamic_roi_expand=float(dynamic_roi.get("expand", 1.5)),
            dynamic_roi_miss_fallback=int(dynamic_roi.get("miss_fallback", 3)),
            dynamic_roi_full_scan_interval=int(dynamic_roi.get("full_scan_interval", 10)),
        )


@dataclass(frozen=True)
class SelectionConfig:
    """多目标输出策略。

    sort_by:
        none/detected: 保持检测器返回顺序
        tag_id: 按标签 ID 升序
        area: 按像素面积从大到小
        distance: 按 PnP 欧几里得距离从近到远
    max_tags 为 None 或 <=0 时表示不限制输出数量。
    """

    sort_by: str = "distance"
    max_tags: Optional[int] = None

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "SelectionConfig":
        max_tags = data.get("max_tags")
        if max_tags is not None:
            max_tags = int(max_tags)
        return SelectionConfig(
            sort_by=str(data.get("sort_by", "distance")),
            max_tags=max_tags,
        )


@dataclass(frozen=True)
class DistanceCorrectionConfig:
    """距离线性校正配置。

    公式为 corrected = (raw - intercept_m) / slope。默认关闭。
    apply_to 可选 distance/depth/both。
    """

    enabled: bool = False
    slope: float = 1.0
    intercept_m: float = 0.0
    apply_to: str = "distance"

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "DistanceCorrectionConfig":
        return DistanceCorrectionConfig(
            enabled=bool(data.get("enabled", False)),
            slope=float(data.get("slope", 1.0)),
            intercept_m=float(data.get("intercept_m", 0.0)),
            apply_to=str(data.get("apply_to", "distance")),
        )


@dataclass(frozen=True)
class PoseConfig:
    """PnP 位姿估计配置。"""

    pnp_flag: str = "IPPE_SQUARE"
    stable: bool = True
    smooth_alpha: float = 1.0
    max_rot_jump_deg: float = 45.0
    max_trans_jump_m: float = 0.20

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "PoseConfig":
        return PoseConfig(
            pnp_flag=str(data.get("pnp_flag", "IPPE_SQUARE")),
            stable=bool(data.get("stable", True)),
            smooth_alpha=float(data.get("smooth_alpha", 1.0)),
            max_rot_jump_deg=float(data.get("max_rot_jump_deg", 45.0)),
            max_trans_jump_m=float(data.get("max_trans_jump_m", 0.20)),
        )


@dataclass(frozen=True)
class VisionConfig:
    """release SDK 使用的完整配置对象。"""

    camera: CameraConfig
    tag: TagConfig
    detection: DetectionConfig
    selection: SelectionConfig
    pose: PoseConfig
    distance_correction: DistanceCorrectionConfig
    schema_version: str = "apriltag.release.config.v1"

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "VisionConfig":
        return VisionConfig(
            camera=CameraConfig.from_dict(data["camera"]),
            tag=TagConfig.from_dict(data["tag"]),
            detection=DetectionConfig.from_dict(data.get("detection", {})),
            selection=SelectionConfig.from_dict(data.get("selection", {})),
            pose=PoseConfig.from_dict(data.get("pose", {})),
            distance_correction=DistanceCorrectionConfig.from_dict(
                data.get("distance_correction", {})
            ),
            schema_version=str(data.get("schema_version", "apriltag.release.config.v1")),
        )


def load_config(path: Optional[str] = None,
                overrides: Optional[Dict[str, Any]] = None) -> VisionConfig:
    """加载 release 配置。

    Args:
        path: 配置文件路径。为空时加载 release/default_config.json。
        overrides: 可选的覆盖字典，在 from_dict 之前深合并到文件内容上。
    """
    config_path = path or DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if overrides:
        raw = merge_dict(raw, overrides)
    schema_version = raw.get("schema_version")
    if schema_version is not None and schema_version != CONFIG_SCHEMA_VERSION:
        warnings.warn(
            f"Config schema_version {schema_version!r} does not match "
            f"expected {CONFIG_SCHEMA_VERSION!r} ({config_path})",
            stacklevel=2,
        )
    return VisionConfig.from_dict(raw)
