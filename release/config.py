"""release 包的配置加载模块。

这里不依赖主项目的 pipeline_config.json。外部系统只需要提供一个
release/default_config.json 同结构的配置文件，就可以独立使用 SDK。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "default_config.json")


# OpenCV ArUco/AprilTag 字典名到常量的映射。
# 配置文件里写字符串，代码里统一转换成 OpenCV 需要的整数常量。
TAG_FAMILIES = {
    "DICT_APRILTAG_16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "DICT_APRILTAG_25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "DICT_APRILTAG_36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36h11,
    "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
    "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
    "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
    "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,
    "DICT_7X7_50": cv2.aruco.DICT_7X7_50,
    "DICT_7X7_100": cv2.aruco.DICT_7X7_100,
    "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
    "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
}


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
        if self.family not in TAG_FAMILIES:
            raise ValueError(
                f"Unsupported tag family: {self.family}. "
                f"Available: {sorted(TAG_FAMILIES)}"
            )
        return TAG_FAMILIES[self.family]


@dataclass(frozen=True)
class DetectionConfig:
    """检测参数。

    preprocess 控制检测前滤波方式；corner_refine 控制是否启用亚像素角点精化。
    """

    preprocess: str = "none"
    corner_refine: bool = True

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "DetectionConfig":
        return DetectionConfig(
            preprocess=str(data.get("preprocess", "none")),
            corner_refine=bool(data.get("corner_refine", True)),
        )


@dataclass(frozen=True)
class PoseConfig:
    """PnP 位姿估计配置。"""

    pnp_flag: str = "IPPE_SQUARE"

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "PoseConfig":
        return PoseConfig(pnp_flag=str(data.get("pnp_flag", "IPPE_SQUARE")))


@dataclass(frozen=True)
class VisionConfig:
    """release SDK 使用的完整配置对象。"""

    camera: CameraConfig
    tag: TagConfig
    detection: DetectionConfig
    pose: PoseConfig
    schema_version: str = "apriltag.release.config.v1"

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "VisionConfig":
        return VisionConfig(
            camera=CameraConfig.from_dict(data["camera"]),
            tag=TagConfig.from_dict(data["tag"]),
            detection=DetectionConfig.from_dict(data.get("detection", {})),
            pose=PoseConfig.from_dict(data.get("pose", {})),
            schema_version=str(data.get("schema_version", "apriltag.release.config.v1")),
        )


def load_config(path: Optional[str] = None) -> VisionConfig:
    """加载 release 配置。

    Args:
        path: 配置文件路径。为空时加载 release/default_config.json。
    """
    config_path = path or DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as f:
        return VisionConfig.from_dict(json.load(f))
