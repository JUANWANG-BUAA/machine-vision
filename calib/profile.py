"""
Camera profile — 相机的内参 + 畸变系数的独立描述文件。

不依赖 OpenCV，可被 calib.calibrate 写入、被 release/experiment 检测流程读取。
不依赖 pipeline_config.json。
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CameraProfile:
    name: str
    image_width: int
    image_height: int
    K: np.ndarray             # 3x3 内参矩阵
    dist_coeffs: list = field(default_factory=list)   # [k1, k2, p1, p2, k3, ...]
    reprojection_error_px: float = 0.0
    calibration_target: Optional[dict] = None

    def __post_init__(self):
        if not isinstance(self.K, np.ndarray):
            self.K = np.array(self.K, dtype=np.float64)
        if self.K.shape != (3, 3):
            raise ValueError(f"K 应为 3x3 矩阵，当前 shape={self.K.shape}")

    def get_scaled_K(self, target_width: int, target_height: int) -> np.ndarray:
        """按目标分辨率缩放 K。

        标定在原生分辨率（如 4032×3024）下进行，
        但实际图像可能被缩放到 1920×1080，此时 K 必须按比例缩放。
        """
        sx = target_width / self.image_width
        sy = target_height / self.image_height
        K_scaled = self.K.copy()
        K_scaled[0, 0] *= sx   # fx
        K_scaled[0, 2] *= sx   # cx
        K_scaled[1, 1] *= sy   # fy
        K_scaled[1, 2] *= sy   # cy
        return K_scaled

    def to_dict(self) -> dict:
        """序列化为 JSON 兼容 dict"""
        d = {
            "name": self.name,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "K": self.K.tolist(),
            "dist_coeffs": list(self.dist_coeffs),
            "reprojection_error_px": self.reprojection_error_px,
        }
        if self.calibration_target is not None:
            d["calibration_target"] = self.calibration_target
        return d

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def load(path: str) -> "CameraProfile":
        """Load a profile from JSON.

        Raises:
            FileNotFoundError: profile file does not exist.
            ValueError: profile file is not valid JSON.
        """
        import os
        if not os.path.isfile(path):
            raise FileNotFoundError(f"[ERROR] Camera profile not found: {path}")
        try:
            with open(path, "r") as f:
                d = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"[ERROR] Invalid JSON in camera profile: {path}\n  {e}"
            ) from e
        d["K"] = np.array(d["K"], dtype=np.float64)
        return CameraProfile(**d)

    def __repr__(self):
        return (
            f"CameraProfile('{self.name}', "
            f"{self.image_width}x{self.image_height}, "
            f"fx={self.K[0,0]:.1f}, fy={self.K[1,1]:.1f}, "
            f"cx={self.K[0,2]:.1f}, cy={self.K[1,2]:.1f}, "
            f"dist_coeffs={list(self.dist_coeffs)}, "
            f"reproj_err={self.reprojection_error_px:.3f}px)"
        )
