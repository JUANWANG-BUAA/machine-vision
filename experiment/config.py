"""
配置管理模块
============
支持从JSON配置文件加载参数，提供默认值和类型转换。

用法:
    from experiment.config import get_config

    cfg = get_config()  # 加载默认配置
    K = get_camera().K  # 获取相机内参矩阵
"""

import json
import os
import numpy as np

from vision.detector import TAG_FAMILIES, resolve_family

# 默认配置文件路径
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "pipeline_config.json")


def _normalize_family_name(name):
    """Accept both vision short names ('tag36h11') and DICT_* constant names."""
    if not isinstance(name, str):
        return name
    key = name.upper()
    if key.startswith("DICT_"):
        key = key[len("DICT_"):]
        if key.startswith("APRILTAG_"):
            key = "TAG" + key[len("APRILTAG_"):]
        return key.lower()
    return name

# 全局配置缓存
_config_cache = None


class CameraConfig:
    """相机配置"""

    def __init__(self, fx=1600.0, fy=1600.0, cx=960.0, cy=540.0,
                 image_width=1920, image_height=1080):
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.image_width = int(image_width)
        self.image_height = int(image_height)

    @property
    def K(self):
        """相机内参矩阵 3x3"""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1.0]
        ], dtype=np.float64)

    @property
    def image_size(self):
        """图像尺寸 (width, height)"""
        return (self.image_width, self.image_height)


class TagConfig:
    """标签配置"""

    # 支持的标签族（引用 vision.detector 的统一定义，键为小写短名如 "tag36h11"）
    TAG_FAMILIES = TAG_FAMILIES

    def __init__(self, size=0.1, family="DICT_APRILTAG_36h11", tag_id=0):
        self.size = float(size)
        self.family_name = family
        self.tag_id = int(tag_id)

    @property
    def family(self):
        """标签族的OpenCV常量"""
        return resolve_family(_normalize_family_name(self.family_name))


class DetectionConfig:
    """检测配置"""

    def __init__(self, type="aruco", preprocess="bilateral", refine_corners=False,
                 max_refine_iterations=3, refine_threshold=0.5):
        self.type = type
        self.preprocess = preprocess
        self.refine_corners = bool(refine_corners)
        self.max_refine_iterations = int(max_refine_iterations)
        self.refine_threshold = float(refine_threshold)


class AlgorithmConfig:
    """算法配置"""

    def __init__(self, algorithms=None):
        self.algorithms = algorithms or {
            "pixel_ratio": {"enabled": True},
            "pnp": {"enabled": True, "flags": "ITERATIVE"}
        }

    def get_enabled(self):
        """获取启用的算法列表"""
        return [name for name, cfg in self.algorithms.items()
                if cfg.get("enabled", True)]


class DegradationConfig:
    """退化管线配置"""

    def __init__(self, enabled=True, lens_distortion=None, defocus_blur=None,
                 sensor_noise=None, brightness_jitter=None, jpeg_compression=None):
        self.enabled = bool(enabled)
        self.lens_distortion = lens_distortion or {"enabled": True}
        self.defocus_blur = defocus_blur or {"enabled": True}
        self.sensor_noise = sensor_noise or {"enabled": True}
        self.brightness_jitter = brightness_jitter or {"enabled": True}
        self.jpeg_compression = jpeg_compression or {"enabled": True}

    def to_degrade_kwargs(self):
        """转换为degrade()函数的参数"""
        if not self.enabled:
            return None

        return {
            "lens_distortion": self.lens_distortion.get("enabled", True),
            "defocus_blur": self.defocus_blur.get("enabled", True),
            "sensor_noise": self.sensor_noise.get("enabled", True),
            "brightness_jitter": self.brightness_jitter.get("enabled", True),
            "jpeg_compression": self.jpeg_compression.get("enabled", True)
        }

    def get_params(self, stage):
        """获取特定退化阶段的参数"""
        stage_config = getattr(self, stage, {})
        return {k: v for k, v in stage_config.items() if k != "enabled"}


class SimulatorConfig:
    """仿真器配置"""

    def __init__(self, validity=None, background_color=None, random_seed=42):
        self.validity = validity or {
            "front_facing_threshold_deg": 70,
            "min_edge_px": 20,
            "min_depth": 0.01
        }
        self.background_color = tuple(background_color or [128, 128, 128])
        self.random_seed = int(random_seed)

    @property
    def front_facing_threshold(self):
        """正面朝向阈值（弧度）"""
        import math
        return math.radians(self.validity["front_facing_threshold_deg"])

    @property
    def min_edge_px(self):
        return self.validity["min_edge_px"]

    @property
    def min_depth(self):
        return self.validity["min_depth"]


class DatasetConfig:
    """数据集配置"""

    def __init__(self, output_dir="data/dataset", sweeps=None):
        self.output_dir = output_dir
        self.sweeps = sweeps or []


class PipelineConfig:
    """管线配置"""

    def __init__(self, input_dir="data/dataset", output_dir="data/results"):
        self.input_dir = input_dir
        self.output_dir = output_dir


class Config:
    """统一配置类"""

    def __init__(self, config_path=None):
        self.config_path = config_path or DEFAULT_CONFIG_PATH
        self._raw = {}
        self._load()

    def _load(self):
        """加载配置文件"""
        if os.path.exists(self.config_path):
            with open(self.config_path, "r", encoding="utf-8") as f:
                self._raw = json.load(f)
        else:
            print(f"[Config] 配置文件不存在: {self.config_path}, 使用默认值")
            self._raw = {}

    def reload(self, config_path=None):
        """重新加载配置"""
        if config_path:
            self.config_path = config_path
        self._load()

    @property
    def camera(self):
        return CameraConfig(**self._raw.get("camera", {}))

    @property
    def tag(self):
        return TagConfig(**self._raw.get("tag", {}))

    @property
    def detection(self):
        return DetectionConfig(**self._raw.get("detection", {}))

    @property
    def algorithms(self):
        return AlgorithmConfig(self._raw.get("algorithms", {}))

    @property
    def degradation(self):
        return DegradationConfig(**self._raw.get("degradation", {}))

    @property
    def simulator(self):
        return SimulatorConfig(**self._raw.get("simulator", {}))

    @property
    def dataset(self):
        return DatasetConfig(**self._raw.get("dataset", {}))

    @property
    def pipeline(self):
        return PipelineConfig(**self._raw.get("pipeline", {}))

    @property
    def camera_profile(self):
        """真实相机标定文件路径，None 表示使用配置内嵌的内参（仿真模式）"""
        val = self._raw.get("camera_profile")
        return val if val else None

    def save(self, config_path=None):
        """保存配置到文件"""
        path = config_path or self.config_path
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._raw, f, indent=2, ensure_ascii=False)

    def override(self, section, key, value):
        """Set a single config value, creating the section if missing.

        Public replacement for direct ``config._raw[section][key]`` writes.
        """
        self._raw.setdefault(section, {})[key] = value


# ── 便捷函数 ──────────────────────────────────────────────

def get_config(config_path=None):
    """获取全局配置对象"""
    global _config_cache
    if _config_cache is None or config_path is not None:
        _config_cache = Config(config_path)
    return _config_cache
