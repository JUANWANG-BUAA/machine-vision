"""
模拟真实相机成像退化
====================
在合成图像上叠加传感器噪声、镜头畸变、离焦模糊、亮度抖动、JPEG 压缩伪影。
用法: 作为 dataset_gen.py 的后处理步骤调用。

退化链路 (按成像顺序):
  镜头畸变 → 离焦模糊 → 传感器噪声 → 亮度抖动 → JPEG 压缩

支持从配置文件加载参数。
"""

import cv2
import numpy as np
from config import get_config


def apply_lens_distortion(img, K, config=None, rng=None):
    """
    径向 + 切向畸变 (桶形畸变为主, 模拟广角/普通镜头)
    k1 < 0 → 桶形畸变, 数值越大畸变越明显

    实现方式：对随机采样到的畸变系数取反，再用 cv2.undistort（去畸变函数）
    反向施加畸变。这是近似而非精确逆变换：
    - 小畸变 (|k1| < 0.2) 时误差 < 1 px
    - 大畸变或极端切向参数时精度下降
    - 如需精确畸变仿真，可改用 cv2.initUndistortRectifyMap + remap 的精确反向映射

    Args:
        img: 输入图像
        K: 相机内参矩阵
        config: 退化配置（可选）
        rng: numpy.random.RandomState（可选，用于可复现随机数）
    """
    if config is None:
        config = get_config()
    if rng is None:
        rng = np.random

    params = config.degradation.get_params("lens_distortion")
    k1_range = params.get("k1_range", [-0.15, -0.05])
    k2_range = params.get("k2_range", [0.01, 0.06])
    p1_range = params.get("p1_range", [-0.005, 0.005])
    p2_range = params.get("p2_range", [-0.005, 0.005])

    k1 = rng.uniform(*k1_range)
    k2 = rng.uniform(*k2_range)
    p1 = rng.uniform(*p1_range)
    p2 = rng.uniform(*p2_range)

    # cv2.undistort 设计用于去除畸变，对干净图像取反系数才能产生正确的桶形畸变
    dist_coeffs = np.array([-k1, -k2, -p1, -p2, 0.0], dtype=np.float64)
    h, w = img.shape[:2]
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist_coeffs, (w, h), 1, (w, h))
    undistorted = cv2.undistort(img, K, dist_coeffs, None, new_K)

    # 裁剪回原始尺寸
    x, y, rw, rh = roi
    if rw > 0 and rh > 0:
        result = undistorted[y:y+rh, x:x+rw]
        if result.shape[0] != h or result.shape[1] != w:
            result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        result = cv2.resize(undistorted, (w, h), interpolation=cv2.INTER_LINEAR)
    return result


def apply_defocus_blur(img, config=None, rng=None):
    """
    离焦模糊 — 模拟未完美对焦

    Args:
        img: 输入图像
        config: 退化配置（可选）
        rng: numpy.random.RandomState（可选）
    """
    if config is None:
        config = get_config()
    if rng is None:
        rng = np.random

    params = config.degradation.get_params("defocus_blur")
    kernel_range = params.get("kernel_range", [0, 4])

    k = rng.randint(kernel_range[0], kernel_range[1] + 1)
    if k <= 0:
        return img
    ksize = 2 * k + 1
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def apply_sensor_noise(img, config=None, rng=None):
    """
    高斯传感器噪声 (读噪声 + 散粒噪声近似)

    Args:
        img: 输入图像
        config: 退化配置（可选）
        rng: numpy.random.RandomState（可选）
    """
    if config is None:
        config = get_config()
    if rng is None:
        rng = np.random

    params = config.degradation.get_params("sensor_noise")
    sigma_range = params.get("sigma_range", [0, 8])

    sigma = rng.uniform(*sigma_range)
    if sigma < 0.5:
        return img
    noise = rng.randn(*img.shape).astype(np.float32) * sigma
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def apply_brightness_jitter(img, config=None, rng=None):
    """
    亮度 + 对比度抖动 — 模拟曝光变化和自动增益

    Args:
        img: 输入图像
        config: 退化配置（可选）
        rng: numpy.random.RandomState（可选）
    """
    if config is None:
        config = get_config()
    if rng is None:
        rng = np.random

    params = config.degradation.get_params("brightness_jitter")
    delta_range = params.get("delta_range", [-20, 20])
    contrast_range = params.get("contrast_range", [0.9, 1.1])

    delta = rng.uniform(*delta_range)
    alpha = rng.uniform(*contrast_range)
    img_f = img.astype(np.float32) * alpha + delta
    return np.clip(img_f, 0, 255).astype(np.uint8)


def apply_jpeg_compression(img, config=None, rng=None):
    """
    JPEG 压缩伪影 — 模拟相机内部编码

    Args:
        img: 输入图像
        config: 退化配置（可选）
        rng: numpy.random.RandomState（可选）
    """
    if config is None:
        config = get_config()
    if rng is None:
        rng = np.random

    params = config.degradation.get_params("jpeg_compression")
    quality_range = params.get("quality_range", [60, 95])

    q = rng.randint(quality_range[0], quality_range[1] + 1)
    encode_param = [cv2.IMWRITE_JPEG_QUALITY, q]
    retval, encoded = cv2.imencode('.jpg', img, encode_param)
    if not retval:
        return img
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def degrade(img, K, config=None, rng=None, **kwargs):
    """
    完整成像退化管线

    Args:
        img: 合成图像 (BGR, uint8)
        K:   相机内参矩阵 (用于畸变)
        config: 配置对象（可选）
        rng:   numpy.random.RandomState（可选，用于可复现退化）
        **kwargs: 覆盖配置的参数 (lens_distortion=True/False, ...)

    Returns:
        degraded image
    """
    if config is None:
        config = get_config()

    # 获取退化开关
    degrade_cfg = config.degradation.to_degrade_kwargs()
    if degrade_cfg is None:
        return img

    # 命令行参数覆盖配置
    degrade_cfg.update(kwargs)

    if rng is None:
        rng = np.random

    out = img.copy()
    if degrade_cfg.get("lens_distortion", True):
        out = apply_lens_distortion(out, K, config, rng=rng)
    if degrade_cfg.get("defocus_blur", True):
        out = apply_defocus_blur(out, config, rng=rng)
    if degrade_cfg.get("sensor_noise", True):
        out = apply_sensor_noise(out, config, rng=rng)
    if degrade_cfg.get("brightness_jitter", True):
        out = apply_brightness_jitter(out, config, rng=rng)
    if degrade_cfg.get("jpeg_compression", True):
        out = apply_jpeg_compression(out, config, rng=rng)
    return out
