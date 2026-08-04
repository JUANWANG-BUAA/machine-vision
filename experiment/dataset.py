"""
数据集生成器
============
从统一配置文件读取扫描参数，生成带退化的 AprilTag 数据集。

用法:
  python -m experiment.dataset
  python -m experiment.dataset --config my_config.json
  python -m experiment.dataset --no-degrade
"""

import os
import json
import argparse
import numpy as np
import cv2
from sim.simulator import simulate, make_tag_image
from sim.noise import degrade
from experiment.config import get_config


def _save(img, annot, name, out_dir):
    """保存图像和标注"""
    cv2.imwrite(os.path.join(out_dir, name + ".png"), img)
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(annot, f, indent=2)
    return name


def _emit_sample(name, pose, tag_img, out_dir, config):
    """Run simulate -> degrade -> save for one 6DOF pose.

    Args:
        name: sample name (without extension)
        pose: (x, y, z, yaw, pitch, roll)
        tag_img: pre-generated tag image
        out_dir: output directory
        config: Config object

    Returns:
        sample name, or None if the pose is invalid.
    """
    img, annot = simulate(*pose,
                          tag_size=config.tag.size, tag_img=tag_img,
                          K=config.camera.K,
                          image_size=config.camera.image_size,
                          config=config)
    if img is None:
        return None
    img = degrade(img, config.camera.K, config)
    return _save(img, annot, name, out_dir)


# ── 扫描位姿迭代器 ─────────────────────────────────────

# Pose tuple axis order: (x, y, z, yaw, pitch, roll)
_POSE_AXES = ("x", "y", "z", "yaw", "pitch", "roll")


def _iter_axis_sweep(axis, value_range, step, name_fmt, **fixed):
    """Yield (name, pose) for a single-axis linear sweep.

    ``name_fmt`` is a str.format template; available fields: ``v`` (the
    swept value) plus every axis name (x/y/z/yaw/pitch/roll).
    """
    pose = {ax: float(fixed.get(ax, 0.0)) for ax in _POSE_AXES}
    for v in np.arange(value_range[0], value_range[1] + 1e-6, step):
        pose[axis] = v
        yield name_fmt.format(v=v, **pose), tuple(pose[ax] for ax in _POSE_AXES)


def _iter_face_approach(z_range=(0.2, 1.5), z_step=0.1):
    """正面接近扫描"""
    return _iter_axis_sweep("z", z_range, z_step, "face_z{v:.2f}")


def _iter_horizontal(x_range=(-1.0, 1.0), x_step=0.1, z=0.6):
    """水平偏移扫描"""
    return _iter_axis_sweep("x", x_range, x_step, "sweep_x{v:.2f}_z{z:.1f}", z=z)


def _iter_yaw(yaw_range=(-60, 60), yaw_step=5, z=0.6):
    """偏航角扫描"""
    return _iter_axis_sweep("yaw", yaw_range, yaw_step, "yaw{v:.0f}_z{z:.1f}", z=z)


def _iter_pitch(pitch_range=(-40, 40), pitch_step=5, z=0.6):
    """俯仰角扫描"""
    return _iter_axis_sweep("pitch", pitch_range, pitch_step,
                            "pitch{v:.0f}_z{z:.1f}", z=z)


def _iter_random(n=200, seed=42, x=None, y=None, z=None,
                 yaw=None, pitch=None, roll=None):
    """随机6DOF采样"""
    x = [-0.5, 0.5] if x is None else x
    y = [-0.3, 0.3] if y is None else y
    z = [0.3, 1.5] if z is None else z
    yaw = [-30, 30] if yaw is None else yaw
    pitch = [-20, 20] if pitch is None else pitch
    roll = [-10, 10] if roll is None else roll

    np.random.seed(seed)
    for i in range(n):
        pose = (np.random.uniform(*x),
                np.random.uniform(*y),
                np.random.uniform(*z),
                np.random.uniform(*yaw),
                np.random.uniform(*pitch),
                np.random.uniform(*roll))
        yield f"rand_{i:04d}", pose


# ── 扫描分发 ───────────────────────────────────────────

SWEEP_DISPATCH = {
    "face_approach": _iter_face_approach,
    "horizontal": _iter_horizontal,
    "yaw": _iter_yaw,
    "pitch": _iter_pitch,
    "random": _iter_random,
}


def _run_sweep(tag_img, out_dir, config, sweep_iter):
    """Emit every (name, pose) yielded by a sweep iterator."""
    samples = []
    for name, pose in sweep_iter:
        saved = _emit_sample(name, pose, tag_img, out_dir, config)
        if saved is not None:
            samples.append(saved)
    return samples


def generate(config=None, config_path=None):
    """从配置生成数据集

    Args:
        config: 配置对象（优先）
        config_path: 配置文件路径（config为None时使用）
    """
    if config is None:
        config = get_config(config_path)

    out_dir = config.dataset.output_dir
    os.makedirs(out_dir, exist_ok=True)

    # 设置随机种子以确保可复现
    np.random.seed(config.simulator.random_seed)

    tag_img = make_tag_image(config.tag.tag_id, family=config.tag.family)

    # 退化配置
    degrade_enabled = config.degradation.enabled
    degrade_str = "ON" if degrade_enabled else "OFF"

    print("=" * 60)
    print("  Dataset Generation")
    print(f"  Output  : {out_dir}")
    print(f"  Degrade : {degrade_str}")
    print(f"  Tag     : {config.tag.family_name}, size={config.tag.size}m")
    print(f"  Camera  : fx={config.camera.fx}, fy={config.camera.fy}")
    print("=" * 60)

    all_samples = []
    for sweep in config.dataset.sweeps:
        stype = sweep.get("type")
        if stype not in SWEEP_DISPATCH:
            print(f"  [WARN] Unknown sweep type: {stype}, skipping")
            continue

        fn = SWEEP_DISPATCH[stype]
        # 提取该扫描类型的参数 (去掉 type 字段)
        kwargs = {k: v for k, v in sweep.items() if k != "type"}

        print(f"\n  Generating {stype}...")
        samples = _run_sweep(tag_img, out_dir, config, fn(**kwargs))
        print(f"    -> {len(samples)} samples")
        all_samples.extend(samples)

    print(f"\n  Total valid samples: {len(all_samples)}")
    with open(os.path.join(out_dir, "sample_list.json"), "w") as f:
        json.dump(all_samples, f, indent=2)
    print(f"  Saved: {os.path.join(out_dir, 'sample_list.json')}")
    return all_samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AprilTag 数据集生成器")
    parser.add_argument("--config", default=None,
                        help="配置文件路径 (默认: pipeline_config.json)")
    parser.add_argument("--no-degrade", action="store_true",
                        help="禁用所有退化效果")
    parser.add_argument("--output-dir", default=None,
                        help="输出目录 (覆盖配置文件)")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子 (覆盖配置文件)")
    args = parser.parse_args()

    config = get_config(args.config)

    # 命令行参数覆盖
    if args.no_degrade:
        config.override("degradation", "enabled", False)
    if args.output_dir:
        config.override("dataset", "output_dir", args.output_dir)
    if args.seed is not None:
        config.override("simulator", "random_seed", args.seed)

    generate(config)
