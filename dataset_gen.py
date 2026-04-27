"""
数据集生成器
============
从统一配置文件读取扫描参数，生成带退化的 AprilTag 数据集。

用法:
  python dataset_gen.py                                    # 使用默认 pipeline_config.json
  python dataset_gen.py --config my_config.json            # 使用自定义配置
  python dataset_gen.py --no-degrade                       # 禁用退化
"""

import os
import json
import argparse
import numpy as np
import cv2
from sim.simulator import simulate, make_tag_image
from sim.noise import degrade
from config import get_config


def _save(img, annot, name, out_dir):
    """保存图像和标注"""
    cv2.imwrite(os.path.join(out_dir, name + ".png"), img)
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(annot, f, indent=2)
    return name


# ── 扫描生成函数 ───────────────────────────────────────

def gen_face_approach(tag_img, out_dir, config, z_range=(0.2, 1.5),
                      z_step=0.1):
    """正面接近扫描"""
    tag_size = config.tag.size
    K = config.camera.K
    samples = []

    for z in np.arange(z_range[0], z_range[1] + 1e-6, z_step):
        img, annot = simulate(0, 0, z, 0, 0, 0,
                              tag_size=tag_size, tag_img=tag_img,
                              K=K, image_size=config.camera.image_size)
        if img is not None:
            img = degrade(img, K, config)
            samples.append(_save(img, annot, f"face_z{z:.2f}", out_dir))
    return samples


def gen_horizontal_sweep(tag_img, out_dir, config, x_range=(-1.0, 1.0),
                         x_step=0.1, z=0.6):
    """水平偏移扫描"""
    tag_size = config.tag.size
    K = config.camera.K
    samples = []

    for x in np.arange(x_range[0], x_range[1] + 1e-6, x_step):
        img, annot = simulate(x, 0, z, 0, 0, 0,
                              tag_size=tag_size, tag_img=tag_img,
                              K=K, image_size=config.camera.image_size)
        if img is not None:
            img = degrade(img, K, config)
            samples.append(_save(img, annot,
                                 f"sweep_x{x:.2f}_z{z:.1f}", out_dir))
    return samples


def gen_yaw_sweep(tag_img, out_dir, config, yaw_range=(-60, 60),
                  yaw_step=5, z=0.6):
    """偏航角扫描"""
    tag_size = config.tag.size
    K = config.camera.K
    samples = []

    for yaw in np.arange(yaw_range[0], yaw_range[1] + 1e-6, yaw_step):
        img, annot = simulate(0, 0, z, yaw, 0, 0,
                              tag_size=tag_size, tag_img=tag_img,
                              K=K, image_size=config.camera.image_size)
        if img is not None:
            img = degrade(img, K, config)
            samples.append(_save(img, annot, f"yaw{yaw:.0f}_z{z:.1f}", out_dir))
    return samples


def gen_pitch_sweep(tag_img, out_dir, config, pitch_range=(-40, 40),
                    pitch_step=5, z=0.6):
    """俯仰角扫描"""
    tag_size = config.tag.size
    K = config.camera.K
    samples = []

    for pitch in np.arange(pitch_range[0], pitch_range[1] + 1e-6, pitch_step):
        img, annot = simulate(0, 0, z, 0, pitch, 0,
                              tag_size=tag_size, tag_img=tag_img,
                              K=K, image_size=config.camera.image_size)
        if img is not None:
            img = degrade(img, K, config)
            samples.append(_save(img, annot,
                                 f"pitch{pitch:.0f}_z{z:.1f}", out_dir))
    return samples


def gen_random(tag_img, out_dir, config, n=200, seed=42,
               x=None, y=None, z=None,
               yaw=None, pitch=None, roll=None):
    """随机6DOF采样"""
    tag_size = config.tag.size
    K = config.camera.K

    x = [-0.5, 0.5] if x is None else x
    y = [-0.3, 0.3] if y is None else y
    z = [0.3, 1.5] if z is None else z
    yaw = [-30, 30] if yaw is None else yaw
    pitch = [-20, 20] if pitch is None else pitch
    roll = [-10, 10] if roll is None else roll

    np.random.seed(seed)
    samples = []

    for i in range(n):
        xi = np.random.uniform(*x)
        yi = np.random.uniform(*y)
        zi = np.random.uniform(*z)
        yaw_i = np.random.uniform(*yaw)
        pitch_i = np.random.uniform(*pitch)
        roll_i = np.random.uniform(*roll)

        img, annot = simulate(xi, yi, zi, yaw_i, pitch_i, roll_i,
                              tag_size=tag_size, tag_img=tag_img,
                              K=K, image_size=config.camera.image_size)
        if img is not None:
            img = degrade(img, K, config)
            samples.append(_save(img, annot, f"rand_{i:04d}", out_dir))
    return samples


# ── 扫描分发 ───────────────────────────────────────────

SWEEP_DISPATCH = {
    "face_approach": gen_face_approach,
    "horizontal": gen_horizontal_sweep,
    "yaw": gen_yaw_sweep,
    "pitch": gen_pitch_sweep,
    "random": gen_random,
}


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
        samples = fn(tag_img, out_dir, config, **kwargs)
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
        config.set_override("degradation.enabled", False)
    if args.output_dir:
        config.set_override("dataset.output_dir", args.output_dir)
    if args.seed is not None:
        config.set_override("simulator.random_seed", args.seed)

    generate(config)
