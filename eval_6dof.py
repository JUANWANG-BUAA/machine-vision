"""
评估真实照片的 6DOF 位姿估计结果 (PnP)
输出每张图的 tvec 和欧拉角，以 AprilTag 中心为原点
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys

import cv2
import numpy as np
from camera_profile import CameraProfile
from config import get_config
from detect_and_measure import process_image


def rvec_info(rvec):
    """从 rvec 提取旋转角度(°)和轴方向，以及俯仰/偏航/滚转偏差（相对于正面朝向）。

    正面朝向：R ≈ R_flip = diag(1, -1, -1)
    输出 deviation_roll/pitch/yaw：相对于正面朝向的额外旋转（正偏差含义同 simulator）。
    """
    r = np.array(rvec, dtype=np.float64).reshape(3)
    angle_deg = float(np.degrees(np.linalg.norm(r)))
    if np.linalg.norm(r) < 1e-12:
        axis = np.array([1.0, 0.0, 0.0])
    else:
        axis = r / np.linalg.norm(r)

    R, _ = cv2.Rodrigues(r.reshape(3, 1))
    R_flip = np.array(np.diag([1, -1, -1]), dtype=np.float64)
    # R_diff = the extra rotation beyond front-facing
    # R = R_diff @ R_flip  →  R_diff = R @ R_flip⁻¹ = R @ R_flip
    R_diff = R @ R_flip

    # Decompose R_diff as ZYX Euler (yaw around Y, pitch around X, roll around Z)
    if R_diff[2, 0] < 1.0:
        if R_diff[2, 0] > -1.0:
            pitch = np.arcsin(-R_diff[2, 0])
            yaw = np.arctan2(R_diff[1, 0], R_diff[0, 0])
            roll = np.arctan2(R_diff[2, 1], R_diff[2, 2])
        else:
            pitch = np.pi / 2
            yaw = np.arctan2(-R_diff[1, 2], R_diff[1, 1])
            roll = 0
    else:
        pitch = -np.pi / 2
        yaw = np.arctan2(-R_diff[1, 2], R_diff[1, 1])
        roll = 0

    return angle_deg, axis, float(np.degrees(roll)), float(np.degrees(pitch)), float(np.degrees(yaw))


def main():
    parser = argparse.ArgumentParser(description="Evaluate 6DOF pose estimation")
    parser.add_argument("--images", nargs="+", default=["data/real_distance/*.jpg"])
    parser.add_argument("--profile", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default="data/results/real_distance/pose_6dof.json")
    args = parser.parse_args()

    config = get_config(args.config)
    config._raw["camera_profile"] = args.profile

    image_exts = (".jpg", ".jpeg", ".png", ".bmp")
    paths = []
    for pattern in args.images:
        for p in glob.glob(pattern):
            if os.path.splitext(p)[1].lower() in image_exts:
                paths.append(p)
    paths = sorted(set(os.path.normpath(p) for p in paths))

    rows = []
    print(f"{'image':<24s} {'true_m':>6s} {'PnP_m':>7s} {'tx':>8s} {'ty':>8s} {'tz':>8s}  {'roll':>6s} {'pitch':>6s} {'yaw':>6s}")
    print("-" * 86)

    for path in paths:
        name = os.path.basename(path)
        # parse true distance from filename
        import re
        m = re.search(r"d(\d+(?:\.\d+)?)(m|cm|mm)?", name, re.IGNORECASE)
        true_m = None
        if m:
            val = float(m.group(1))
            unit = (m.group(2) or "").lower()
            if unit == "cm":
                true_m = val / 100.0
            elif unit == "mm":
                true_m = val / 1000.0
            else:
                true_m = val if "." in m.group(1) else val / 100.0

        result = process_image(path, config=config, verbose=False)
        if not result or not result.get("detected"):
            print(f"{name:<24s}  {'--':>6s}  no detection")
            rows.append({"image": name, "detected": False})
            continue

        dist_pnp = result.get("distance_pnp")
        rvec = result.get("rvec_pnp")
        tvec = result.get("tvec_pnp")

        if dist_pnp is None or rvec is None or tvec is None:
            print(f"{name:<24s} {true_m or 0:>6.3f}  PnP failed")
            continue

        tx, ty, tz = tvec
        rot_deg, rot_axis, droll, dpitch, dyaw = rvec_info(rvec)
        true_s = f"{true_m:.3f}" if true_m is not None else "  N/A"
        print(f"{name:<24s} {true_s:>6s} {dist_pnp:>7.4f} {tx:>8.3f} {ty:>8.3f} {tz:>8.3f}"
              f"  roll={droll:>6.1f}  pitch={dpitch:>6.1f}  yaw={dyaw:>6.1f}")

        rows.append({
            "image": name,
            "true_distance_m": true_m,
            "pnp_distance_m": dist_pnp,
            "tvec_m": {"tx": tx, "ty": ty, "tz": tz},
            "rotation_deg": rot_deg,
            "rotation_axis": rot_axis.tolist(),
            "deviation_from_front_deg": {"roll": droll, "pitch": dpitch, "yaw": dyaw},
            "detected": True,
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved: {args.out}")

    # ── Linear regression ────────────────────────────────
    valid = [r for r in rows if r.get("detected") and r.get("true_distance_m") is not None
             and r["true_distance_m"] > 0 and r["pnp_distance_m"] is not None]
    if len(valid) >= 2:
        xs = [r["true_distance_m"] for r in valid]
        ys = [r["pnp_distance_m"] for r in valid]
        xm = statistics.mean(xs)
        ym = statistics.mean(ys)
        denom = sum((x - xm) ** 2 for x in xs)
        if denom > 1e-12:
            slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / denom
            intercept = ym - slope * xm
            residuals = [y - (slope * x + intercept) for x, y in zip(xs, ys)]
            rmse = math.sqrt(statistics.mean([r * r for r in residuals]))
            ss_tot = sum((y - ym) ** 2 for y in ys)
            ss_res = sum(r * r for r in residuals)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

            print(f"\nLinear fit: PnP_distance = slope * true + intercept")
            print(f"  slope     = {slope:.4f}")
            print(f"  intercept = {intercept:.4f} m")
            print(f"  RMSE      = {rmse:.4f} m")
            print(f"  R2        = {r2:.4f}")
            print(f"  n         = {len(valid)}")

            # Save fit to CSV
            fit_path = os.path.join(os.path.dirname(args.out), "linear_fit_6dof.csv")
            with open(fit_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["method", "n", "slope", "intercept_m", "rmse_m", "r2"])
                w.writerow(["pnp", len(valid), f"{slope:.4f}", f"{intercept:.4f}", f"{rmse:.4f}", f"{r2:.4f}"])
            print(f"  Saved: {fit_path}")
    else:
        print("\n  Not enough valid data for linear fit")


if __name__ == "__main__":
    main()
