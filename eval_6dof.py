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
import re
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
    R_diff = R @ R_flip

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


def parse_distance_from_name(path):
    """Parse true distance from filename."""
    name = os.path.basename(path)
    m = re.search(r"d(\d+(?:\.\d+)?)(m|cm|mm)?", name, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "cm":
        return val / 100.0
    if unit == "mm":
        return val / 1000.0
    return val if "." in m.group(1) else val / 100.0


def save_plots(rows, out_path):
    """Generate 6DOF evaluation plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [INFO] matplotlib not installed, skipping plots.")
        return

    valid = [r for r in rows if r.get("detected") and r.get("true_distance_m") is not None
             and r["pnp_distance_m"] is not None]
    if len(valid) < 2:
        return

    true_vals = [r["true_distance_m"] for r in valid]
    pnp_vals = [r["pnp_distance_m"] for r in valid]
    tx_vals = [r["tvec_m"]["tx"] for r in valid]
    ty_vals = [r["tvec_m"]["ty"] for r in valid]
    tz_vals = [r["tvec_m"]["tz"] for r in valid]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: PnP distance vs True distance
    ax = axes[0, 0]
    ax.scatter(true_vals, pnp_vals, c="#3498db", s=60, alpha=0.8, zorder=3)
    lims = [min(min(true_vals), min(pnp_vals)) * 0.9,
            max(max(true_vals), max(pnp_vals)) * 1.1]
    ax.plot(lims, lims, "k--", alpha=0.4, label="y=x")
    ax.set_xlabel("True distance (m)")
    ax.set_ylabel("PnP distance (m)")
    ax.set_title("PnP Distance vs True")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Translation vector components
    ax = axes[0, 1]
    ax.scatter(true_vals, tx_vals, c="#e74c3c", s=40, alpha=0.7, label="tx")
    ax.scatter(true_vals, ty_vals, c="#2ecc71", s=40, alpha=0.7, label="ty")
    ax.scatter(true_vals, tz_vals, c="#3498db", s=40, alpha=0.7, label="tz")
    ax.set_xlabel("True distance (m)")
    ax.set_ylabel("Translation (m)")
    ax.set_title("Translation Components vs Distance")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Deviation angles
    ax = axes[1, 0]
    rolls = [r["deviation_from_front_deg"]["roll"] for r in valid]
    pitches = [r["deviation_from_front_deg"]["pitch"] for r in valid]
    yaws = [r["deviation_from_front_deg"]["yaw"] for r in valid]
    ax.scatter(true_vals, rolls, c="#e74c3c", s=40, alpha=0.7, label="roll")
    ax.scatter(true_vals, pitches, c="#2ecc71", s=40, alpha=0.7, label="pitch")
    ax.scatter(true_vals, yaws, c="#3498db", s=40, alpha=0.7, label="yaw")
    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.set_xlabel("True distance (m)")
    ax.set_ylabel("Angle (deg)")
    ax.set_title("Deviation from Front-Facing")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Error distribution
    ax = axes[1, 1]
    errors = [(p - t) * 1000 for p, t in zip(pnp_vals, true_vals)]  # mm
    ax.hist(errors, bins=max(5, len(errors) // 3), color="#9b59b6", alpha=0.8, edgecolor="#8e44ad")
    ax.axvline(x=0, color="k", linewidth=0.5)
    mean_err = statistics.mean(errors)
    rmse = math.sqrt(statistics.mean([e**2 for e in errors]))
    ax.axvline(x=mean_err, color="#e74c3c", linewidth=1.5, linestyle="--", label=f"mean={mean_err:.1f}mm")
    ax.set_xlabel("Error (mm)")
    ax.set_ylabel("Count")
    ax.set_title(f"Error Distribution (RMSE={rmse:.1f}mm)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("6DOF Pose Evaluation", fontsize=14, fontweight="bold")
    plt.tight_layout()

    plot_path = os.path.splitext(out_path)[0] + "_plot.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {plot_path}")


def main():
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Evaluate 6DOF pose estimation")
    parser.add_argument("--images", nargs="+", default=["data/real_distance/*.jpg"])
    parser.add_argument("--profile", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default="data/results/real_distance/pose_6dof.json")
    parser.add_argument("--no-plot", action="store_true", help="Skip plot generation.")
    args = parser.parse_args()

    config = get_config(args.config)
    config.set_override("camera_profile", args.profile)

    image_exts = (".jpg", ".jpeg", ".png", ".bmp")
    paths = []
    for pattern in args.images:
        for p in glob.glob(pattern):
            if os.path.splitext(p)[1].lower() in image_exts:
                paths.append(p)
    paths = sorted(set(os.path.normpath(p) for p in paths))

    rows = []
    print(f"\n  {'Image':<24s} {'True':>6s} {'PnP':>8s} {'tx':>8s} {'ty':>8s} {'tz':>8s}  {'Roll':>6s} {'Pitch':>6s} {'Yaw':>6s}")
    print(f"  {'-'*86}")

    for path in paths:
        name = os.path.basename(path)
        true_m = parse_distance_from_name(path)

        result = process_image(path, config=config, verbose=False)
        tags = result.get("tags", []) if result else []
        if not result or len(tags) == 0:
            print(f"  {name:<24s}  {'--':>6s}  no detection")
            rows.append({"image": name, "detected": False})
            continue

        for tag_result in tags:
            tid = tag_result["tag_id"]
            dist_pnp = tag_result.get("distance_pnp")
            rvec = tag_result.get("rvec_pnp")
            tvec = tag_result.get("tvec_pnp")

            if dist_pnp is None or rvec is None or tvec is None:
                true_s = f"{true_m:.3f}" if true_m is not None else " N/A"
                print(f"  {name:<24s} {true_s:>6s}  PnP failed  id:{tid}")
                continue

            tx, ty, tz = tvec
            rot_deg, rot_axis, droll, dpitch, dyaw = rvec_info(rvec)
            true_s = f"{true_m:.3f}" if true_m is not None else " N/A"
            print(f"  {name:<24s} {true_s:>6s} {dist_pnp:>8.4f} {tx:>8.3f} {ty:>8.3f} {tz:>8.3f}"
                  f"  {droll:>6.1f}  {dpitch:>6.1f}  {dyaw:>6.1f}  id:{tid}")

            rows.append({
                "image": name,
                "tag_id": tid,
                "true_distance_m": true_m,
                "pnp_distance_m": round(dist_pnp, 4),
                "tvec_m": {"tx": round(tx, 4), "ty": round(ty, 4), "tz": round(tz, 4)},
                "rotation_deg": round(rot_deg, 2),
                "rotation_axis": [round(v, 4) for v in rot_axis.tolist()],
                "deviation_from_front_deg": {"roll": round(droll, 2), "pitch": round(dpitch, 2), "yaw": round(dyaw, 2)},
                "detected": True,
            })

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n  Saved: {args.output}")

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

            print(f"\n  Linear fit: PnP = {slope:.4f} * true + {intercept:.4f}")
            print(f"  RMSE = {rmse:.4f} m  |  R2 = {r2:.4f}  |  n = {len(valid)}")

            # Save fit to CSV
            fit_path = os.path.join(os.path.dirname(args.output), "linear_fit_6dof.csv")
            with open(fit_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["method", "n", "slope", "intercept_m", "rmse_m", "r2"])
                w.writerow(["pnp", len(valid), f"{slope:.4f}", f"{intercept:.4f}", f"{rmse:.4f}", f"{r2:.4f}"])
            print(f"  Saved: {fit_path}")

            # Generate plots
            if not args.no_plot:
                save_plots(rows, args.output)
    else:
        print("\n  Not enough valid data for linear fit")


if __name__ == "__main__":
    main()
