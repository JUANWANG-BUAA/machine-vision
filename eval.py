import json
import os
import sys
import io
import math
import cv2
import numpy as np
from measure import METHODS
from config import get_config

# 修复Windows下的中文编码问题
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def _rotation_angle_error(rvec_est, rvec_gt):
    """计算两个旋转向量之间的角度误差（度）

    R_err = R_gt^T @ R_est, angle = arccos((trace(R_err) - 1) / 2)
    """
    R_est, _ = cv2.Rodrigues(np.array(rvec_est, dtype=np.float64))
    R_gt, _ = cv2.Rodrigues(np.array(rvec_gt, dtype=np.float64))
    R_err = R_gt.T @ R_est
    cos_angle = np.clip((np.trace(R_err) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def _rotation_to_euler_deg(rvec):
    """将旋转向量转为 (yaw, pitch, roll) 度数，与 simulator.py 一致"""
    R, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float64))
    R_flip = np.diag([1, -1, -1])
    # simulator: R = R_roll @ R_pitch @ R_yaw @ R_flip
    # so R @ R_flip = R_roll @ R_pitch @ R_yaw
    R_world = R @ R_flip
    sp = -R_world[2, 1]
    cp = math.sqrt(1 - min(sp * sp, 1.0))
    if cp > 1e-6:
        yaw = math.degrees(math.atan2(R_world[2, 0], R_world[2, 2]))
        pitch = math.degrees(math.asin(sp))
        roll = math.degrees(math.atan2(R_world[0, 1], R_world[1, 1]))
    else:
        pitch = math.degrees(math.copysign(math.pi / 2, sp))
        yaw = 0.0
        roll = math.degrees(math.atan2(-R_world[0, 2], R_world[0, 0]))
    return yaw, pitch, roll


def _translation_component_errors(tvec_est, gt_orient):
    """计算平移分量的绝对误差"""
    tx = abs(tvec_est[0])
    ty = abs(tvec_est[1])
    tz = tvec_est[2]
    return {"tx": tx, "ty": ty, "tz": tz}


def _load_gt_as_tags_dict(gt_path):
    """Load GT JSON, normalising single-tag and multi-tag formats to {tag_id: gt_dict}."""
    with open(gt_path, "r") as f:
        gt = json.load(f)

    if "tags" in gt:
        # Multi-tag format: {"tags": [{...}, {...}]}
        return {tag["tag_id"]: tag for tag in gt["tags"] if tag.get("valid", False)}

    # Single-tag format: {"pose_world": {...}, "projection": {...}, "valid": ...}
    if gt.get("valid", False):
        gt["tag_id"] = 0
        return {0: gt}
    return {}


def _collect_method_names(results):
    """Discover distance_* methods from multi-tag results."""
    result_keys = set()
    for res in results.values():
        for tag_result in res.get("tags", []):
            for k in tag_result:
                if k.startswith("distance_"):
                    result_keys.add(k)
    return sorted(k.removeprefix("distance_") for k in result_keys)


def evaluate(results_path=None, dataset_dir=None, verbose=True, config=None, output_path=None):
    """Contrast detection results with ground truth, output error statistics.

    Works with unified multi-tag format: each sample's result is {"tags": [...]}.
    Each tag is matched to GT by tag_id.
    """
    if config is None:
        config = get_config()

    if results_path is None:
        results_path = os.path.join(config.pipeline.output_dir, "results.json")
    if dataset_dir is None:
        dataset_dir = config.pipeline.input_dir

    with open(results_path, "r") as f:
        results = json.load(f)

    method_names = _collect_method_names(results)

    records = []
    for name, res in results.items():
        gt_path = os.path.join(dataset_dir, name + ".json")
        if not os.path.exists(gt_path):
            continue

        gt_by_id = _load_gt_as_tags_dict(gt_path)
        if not gt_by_id:
            continue

        tags = res.get("tags", [])
        if not tags:
            # No tag detected — record one failed entry per GT tag
            for tid, gt_tag in gt_by_id.items():
                rec = {
                    "name": f"{name}/tag{tid}",
                    "tag_id": tid,
                    "Z_gt_eucl": gt_tag["pose_world"]["distance_euclidean_m"],
                    "Z_gt_depth": gt_tag["pose_world"].get("distance_depth_m",
                                                           gt_tag["pose_world"]["distance_euclidean_m"]),
                    "edge_px": gt_tag["projection"]["avg_edge_px"],
                    "detected": False,
                }
                for m in method_names:
                    rec[f"err_{m}_rel"] = None
                records.append(rec)
            continue

        for tag_result in tags:
            tid = tag_result["tag_id"]
            gt_tag = gt_by_id.get(tid)
            if gt_tag is None:
                continue

            Z_gt_eucl = gt_tag["pose_world"]["distance_euclidean_m"]
            Z_gt_depth = gt_tag["pose_world"].get("distance_depth_m", Z_gt_eucl)
            edge_px = gt_tag["projection"]["avg_edge_px"]

            rec = {
                "name": f"{name}/tag{tid}",
                "tag_id": tid,
                "Z_gt_eucl": Z_gt_eucl,
                "Z_gt_depth": Z_gt_depth,
                "edge_px": edge_px,
                "detected": True,
            }

            for m in method_names:
                Z_m = tag_result.get(f"distance_{m}")
                gt_type = METHODS.get(m, {}).get("gt", "eucl") if m in METHODS else "eucl"
                Z_gt = Z_gt_eucl if gt_type == "eucl" else Z_gt_depth

                if Z_m is not None:
                    rec[f"Z_{m}"] = Z_m
                    rec[f"err_{m}_abs"] = abs(Z_m - Z_gt)
                    rec[f"err_{m}_rel"] = abs(Z_m - Z_gt) / Z_gt * 100
                else:
                    rec[f"err_{m}_rel"] = None

            # 6DOF pose evaluation
            gt_rvec = gt_tag.get("rotation_cam", {}).get("rvec")
            gt_orient = gt_tag.get("pose_world", {}).get("orientation_deg")
            for m in method_names:
                rvec_m = tag_result.get(f"rvec_{m}")
                tvec_m = tag_result.get(f"tvec_{m}")
                if rvec_m is not None and gt_rvec is not None:
                    rec[f"rvec_{m}"] = rvec_m
                    rec[f"tvec_{m}"] = tvec_m
                    rec[f"gt_rvec_{m}"] = gt_rvec
                    rec[f"gt_orient_{m}"] = gt_orient
                    rec[f"angle_err_{m}"] = _rotation_angle_error(rvec_m, gt_rvec)
                    if tvec_m is not None and gt_orient is not None:
                        rec[f"t_err_{m}"] = _translation_component_errors(
                            tvec_m, gt_orient)

            records.append(rec)

    # ── 统计 ──────────────────────────────────────────────
    detected = [r for r in records if r["detected"]]
    failed = [r for r in records if not r["detected"]]

    print(f"\n{'='*70}")
    print(f"  评估报告")
    print(f"{'='*70}")
    print(f"  总样本数: {len(records)}")
    if len(records) == 0:
        print(f"  无有效记录可评估")
        return
    print(f"  检测成功: {len(detected)} ({len(detected)/len(records)*100:.1f}%)")
    print(f"  检测失败: {len(failed)}")
    print(f"  算法    : {', '.join(method_names)}")

    if failed:
        print(f"\n  未检测到的样本:")
        for r in failed:
            print(f"    - {r['name']}")

    if len(detected) == 0:
        return

    # ── 逐样本详情 ────────────────────────────────────────
    if verbose:
        header = f"  {'样本名':<25s} {'GT欧几/m':>8s} {'GT深度/m':>8s}"
        for m in method_names:
            gt_tag = "深度" if METHODS.get(m, {}).get("gt") == "depth" else "欧几"
            header += f" {m+'/m':>8s} {m+'err':>7s}"
        print(f"\n{'─'*70}")
        print(header)
        print(f"{'─'*70}")
        for r in detected:
            line = f"  {r['name']:<25s} {r['Z_gt_eucl']:>8.3f} {r['Z_gt_depth']:>8.3f}"
            for m in method_names:
                z_val = r.get(f"Z_{m}")
                e_val = r.get(f"err_{m}_rel")
                z_s = f"{z_val:.3f}" if z_val is not None else "  -"
                e_s = f"{e_val:.2f}%" if e_val is not None else "  -"
                line += f" {z_s:>8s} {e_s:>7s}"
            print(line)
        print(f"{'─'*70}")

    # ── 各算法汇总 ────────────────────────────────────────
    for m in method_names:
        errs = [r[f"err_{m}_rel"] for r in detected
                if r.get(f"err_{m}_rel") is not None]
        if not errs:
            continue
        gt_type = METHODS.get(m, {}).get("gt", "eucl") if m in METHODS else "eucl"
        gt_label = "Z轴深度" if gt_type == "depth" else "欧几里得距离"
        print(f"\n  ┌─ {m}  (GT: {gt_label}) ───────────────────────────")
        print(f"  │  Mean relative error:  {np.mean(errs):.3f}%")
        print(f"  │  Max  relative error:  {np.max(errs):.3f}%")
        print(f"  │  RMSE (relative):      {np.sqrt(np.mean([e**2 for e in errs])):.3f}%")
        worst = max(detected, key=lambda r: r.get(f"err_{m}_rel", 0))
        print(f"  │  最差样本: {worst['name']}  "
              f"(err={worst[f'err_{m}_rel']:.3f}%)")
        print(f"  └──────────────────────────────────────────────────")

    # ── 分层分析 ─────────────────────────────────────────
    print(f"\n  ┌─ Scale Band Analysis ────────────────────────────")
    bands = [
        (0, 40, "Band4/5 (<40px)"),
        (40, 100, "Band3 (40-100px)"),
        (100, 300, "Band2 (100-300px)"),
        (300, 1000, "Band1 (300-1000px)"),
    ]
    for lo, hi, label in bands:
        subset = [r for r in detected if lo <= r["edge_px"] < hi]
        if subset:
            parts = [f"n={len(subset)}"]
            for m in method_names:
                errs = [r[f"err_{m}_rel"] for r in subset
                        if r.get(f"err_{m}_rel") is not None]
                if errs:
                    parts.append(f"{m}: mean={np.mean(errs):.3f}%")
            print(f"  │  {label}: {', '.join(parts)}")
    print(f"  └──────────────────────────────────────────────────")

    # ── 6DOF 位姿评估 ──────────────────────────────────────
    pose_methods = [m for m in method_names
                    if any(r.get(f"angle_err_{m}") is not None for r in detected)]
    if pose_methods:
        print(f"\n{'='*70}")
        print(f"  6DOF 位姿评估")
        print(f"{'='*70}")

        for m in pose_methods:
            angle_errs = [r[f"angle_err_{m}"] for r in detected
                          if r.get(f"angle_err_{m}") is not None]
            if not angle_errs:
                continue

            print(f"\n  ┌─ {m} - 旋转误差 ────────────────────────────")
            print(f"  │  Mean angle error : {np.mean(angle_errs):.3f}°")
            print(f"  │  Median angle error: {np.median(angle_errs):.3f}°")
            print(f"  │  Max  angle error : {np.max(angle_errs):.3f}°")
            print(f"  │  RMSE angle error : {np.sqrt(np.mean([e**2 for e in angle_errs])):.3f}°")

            # 欧拉角逐分量误差
            euler_errs = []
            for r in detected:
                rvec_m = r.get(f"rvec_{m}")
                gt_orient = r.get(f"gt_orient_{m}")
                if rvec_m is None or gt_orient is None:
                    continue
                yaw_e, pitch_e, roll_e = _rotation_to_euler_deg(rvec_m)
                yaw_g = gt_orient["yaw"]
                pitch_g = gt_orient["pitch"]
                roll_g = gt_orient["roll"]
                euler_errs.append({
                    "yaw": abs(yaw_e - yaw_g),
                    "pitch": abs(pitch_e - pitch_g),
                    "roll": abs(roll_e - roll_g),
                })

            if euler_errs:
                yaw_errs = [e["yaw"] for e in euler_errs]
                pitch_errs = [e["pitch"] for e in euler_errs]
                roll_errs = [e["roll"] for e in euler_errs]
                print(f"  │  Yaw   error (mean/max): {np.mean(yaw_errs):.3f}° / {np.max(yaw_errs):.3f}°")
                print(f"  │  Pitch error (mean/max): {np.mean(pitch_errs):.3f}° / {np.max(pitch_errs):.3f}°")
                print(f"  │  Roll  error (mean/max): {np.mean(roll_errs):.3f}° / {np.max(roll_errs):.3f}°")

            # 逐样本旋转误差详情
            if verbose:
                print(f"  │")
                print(f"  │  {'样本名':<25s} {'GT yaw':>7s} {'GT pit':>7s} {'GT rol':>7s}"
                      f" {'Est yaw':>7s} {'Est pit':>7s} {'Est rol':>7s} {'Angle':>6s}")
                for r in detected:
                    rvec_m = r.get(f"rvec_{m}")
                    gt_orient = r.get(f"gt_orient_{m}")
                    if rvec_m is None or gt_orient is None:
                        continue
                    yaw_e, pitch_e, roll_e = _rotation_to_euler_deg(rvec_m)
                    ang = r.get(f"angle_err_{m}", 0)
                    print(f"  │  {r['name']:<25s} {gt_orient['yaw']:>7.1f} {gt_orient['pitch']:>7.1f} {gt_orient['roll']:>7.1f}"
                          f" {yaw_e:>7.1f} {pitch_e:>7.1f} {roll_e:>7.1f} {ang:>5.1f}°")

            print(f"  └──────────────────────────────────────────────────")

    print()

    # ── 保存报告 ─────────────────────────────────────
    if output_path:
        report = {
            "summary": {
                "total_samples": len(records),
                "detected": len(detected),
                "detection_rate_pct": round(len(detected) / len(records) * 100, 1) if records else 0,
            },
            "algorithms": {},
        }

        if failed:
            report["summary"]["failed_samples"] = [r["name"] for r in failed]

        for m in method_names:
            errs = [r[f"err_{m}_rel"] for r in detected
                    if r.get(f"err_{m}_rel") is not None]
            if not errs:
                continue
            gt_type = METHODS.get(m, {}).get("gt", "eucl") if m in METHODS else "eucl"
            worst = max(detected, key=lambda r: r.get(f"err_{m}_rel", 0))
            report["algorithms"][m] = {
                "gt_type": gt_type,
                "mean_err_pct": round(np.mean(errs), 3),
                "max_err_pct": round(np.max(errs), 3),
                "rmse_pct": round(np.sqrt(np.mean([e**2 for e in errs])), 3),
                "worst_sample": worst["name"],
                "worst_err_pct": round(worst[f"err_{m}_rel"], 3),
            }

        # 分层分析
        bands_def = [
            (0, 40, "Band4/5 (<40px)"),
            (40, 100, "Band3 (40-100px)"),
            (100, 300, "Band2 (100-300px)"),
            (300, 1000, "Band1 (300-1000px)"),
        ]
        scale_bands = {}
        for lo, hi, label in bands_def:
            subset = [r for r in detected if lo <= r["edge_px"] < hi]
            if not subset:
                continue
            entry = {"n": len(subset)}
            for m in method_names:
                errs = [r[f"err_{m}_rel"] for r in subset
                        if r.get(f"err_{m}_rel") is not None]
                if errs:
                    entry[m] = round(np.mean(errs), 3)
            scale_bands[label] = entry
        if scale_bands:
            report["scale_bands"] = scale_bands

        # 6DOF 位姿评估
        pose_methods = [m for m in method_names
                        if any(r.get(f"angle_err_{m}") is not None for r in detected)]
        if pose_methods:
            report["pose_6dof"] = {}
            for m in pose_methods:
                angle_errs = [r[f"angle_err_{m}"] for r in detected
                              if r.get(f"angle_err_{m}") is not None]
                if not angle_errs:
                    continue
                entry = {
                    "mean_angle_error_deg": round(np.mean(angle_errs), 3),
                    "max_angle_error_deg": round(np.max(angle_errs), 3),
                    "rmse_angle_error_deg": round(np.sqrt(np.mean([e**2 for e in angle_errs])), 3),
                }

                euler_errs = []
                for r in detected:
                    rvec_m = r.get(f"rvec_{m}")
                    gt_orient = r.get(f"gt_orient_{m}")
                    if rvec_m is None or gt_orient is None:
                        continue
                    yaw_e, pitch_e, roll_e = _rotation_to_euler_deg(rvec_m)
                    euler_errs.append({
                        "yaw": round(abs(yaw_e - gt_orient["yaw"]), 3),
                        "pitch": round(abs(pitch_e - gt_orient["pitch"]), 3),
                        "roll": round(abs(roll_e - gt_orient["roll"]), 3),
                    })
                if euler_errs:
                    entry["euler_errors"] = {
                        "yaw_mean": round(np.mean([e["yaw"] for e in euler_errs]), 3),
                        "pitch_mean": round(np.mean([e["pitch"] for e in euler_errs]), 3),
                        "roll_mean": round(np.mean([e["roll"] for e in euler_errs]), 3),
                    }
                report["pose_6dof"][m] = entry

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"  Report saved: {output_path}")

    return records


if __name__ == "__main__":
    import argparse
    from datetime import datetime

    parser = argparse.ArgumentParser(description="AprilTag 评估")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--results", default=None, help="结果文件路径")
    parser.add_argument("--dataset", default=None, help="数据集目录")
    parser.add_argument("--output", default=None, help="报告输出路径 (默认: data/results/report_TIMESTAMP.json)")
    args = parser.parse_args()

    config = get_config(args.config)

    if args.output:
        output_path = args.output
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(config.pipeline.output_dir, f"report_{ts}.json")

    evaluate(args.results, args.dataset, verbose=True, config=config, output_path=output_path)
