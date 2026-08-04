import json
import os
import cv2
import numpy as np
from vision.measure import METHODS
from vision.geometry import rotation_to_euler_deg
from experiment.config import get_config

# Scale bands for stratified error analysis (avg tag edge length in px).
SCALE_BANDS = [
    (0, 40, "Band4/5 (<40px)"),
    (40, 100, "Band3 (40-100px)"),
    (100, 300, "Band2 (100-300px)"),
    (300, 1000, "Band1 (300-1000px)"),
]


def _rotation_angle_error(rvec_est, rvec_gt):
    """计算两个旋转向量之间的角度误差（度）

    R_err = R_gt^T @ R_est, angle = arccos((trace(R_err) - 1) / 2)
    """
    R_est, _ = cv2.Rodrigues(np.array(rvec_est, dtype=np.float64))
    R_gt, _ = cv2.Rodrigues(np.array(rvec_gt, dtype=np.float64))
    R_err = R_gt.T @ R_est
    cos_angle = np.clip((np.trace(R_err) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def _euler_from_rvec(rvec):
    """Rotation vector -> (yaw, pitch, roll) degrees, simulator convention."""
    R, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float64))
    return rotation_to_euler_deg(R)


def _gt_type(method):
    """Ground-truth type of a registered method ('eucl' or 'depth')."""
    return METHODS.get(method, {}).get("gt", "eucl")


def _discover_methods(results):
    """Find all distance_* method names present in the results."""
    result_keys = set()
    for res in results.values():
        for k in res:
            if k.startswith("distance_"):
                result_keys.add(k)
    return sorted(k.removeprefix("distance_") for k in result_keys)


def build_records(results, dataset_dir, method_names):
    """Join detection results with ground-truth annotations into records."""
    records = []
    for name, res in results.items():
        gt_path = os.path.join(dataset_dir, name + ".json")
        if not os.path.exists(gt_path):
            continue
        with open(gt_path, "r") as f:
            gt = json.load(f)

        if not gt.get("valid", False):
            continue

        Z_gt_eucl = gt["pose_world"]["distance_euclidean_m"]
        Z_gt_depth = gt["pose_world"].get("distance_depth_m", Z_gt_eucl)
        edge_px = gt["projection"]["avg_edge_px"]

        rec = {
            "name": name,
            "Z_gt_eucl": Z_gt_eucl,
            "Z_gt_depth": Z_gt_depth,
            "edge_px": edge_px,
        }

        if not res.get("detected", False):
            rec["detected"] = False
            for m in method_names:
                rec[f"err_{m}_rel"] = None
        else:
            rec["detected"] = True
            for m in method_names:
                Z_m = res.get(f"distance_{m}")
                Z_gt = Z_gt_eucl if _gt_type(m) == "eucl" else Z_gt_depth

                if Z_m is not None:
                    rec[f"Z_{m}"] = Z_m
                    rec[f"err_{m}_abs"] = abs(Z_m - Z_gt)
                    rec[f"err_{m}_rel"] = abs(Z_m - Z_gt) / Z_gt * 100
                else:
                    rec[f"err_{m}_rel"] = None

            # 6DOF 位姿评估: 收集旋转和平移数据
            gt_rvec = gt.get("rotation_cam", {}).get("rvec")
            gt_orient = gt.get("pose_world", {}).get("orientation_deg")
            for m in method_names:
                rvec_m = res.get(f"rvec_{m}")
                tvec_m = res.get(f"tvec_{m}")
                if rvec_m is not None and gt_rvec is not None:
                    rec[f"rvec_{m}"] = rvec_m
                    rec[f"tvec_{m}"] = tvec_m
                    rec[f"gt_rvec_{m}"] = gt_rvec
                    rec[f"gt_orient_{m}"] = gt_orient
                    rec[f"angle_err_{m}"] = _rotation_angle_error(rvec_m, gt_rvec)

        records.append(rec)
    return records


def compute_method_stats(records, method_names):
    """Compute all aggregate statistics (mean/max/RMSE/worst/band/pose)."""
    detected = [r for r in records if r["detected"]]
    failed = [r for r in records if not r["detected"]]

    stats = {
        "total": len(records),
        "detected": detected,
        "failed": failed,
        "method_names": method_names,
        "methods": {},
        "pose_methods": [],
    }

    for m in method_names:
        errs = [r[f"err_{m}_rel"] for r in detected
                if r.get(f"err_{m}_rel") is not None]
        entry = {"gt_type": _gt_type(m), "errs": errs}

        if errs:
            entry["mean"] = float(np.mean(errs))
            entry["max"] = float(np.max(errs))
            entry["rmse"] = float(np.sqrt(np.mean([e ** 2 for e in errs])))
            worst = max(detected, key=lambda r: r.get(f"err_{m}_rel", 0))
            entry["worst_name"] = worst["name"]
            entry["worst_err"] = worst[f"err_{m}_rel"]

        # 分层分析
        bands = {}
        for lo, hi, label in SCALE_BANDS:
            subset = [r for r in detected if lo <= r["edge_px"] < hi]
            if not subset:
                continue
            band_errs = [r[f"err_{m}_rel"] for r in subset
                         if r.get(f"err_{m}_rel") is not None]
            bands[label] = {"n": len(subset), "errs": band_errs}
        entry["bands"] = bands

        # 6DOF 位姿统计
        angle_errs = [r[f"angle_err_{m}"] for r in detected
                      if r.get(f"angle_err_{m}") is not None]
        if angle_errs:
            euler_samples = []
            euler_errs = []
            for r in detected:
                rvec_m = r.get(f"rvec_{m}")
                gt_orient = r.get(f"gt_orient_{m}")
                if rvec_m is None or gt_orient is None:
                    continue
                est = _euler_from_rvec(rvec_m)
                euler_samples.append((r, est))
                euler_errs.append({
                    "yaw": abs(est[0] - gt_orient["yaw"]),
                    "pitch": abs(est[1] - gt_orient["pitch"]),
                    "roll": abs(est[2] - gt_orient["roll"]),
                })
            entry["pose"] = {
                "angle_errs": angle_errs,
                "mean_angle": float(np.mean(angle_errs)),
                "median_angle": float(np.median(angle_errs)),
                "max_angle": float(np.max(angle_errs)),
                "rmse_angle": float(np.sqrt(np.mean([e ** 2 for e in angle_errs]))),
                "euler_samples": euler_samples,
                "euler_errs": euler_errs,
            }
            stats["pose_methods"].append(m)

        stats["methods"][m] = entry
    return stats


def print_report(stats, verbose=True):
    """Print the human-readable evaluation report."""
    total = stats["total"]
    detected = stats["detected"]
    failed = stats["failed"]
    method_names = stats["method_names"]

    print(f"\n{'='*70}")
    print(f"  评估报告")
    print(f"{'='*70}")
    print(f"  总样本数: {total}")
    if total == 0:
        print(f"  无有效记录可评估")
        return
    print(f"  检测成功: {len(detected)} ({len(detected)/total*100:.1f}%)")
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
        entry = stats["methods"][m]
        if not entry["errs"]:
            continue
        gt_label = "Z轴深度" if entry["gt_type"] == "depth" else "欧几里得距离"
        print(f"\n  ┌─ {m}  (GT: {gt_label}) ───────────────────────────")
        print(f"  │  Mean relative error:  {entry['mean']:.3f}%")
        print(f"  │  Max  relative error:  {entry['max']:.3f}%")
        print(f"  │  RMSE (relative):      {entry['rmse']:.3f}%")
        print(f"  │  最差样本: {entry['worst_name']}  "
              f"(err={entry['worst_err']:.3f}%)")
        print(f"  └──────────────────────────────────────────────────")

    # ── 分层分析 ─────────────────────────────────────────
    print(f"\n  ┌─ Scale Band Analysis ────────────────────────────")
    for lo, hi, label in SCALE_BANDS:
        present = [m for m in method_names
                   if label in stats["methods"][m]["bands"]]
        if not present:
            continue
        n = stats["methods"][present[0]]["bands"][label]["n"]
        parts = [f"n={n}"]
        for m in method_names:
            band = stats["methods"][m]["bands"].get(label)
            if band and band["errs"]:
                parts.append(f"{m}: mean={np.mean(band['errs']):.3f}%")
        print(f"  │  {label}: {', '.join(parts)}")
    print(f"  └──────────────────────────────────────────────────")

    # ── 6DOF 位姿评估 ──────────────────────────────────────
    pose_methods = stats["pose_methods"]
    if pose_methods:
        print(f"\n{'='*70}")
        print(f"  6DOF 位姿评估")
        print(f"{'='*70}")

        for m in pose_methods:
            pose = stats["methods"][m]["pose"]

            print(f"\n  ┌─ {m} - 旋转误差 ────────────────────────────")
            print(f"  │  Mean angle error : {pose['mean_angle']:.3f}°")
            print(f"  │  Median angle error: {pose['median_angle']:.3f}°")
            print(f"  │  Max  angle error : {pose['max_angle']:.3f}°")
            print(f"  │  RMSE angle error : {pose['rmse_angle']:.3f}°")

            # 欧拉角逐分量误差
            euler_errs = pose["euler_errs"]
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
                for r, est in pose["euler_samples"]:
                    gt_orient = r[f"gt_orient_{m}"]
                    yaw_e, pitch_e, roll_e = est
                    ang = r.get(f"angle_err_{m}", 0)
                    print(f"  │  {r['name']:<25s} {gt_orient['yaw']:>7.1f} {gt_orient['pitch']:>7.1f} {gt_orient['roll']:>7.1f}"
                          f" {yaw_e:>7.1f} {pitch_e:>7.1f} {roll_e:>7.1f} {ang:>5.1f}°")

            print(f"  └──────────────────────────────────────────────────")

    print()


def build_json_report(stats):
    """Build the JSON-serializable evaluation report."""
    total = stats["total"]
    detected = stats["detected"]
    failed = stats["failed"]
    method_names = stats["method_names"]

    report = {
        "summary": {
            "total_samples": total,
            "detected": len(detected),
            "detection_rate_pct": round(len(detected) / total * 100, 1) if total else 0,
        },
        "algorithms": {},
    }

    if failed:
        report["summary"]["failed_samples"] = [r["name"] for r in failed]

    for m in method_names:
        entry = stats["methods"][m]
        if not entry["errs"]:
            continue
        report["algorithms"][m] = {
            "gt_type": entry["gt_type"],
            "mean_err_pct": round(entry["mean"], 3),
            "max_err_pct": round(entry["max"], 3),
            "rmse_pct": round(entry["rmse"], 3),
            "worst_sample": entry["worst_name"],
            "worst_err_pct": round(entry["worst_err"], 3),
        }

    # 分层分析
    scale_bands = {}
    for lo, hi, label in SCALE_BANDS:
        present = [m for m in method_names
                   if label in stats["methods"][m]["bands"]]
        if not present:
            continue
        band_entry = {"n": stats["methods"][present[0]]["bands"][label]["n"]}
        for m in method_names:
            band = stats["methods"][m]["bands"].get(label)
            if band and band["errs"]:
                band_entry[m] = round(float(np.mean(band["errs"])), 3)
        scale_bands[label] = band_entry
    if scale_bands:
        report["scale_bands"] = scale_bands

    # 6DOF 位姿评估
    pose_methods = stats["pose_methods"]
    if pose_methods:
        report["pose_6dof"] = {}
        for m in pose_methods:
            pose = stats["methods"][m]["pose"]
            entry = {
                "mean_angle_error_deg": round(pose["mean_angle"], 3),
                "max_angle_error_deg": round(pose["max_angle"], 3),
                "rmse_angle_error_deg": round(pose["rmse_angle"], 3),
            }

            euler_errs = pose["euler_errs"]
            if euler_errs:
                entry["euler_errors"] = {
                    "yaw_mean": round(float(np.mean([round(e["yaw"], 3) for e in euler_errs])), 3),
                    "pitch_mean": round(float(np.mean([round(e["pitch"], 3) for e in euler_errs])), 3),
                    "roll_mean": round(float(np.mean([round(e["roll"], 3) for e in euler_errs])), 3),
                }
            report["pose_6dof"][m] = entry

    return report


def evaluate(results_path=None, dataset_dir=None, verbose=True, config=None, output_path=None):
    """对比检测结果与Ground Truth，输出误差统计

    自动发现 results 中所有 distance_* 字段，
    根据注册表中的 gt 类型选择对应的真值进行对比。
    """
    if config is None:
        config = get_config()

    if results_path is None:
        results_path = os.path.join(config.pipeline.output_dir, "results.json")
    if dataset_dir is None:
        dataset_dir = config.pipeline.input_dir

    with open(results_path, "r") as f:
        results = json.load(f)

    method_names = _discover_methods(results)
    records = build_records(results, dataset_dir, method_names)
    stats = compute_method_stats(records, method_names)
    print_report(stats, verbose=verbose)

    if stats["total"] == 0 or not stats["detected"]:
        return None

    # ── 保存报告 ─────────────────────────────────────
    if output_path:
        report = build_json_report(stats)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"  Report saved: {output_path}")

    return records


if __name__ == "__main__":
    import argparse
    import io
    import sys
    from datetime import datetime

    # 修复Windows下的中文编码问题
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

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
