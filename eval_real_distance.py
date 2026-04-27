"""
Evaluate real-world AprilTag distance measurements.

Expected filename labels:
  d030_001.jpg   -> 0.30 m
  d050cm_001.jpg -> 0.50 m
  d1.20m_001.jpg -> 1.20 m

Alternatively pass --labels CSV with columns:
  image,distance_m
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
from collections import defaultdict
from datetime import datetime

from config import get_config
from detect_and_measure import process_image


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_distance_from_name(path):
    """Parse true distance from names like d050_001.jpg or d1.20m_001.jpg."""
    name = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"(?:^|[_-])d(?P<value>\d+(?:\.\d+)?)(?P<unit>m|cm|mm)?(?:$|[_-])",
                  name, re.IGNORECASE)
    if not m:
        return None

    value_text = m.group("value")
    value = float(value_text)
    unit = (m.group("unit") or "").lower()

    if unit == "m":
        return value
    if unit == "cm":
        return value / 100.0
    if unit == "mm":
        return value / 1000.0

    # No unit: decimals are meters, integers are centimeters.
    if "." in value_text:
        return value
    return value / 100.0


def load_label_csv(path):
    labels = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if "image" not in reader.fieldnames or "distance_m" not in reader.fieldnames:
            raise ValueError("--labels CSV must contain image,distance_m columns")
        for row in reader:
            image = row["image"].strip()
            if not image:
                continue
            labels[os.path.normcase(os.path.basename(image))] = float(row["distance_m"])
    return labels


def collect_images(patterns):
    images = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if os.path.isdir(pattern):
            for ext in IMAGE_EXTS:
                matches.extend(glob.glob(os.path.join(pattern, f"*{ext}")))
        images.extend(matches)
    return sorted({os.path.normpath(p) for p in images
                   if os.path.splitext(p)[1].lower() in IMAGE_EXTS})


def summarize(rows, method):
    groups = defaultdict(list)
    for row in rows:
        measured = row.get(f"distance_{method}")
        if measured is None or not math.isfinite(measured):
            continue
        groups[row["true_m"]].append(measured)

    summary = []
    for true_m in sorted(groups):
        vals = groups[true_m]
        mean_m = statistics.mean(vals)
        err_m = mean_m - true_m
        abs_err_m = abs(err_m)
        rel_err_pct = abs_err_m / true_m * 100.0 if true_m > 0 else float("nan")
        std_m = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        summary.append({
            "method": method,
            "true_m": round(true_m, 4),
            "count": len(vals),
            "mean_m": round(mean_m, 4),
            "error_m": round(err_m, 4),
            "abs_error_m": round(abs_err_m, 4),
            "rel_error_pct": round(rel_err_pct, 2),
            "std_m": round(std_m, 4),
        })
    return summary


def fit_linear(rows, method):
    """Fit measured = slope * true + intercept for one method."""
    pairs = []
    for row in rows:
        measured = row.get(f"distance_{method}")
        true_m = row.get("true_m")
        if measured is None or true_m is None:
            continue
        if math.isfinite(measured) and math.isfinite(true_m):
            pairs.append((true_m, measured))

    if len(pairs) < 2:
        return None

    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom < 1e-12:
        return None

    slope = sum((x - x_mean) * (y - y_mean) for x, y in pairs) / denom
    intercept = y_mean - slope * x_mean
    residuals = [y - (slope * x + intercept) for x, y in pairs]
    rmse = math.sqrt(statistics.mean([r * r for r in residuals]))
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    ss_res = sum(r * r for r in residuals)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    return {
        "method": method,
        "count": len(pairs),
        "slope": round(slope, 4),
        "intercept_m": round(intercept, 4),
        "rmse_m": round(rmse, 4),
        "r2": round(r2, 4),
    }


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_plots(rows, fit_rows, out_dir):
    """Generate evaluation plots and save to out_dir."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  [INFO] matplotlib not installed, skipping plots.")
        return

    detected = [r for r in rows if r.get("detected") and r.get("distance_pnp") is not None]
    if len(detected) < 2:
        return

    true_vals = np.array([r["true_m"] for r in detected])
    pnp_vals = np.array([r["distance_pnp"] for r in detected])

    pnp_fit = next((f for f in fit_rows if f["method"] == "pnp"), None)
    slope = pnp_fit["slope"] if pnp_fit else 1.0
    intercept = pnp_fit["intercept_m"] if pnp_fit else 0.0
    corrected_vals = (pnp_vals - intercept) / slope

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Plot 1: Measured vs True (scatter)
    ax = axes[0]
    ax.scatter(true_vals, pnp_vals, c="#3498db", s=60, alpha=0.8, label="PnP raw", zorder=3)
    ax.scatter(true_vals, corrected_vals, c="#e74c3c", s=60, alpha=0.8, label="Corrected", zorder=3)
    lims = [min(true_vals.min(), pnp_vals.min(), corrected_vals.min()) * 0.9,
            max(true_vals.max(), pnp_vals.max(), corrected_vals.max()) * 1.1]
    ax.plot(lims, lims, "k--", alpha=0.4, label="y=x")
    ax.set_xlabel("True distance (m)")
    ax.set_ylabel("Measured distance (m)")
    ax.set_title("Measured vs True")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Error bar chart per distance
    ax = axes[1]
    groups = defaultdict(list)
    for r in detected:
        raw = r["distance_pnp"]
        corrected = (raw - intercept) / slope
        groups[r["true_m"]].append(corrected - r["true_m"])
    distances = sorted(groups.keys())
    mean_errs = [statistics.mean(groups[d]) * 1000 for d in distances]  # mm
    std_errs = [statistics.pstdev(groups[d]) * 1000 if len(groups[d]) > 1 else 0 for d in distances]
    x_pos = np.arange(len(distances))
    ax.bar(x_pos, mean_errs, yerr=std_errs, capsize=4, color="#2ecc71", alpha=0.8, edgecolor="#27ae60")
    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{d:.2f}" for d in distances])
    ax.set_xlabel("True distance (m)")
    ax.set_ylabel("Error (mm)")
    ax.set_title("Corrected Error by Distance")
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 3: Residuals
    ax = axes[2]
    residuals = corrected_vals - true_vals
    ax.scatter(true_vals, residuals * 1000, c="#9b59b6", s=60, alpha=0.8, zorder=3)
    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.set_xlabel("True distance (m)")
    ax.set_ylabel("Residual (mm)")
    ax.set_title("Residuals (Corrected - True)")
    ax.grid(True, alpha=0.3)

    fig.suptitle("AprilTag Distance Evaluation", fontsize=14, fontweight="bold")
    plt.tight_layout()

    plot_path = os.path.join(out_dir, "evaluation_plot.png")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {plot_path}")


def main():
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Evaluate real AprilTag distance error against known distances.")
    parser.add_argument("--images", nargs="+", default=["data/real_distance"],
                        help="Image directories or glob patterns.")
    parser.add_argument("--profile", required=True,
                        help="Camera profile JSON, e.g. camera_profiles/calib_test_free_tangent.json")
    parser.add_argument("--config", default=None, help="Pipeline config path.")
    parser.add_argument("--labels", default=None,
                        help="Optional CSV with image,distance_m columns.")
    parser.add_argument("--output-dir", default="data/results/real_distance",
                        help="Directory for CSV outputs.")
    parser.add_argument("--verbose", action="store_true", help="Print per-image details.")
    parser.add_argument("--no-plot", action="store_true", help="Skip plot generation.")
    parser.add_argument("-n", "--max-per-distance", type=int, default=0,
                        help="Only evaluate N photos per distance (0 = all).")
    args = parser.parse_args()

    config = get_config(args.config)
    config.set_override("camera_profile", args.profile)

    labels = load_label_csv(args.labels) if args.labels else {}
    images = collect_images(args.images)
    if not images:
        raise SystemExit("[ERROR] No images found.")

    # Limit photos per distance
    if args.max_per_distance > 0:
        by_dist = defaultdict(list)
        for p in images:
            d = parse_distance_from_name(p)
            if d is not None:
                by_dist[d].append(p)
        limited = []
        for d in sorted(by_dist):
            limited.extend(sorted(by_dist[d])[:args.max_per_distance])
        images = limited

    rows = []
    skipped = []
    for image_path in images:
        key = os.path.normcase(os.path.basename(image_path))
        true_m = labels.get(key)
        if true_m is None:
            true_m = parse_distance_from_name(image_path)
        if true_m is None:
            skipped.append((image_path, "missing true distance label"))
            continue

        result = process_image(image_path, config=config, verbose=False)
        tags = result.get("tags", []) if result else []
        if not result or len(tags) == 0:
            skipped.append((image_path, "tag not detected"))
            row = {"image": image_path, "true_m": round(true_m, 4),
                   "tag_id": None, "detected": False}
            rows.append(row)
            continue

        for tag_result in tags:
            tid = tag_result["tag_id"]
            row = {
                "image": image_path,
                "true_m": round(true_m, 4),
                "detected": True,
                "tag_id": tid,
                "reprojection_error": round(tag_result.get("reprojection_error", 0), 3),
            }
            for name in config.algorithms.get_enabled():
                row[f"distance_{name}"] = tag_result.get(f"distance_{name}")
                measured = row[f"distance_{name}"]
                if measured is not None:
                    row[f"error_{name}_m"] = round(measured - true_m, 4)
                    row[f"rel_error_{name}_pct"] = round(abs(measured - true_m) / true_m * 100.0, 2)
            rows.append(row)

            if args.verbose:
                pnp = row.get("distance_pnp")
                pnp_text = f"{pnp:.4f} m" if pnp is not None else "FAILED"
                tag_label = f"id:{tid}" if len(tags) > 1 else ""
                print(f"  {os.path.basename(image_path):24s} true={true_m:.3f} m  pnp={pnp_text}  {tag_label}")

    methods = config.algorithms.get_enabled()
    summary_rows = []
    for method in methods:
        summary_rows.extend(summarize(rows, method))
    fit_rows = [fit for method in methods
                for fit in [fit_linear(rows, method)] if fit is not None]

    detail_fields = ["image", "true_m", "detected", "tag_id", "reprojection_error"]
    for method in methods:
        detail_fields.extend([
            f"distance_{method}",
            f"error_{method}_m",
            f"rel_error_{method}_pct",
        ])
    summary_fields = [
        "method", "true_m", "count", "mean_m", "error_m",
        "abs_error_m", "rel_error_pct", "std_m",
    ]
    fit_fields = ["method", "count", "slope", "intercept_m", "rmse_m", "r2"]

    detail_path = os.path.join(args.output_dir, "details.csv")
    summary_path = os.path.join(args.output_dir, "summary.csv")
    fit_path = os.path.join(args.output_dir, "linear_fit.csv")
    write_csv(detail_path, rows, detail_fields)
    write_csv(summary_path, summary_rows, summary_fields)
    write_csv(fit_path, fit_rows, fit_fields)

    # ── PnP regression for correction ──────────────────────
    pnp_fit = next((f for f in fit_rows if f["method"] == "pnp"), None)
    slope = pnp_fit["slope"] if pnp_fit else 1.0
    intercept = pnp_fit["intercept_m"] if pnp_fit else 0.0

    # ── Per-distance summary with corrected values ──────────
    detected = [r for r in rows if r.get("detected")]
    by_dist = defaultdict(list)
    for r in detected:
        raw = r.get("distance_pnp")
        if raw is not None:
            corrected = (raw - intercept) / slope
            by_dist[r["true_m"]].append((raw, corrected))

    n_total = len(images)
    n_ok = sum(len(v) for v in by_dist.values())

    print(f"\n{'='*60}")
    print(f"  {n_ok}/{n_total} photos evaluated  (profile: {args.profile})")
    print(f"{'='*60}")
    print(f"  {'True':>8s}  {'PnP raw':>10s}  {'Corrected':>10s}  {'Error':>7s}")
    print(f"  {'-'*42}")

    all_corrected_errs = []
    for true_m in sorted(by_dist):
        raw_vals, corr_vals = zip(*by_dist[true_m])
        raw_avg = statistics.mean(raw_vals)
        corr_avg = statistics.mean(corr_vals)
        err_mm = abs(corr_avg - true_m) * 1000
        all_corrected_errs.append(err_mm)
        print(f"  {true_m:>6.3f}m  {raw_avg:>10.4f}m  {corr_avg:>10.4f}m  {err_mm:>5.1f}mm")

    print(f"  {'-'*42}")
    rmse_mm = math.sqrt(statistics.mean([e**2 for e in all_corrected_errs])) if all_corrected_errs else 0

    if pnp_fit:
        print(f"\n  Correction:  corrected = (raw - {intercept:.4f}) / {slope:.4f}")
        print(f"  RMSE:  {rmse_mm:.1f}mm  (R2={pnp_fit['r2']:.4f})")
    else:
        print(f"\n  RMSE:  {rmse_mm:.1f}mm")

    # ── Save regression JSON ──────────────────────────────────
    if pnp_fit:
        reg_path = os.path.join(args.output_dir, "linear_regression.json")
        reg = {
            "method": "pnp",
            "slope": slope,
            "intercept_m": intercept,
            "rmse_m": round(rmse_mm / 1000, 4),
            "r2": pnp_fit["r2"],
            "n": pnp_fit["count"],
            "camera_profile": args.profile,
            "date": datetime.now().strftime("%Y-%m-%d"),
        }
        with open(reg_path, "w", encoding="utf-8") as f:
            json.dump(reg, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {os.path.basename(reg_path)}, {os.path.basename(detail_path)}, {os.path.basename(summary_path)}")

    # ── Generate plots ────────────────────────────────────────
    if not args.no_plot:
        save_plots(rows, fit_rows, args.output_dir)

    if skipped:
        print(f"\n  Skipped: {len(skipped)}")
        for path, reason in skipped[:5]:
            print(f"    {os.path.basename(path)}: {reason}")


if __name__ == "__main__":
    main()
