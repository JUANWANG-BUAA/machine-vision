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
import math
import os
import re
import statistics
import sys
from collections import defaultdict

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
            "true_m": true_m,
            "count": len(vals),
            "mean_m": mean_m,
            "error_m": err_m,
            "abs_error_m": abs_err_m,
            "rel_error_pct": rel_err_pct,
            "std_m": std_m,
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
        "slope": slope,
        "intercept_m": intercept,
        "rmse_m": rmse,
        "r2": r2,
    }


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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
    parser.add_argument("--out-dir", default="data/results/real_distance",
                        help="Directory for CSV outputs.")
    parser.add_argument("--verbose", action="store_true", help="Print per-image details.")
    args = parser.parse_args()

    config = get_config(args.config)
    config._raw["camera_profile"] = args.profile

    labels = load_label_csv(args.labels) if args.labels else {}
    images = collect_images(args.images)
    if not images:
        raise SystemExit("[ERROR] No images found.")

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
        if not result or not result.get("detected"):
            skipped.append((image_path, "tag not detected"))
            row = {"image": image_path, "true_m": true_m, "detected": False}
            rows.append(row)
            continue

        row = {
            "image": image_path,
            "true_m": true_m,
            "detected": True,
            "tag_id": result.get("tag_id"),
            "reprojection_error": result.get("reprojection_error"),
        }
        for name in config.algorithms.get_enabled():
            row[f"distance_{name}"] = result.get(f"distance_{name}")
            measured = row[f"distance_{name}"]
            if measured is not None:
                row[f"error_{name}_m"] = measured - true_m
                row[f"rel_error_{name}_pct"] = abs(measured - true_m) / true_m * 100.0
        rows.append(row)

        if args.verbose:
            pnp = row.get("distance_pnp")
            pnp_text = f"{pnp:.4f} m" if pnp is not None else "FAILED"
            print(f"{os.path.basename(image_path):24s} true={true_m:.3f} m  pnp={pnp_text}")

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

    detail_path = os.path.join(args.out_dir, "details.csv")
    summary_path = os.path.join(args.out_dir, "summary.csv")
    fit_path = os.path.join(args.out_dir, "linear_fit.csv")
    write_csv(detail_path, rows, detail_fields)
    write_csv(summary_path, summary_rows, summary_fields)
    write_csv(fit_path, fit_rows, fit_fields)

    print("\nReal distance evaluation")
    print(f"  images    : {len(images)}")
    print(f"  evaluated : {len([r for r in rows if r.get('detected')])}")
    print(f"  skipped   : {len(skipped)}")
    print(f"  details   : {detail_path}")
    print(f"  summary   : {summary_path}\n")
    print(f"  fit       : {fit_path}\n")

    if summary_rows:
        print("Summary:")
        print("  method                 true_m   n   mean_m   err_m   rel_err   std_m")
        for row in summary_rows:
            print(f"  {row['method']:<20s} {row['true_m']:>6.3f}"
                  f" {row['count']:>3d} {row['mean_m']:>8.4f}"
                  f" {row['error_m']:>7.4f} {row['rel_error_pct']:>7.2f}%"
                  f" {row['std_m']:>7.4f}")

    if fit_rows:
        print("\nLinear fit: measured = slope * true + intercept")
        print("  method                 n    slope  intercept_m   rmse_m      r2")
        for row in fit_rows:
            print(f"  {row['method']:<20s} {row['count']:>3d}"
                  f" {row['slope']:>8.4f} {row['intercept_m']:>11.4f}"
                  f" {row['rmse_m']:>8.4f} {row['r2']:>7.4f}")

    if skipped:
        print("\nSkipped:")
        for path, reason in skipped[:20]:
            print(f"  {path}: {reason}")
        if len(skipped) > 20:
            print(f"  ... {len(skipped) - 20} more")


if __name__ == "__main__":
    main()
