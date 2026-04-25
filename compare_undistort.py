"""
Compare calibrated vs uncalibrated camera handling on checkerboard images.

Outputs:
  - side-by-side original/undistorted images
  - corner displacement overlays
  - CSV/JSON metrics comparing reprojection error with and without distortion
"""

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

from camera_profile import CameraProfile


def parse_pattern(value: str) -> tuple[int, int]:
    parts = value.lower().strip().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("pattern must look like 9x6")
    return int(parts[0]), int(parts[1])


def list_images(path_or_glob: str) -> list[str]:
    paths = sorted(glob.glob(path_or_glob))
    if not paths and os.path.isdir(path_or_glob):
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff")
        for ext in exts:
            paths.extend(glob.glob(os.path.join(path_or_glob, ext)))
        paths = sorted(paths)
    return [
        p for p in paths
        if os.path.splitext(p)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    ]


def make_object_points(pattern: tuple[int, int], square_size: float) -> np.ndarray:
    cols, rows = pattern
    objp = np.zeros((cols * rows, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    return objp


def find_corners(gray: np.ndarray, pattern: tuple[int, int]):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not found:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners


def solve_error(objp, corners, K, dist_coeffs):
    dc = None if dist_coeffs is None else np.array(dist_coeffs, dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dc, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None, None
    projected, _ = cv2.projectPoints(objp, rvec, tvec, K, dc)
    err = np.linalg.norm(corners.reshape(-1, 2) - projected.reshape(-1, 2), axis=1)
    return float(np.mean(err)), rvec, tvec


def undistort_image(img, K, dist_coeffs):
    h, w = img.shape[:2]
    dc = np.array(dist_coeffs, dtype=np.float64)
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dc, (w, h), alpha=1.0, newImgSize=(w, h))
    undistorted = cv2.undistort(img, K, dc, None, new_K)
    return undistorted, new_K, roi


def draw_text(img, lines, origin=(12, 26)):
    out = img.copy()
    x, y = origin
    for line in lines:
        cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (255, 255, 255), 2, cv2.LINE_AA)
        y += 24
    return out


def draw_corner_motion(img, original_corners, undistorted_points):
    out = img.copy()
    p0 = original_corners.reshape(-1, 2)
    p1 = undistorted_points.reshape(-1, 2)
    for a, b in zip(p0, p1):
        a_i = tuple(np.round(a).astype(int))
        b_i = tuple(np.round(b).astype(int))
        cv2.circle(out, a_i, 3, (0, 0, 255), -1)
        cv2.circle(out, b_i, 3, (0, 220, 0), -1)
        cv2.line(out, a_i, b_i, (255, 0, 0), 1, cv2.LINE_AA)
    return out


def process_image(path, profile, pattern, objp, out_dir, save_images):
    img = cv2.imread(path)
    if img is None:
        return {"image": os.path.basename(path), "status": "read_failed"}

    h, w = img.shape[:2]
    K = profile.get_scaled_K(w, h)
    dist = profile.dist_coeffs
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = find_corners(gray, pattern)
    if not found:
        return {"image": os.path.basename(path), "status": "no_checkerboard"}

    err_uncal, _, _ = solve_error(objp, corners, K, None)
    err_cal, _, _ = solve_error(objp, corners, K, dist)

    undistorted_points = cv2.undistortPoints(
        corners, K, np.array(dist, dtype=np.float64), P=K
    )
    shifts = np.linalg.norm(
        corners.reshape(-1, 2) - undistorted_points.reshape(-1, 2), axis=1
    )
    mean_shift = float(np.mean(shifts))
    max_shift = float(np.max(shifts))

    undistorted_img, new_K, roi = undistort_image(img, K, dist)
    undist_gray = cv2.cvtColor(undistorted_img, cv2.COLOR_BGR2GRAY)
    found_u, corners_u = find_corners(undist_gray, pattern)
    err_undist_img = None
    if found_u:
        err_undist_img, _, _ = solve_error(objp, corners_u, new_K, None)

    if save_images:
        name = os.path.splitext(os.path.basename(path))[0]
        orig_vis = cv2.drawChessboardCorners(img.copy(), pattern, corners, True)
        undist_vis = undistorted_img.copy()
        if found_u:
            undist_vis = cv2.drawChessboardCorners(undist_vis, pattern, corners_u, True)

        orig_vis = draw_text(orig_vis, [
            "Original",
            f"PnP err no dist: {err_uncal:.3f}px",
            f"PnP err with dist: {err_cal:.3f}px",
        ])
        undist_vis = draw_text(undist_vis, [
            "Undistorted image",
            f"PnP err no dist: {err_undist_img:.3f}px" if err_undist_img is not None else "Checkerboard not found",
            f"ROI: {roi}",
        ])
        pair = np.hstack([orig_vis, undist_vis])
        cv2.imwrite(os.path.join(out_dir, f"{name}_compare.jpg"), pair)

        motion = draw_corner_motion(img, corners, undistorted_points)
        motion = draw_text(motion, [
            "Corner displacement",
            "red=raw, green=undistorted, blue=motion",
            f"mean shift: {mean_shift:.2f}px",
            f"max shift: {max_shift:.2f}px",
        ])
        cv2.imwrite(os.path.join(out_dir, f"{name}_corner_shift.jpg"), motion)

    return {
        "image": os.path.basename(path),
        "status": "ok",
        "width": w,
        "height": h,
        "err_no_dist_px": err_uncal,
        "err_with_dist_px": err_cal,
        "err_undistorted_image_px": err_undist_img,
        "mean_corner_shift_px": mean_shift,
        "max_corner_shift_px": max_shift,
    }


def summarize(rows):
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    summary = {
        "total": len(rows),
        "ok": len(ok_rows),
        "failed": len(rows) - len(ok_rows),
    }
    for key in (
        "err_no_dist_px",
        "err_with_dist_px",
        "err_undistorted_image_px",
        "mean_corner_shift_px",
        "max_corner_shift_px",
    ):
        vals = [r[key] for r in ok_rows if r.get(key) is not None]
        if vals:
            summary[key] = {
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "max": float(np.max(vals)),
            }
    if ok_rows:
        improvements = [
            r["err_no_dist_px"] - r["err_with_dist_px"]
            for r in ok_rows
            if r.get("err_no_dist_px") is not None and r.get("err_with_dist_px") is not None
        ]
        if improvements:
            summary["calibrated_error_reduction_px"] = {
                "mean": float(np.mean(improvements)),
                "median": float(np.median(improvements)),
                "max": float(np.max(improvements)),
            }
    return summary


def write_csv(path, rows):
    keys = [
        "image", "status", "width", "height", "err_no_dist_px",
        "err_with_dist_px", "err_undistorted_image_px",
        "mean_corner_shift_px", "max_corner_shift_px",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in keys})


def build_parser():
    parser = argparse.ArgumentParser(description="Compare undistortion effects")
    parser.add_argument("--images", default="data/calib/*.jpg", help="image glob or directory")
    parser.add_argument("--profile", default="camera_profiles/calib_000.json",
                        help="CameraProfile JSON")
    parser.add_argument("--pattern", type=parse_pattern, default=parse_pattern("9x6"))
    parser.add_argument("--square", type=float, default=0.020,
                        help="checkerboard square size in meters")
    parser.add_argument("--output-dir", default="data/undistort_compare")
    parser.add_argument("--no-images", action="store_true",
                        help="only write metrics, skip visualization images")
    return parser


def main():
    args = build_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    profile = CameraProfile.load(args.profile)
    paths = list_images(args.images)
    if not paths:
        raise SystemExit(f"No images found: {args.images}")

    objp = make_object_points(args.pattern, args.square)
    rows = [
        process_image(p, profile, args.pattern, objp, args.output_dir, not args.no_images)
        for p in paths
    ]
    summary = summarize(rows)

    csv_path = os.path.join(args.output_dir, "metrics.csv")
    json_path = os.path.join(args.output_dir, "summary.json")
    write_csv(csv_path, rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)

    print("=" * 64)
    print("  Undistortion comparison")
    print(f"  Images : {len(paths)}")
    print(f"  Profile: {args.profile}")
    print(f"  Output : {args.output_dir}")
    print("=" * 64)
    print(f"  OK     : {summary['ok']}/{summary['total']}")
    if summary["ok"]:
        no_dist = summary["err_no_dist_px"]["mean"]
        with_dist = summary["err_with_dist_px"]["mean"]
        shift = summary["mean_corner_shift_px"]["mean"]
        print(f"  Mean reprojection error, no distortion model : {no_dist:.4f} px")
        print(f"  Mean reprojection error, calibrated distortion: {with_dist:.4f} px")
        print(f"  Mean corner undistortion shift               : {shift:.2f} px")
        if "calibrated_error_reduction_px" in summary:
            red = summary["calibrated_error_reduction_px"]["mean"]
            print(f"  Mean error reduction                         : {red:.4f} px")
    print(f"  CSV    : {csv_path}")
    print(f"  JSON   : {json_path}")


if __name__ == "__main__":
    main()
