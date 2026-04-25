"""
实时测距脚本 — 显示 PnP 距离 + 线性回归校正值
默认先对每帧做去畸变再检测，精度更高。
按 s 保存当前帧到 data/real_measure/
按 q/ESC 退出
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from camera_profile import CameraProfile
from config import get_config


def create_detector(config):
    dictionary = cv2.aruco.getPredefinedDictionary(config.tag.family)
    params = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


def measure_pnp(corners, K, tag_size, dist_coeffs=None):
    obj_points = np.array([
        [-tag_size/2,  tag_size/2, 0],
        [ tag_size/2,  tag_size/2, 0],
        [ tag_size/2, -tag_size/2, 0],
        [-tag_size/2, -tag_size/2, 0],
    ], dtype=np.float64)
    img_points = corners[0].reshape(4, 2).astype(np.float64)
    dc = np.array(dist_coeffs, dtype=np.float64) if dist_coeffs else None
    ok, rvec, tvec = cv2.solvePnP(
        obj_points, img_points, K, dc, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None, None
    return float(np.linalg.norm(tvec)), rvec, tvec


def draw_overlay(img, raw_dist, corrected_dist, tag_id, fps, has_tag,
                 using_regression, method_str):
    display = img.copy()
    if has_tag:
        lines = [
            f"Tag ID: {tag_id}",
            f"PnP raw    : {raw_dist:.3f} m",
        ]
        if using_regression:
            lines.append(f"Corrected  : {corrected_dist:.3f} m")
        lines.append(f"FPS: {fps:.1f}  [{method_str}]")
        lines.append("s=save  q=quit")
        color = (40, 220, 40)
    else:
        lines = ["No AprilTag detected", f"FPS: {fps:.1f}  [{method_str}]", "q=quit"]
        color = (40, 40, 220)

    x, y = 14, 28
    for i, line in enumerate(lines):
        cv2.putText(display, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(display, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    color if i == 0 else (255, 255, 255), 2, cv2.LINE_AA)
        y += 30
    return display


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main():
    parser = argparse.ArgumentParser(description="Real-time AprilTag distance measurement")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--profile", default="camera_profiles/cam_1920x1080.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--regression", default="data/results/real_distance/linear_regression.json",
                        help="regression coefs JSON; 'none' to disable")
    parser.add_argument("--save-dir", default="data/real_measure")
    parser.add_argument("--raw-detect", action="store_true",
                        help="在原始畸变图像上检测（默认先去畸变）")
    args = parser.parse_args()

    cfg = get_config(args.config)
    cfg._raw["camera_profile"] = args.profile
    profile = CameraProfile.load(args.profile)

    # Load regression
    use_regression = False
    slope, intercept = 1.0, 0.0
    if args.regression.lower() != "none":
        try:
            with open(args.regression) as f:
                reg = json.load(f)
            slope = reg["slope"]
            intercept = reg["intercept_m"]
            use_regression = True
            print(f"Regression: corrected = (measured - {intercept:.4f}) / {slope:.4f}")
        except (FileNotFoundError, KeyError) as e:
            print(f"Warning: {e}, running without correction")

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    os.makedirs(args.save_dir, exist_ok=True)
    detector = create_detector(cfg)
    tag_size = cfg.tag.size
    new_K_cache = None
    saved = 0
    last_time = time.time()
    fps = 0.0

    method_str = "raw+dist" if args.raw_detect else "undistorted"
    print(f"Camera  : {args.camera}  {args.width}x{args.height}")
    print(f"Profile : {args.profile}")
    print(f"Tag     : {cfg.tag.family_name} size={tag_size:.3f}m")
    print(f"Mode    : {method_str}")
    print(f"Save    : {args.save_dir}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            h, w = frame.shape[:2]
            raw_K = profile.get_scaled_K(w, h)
            dc = profile.dist_coeffs

            if args.raw_detect:
                proc = frame
                K = raw_K
                dist_coeffs = dc
            else:
                # 先去畸变：每帧用 undistort
                if new_K_cache is None:
                    new_K_cache, _ = cv2.getOptimalNewCameraMatrix(
                        raw_K, np.array(dc, dtype=np.float64), (w, h),
                        alpha=1.0, newImgSize=(w, h)
                    )
                proc = cv2.undistort(
                    frame, raw_K, np.array(dc, dtype=np.float64), None, new_K_cache
                )
                K = new_K_cache
                dist_coeffs = None

            gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)

            raw_dist = corrected_dist = None
            tag_id = None

            if ids is not None and len(ids) > 0:
                tag_id = int(ids[0][0])
                raw_dist, _, _ = measure_pnp(corners, K, tag_size, dist_coeffs)
                cv2.aruco.drawDetectedMarkers(proc, corners, ids)
                if raw_dist is not None:
                    corrected_dist = (raw_dist - intercept) / slope if use_regression else raw_dist

            display = draw_overlay(proc, raw_dist or 0, corrected_dist or 0,
                                   tag_id or 0, fps, ids is not None,
                                   use_regression, method_str)
            cv2.imshow("Live Distance Measurement", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s") and ids is not None:
                path = os.path.join(args.save_dir, f"measure_{saved:03d}_raw{raw_dist:.3f}m.jpg")
                cv2.imwrite(path, frame)
                print(f"Saved: {path}")
                saved += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
