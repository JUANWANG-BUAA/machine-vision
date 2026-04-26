"""
多Tag 6DOF位姿终测 — Headless实时预览多个AprilTag的完整位姿。

用法:
  python multi_tag_pose.py --camera 0 --profile camera_profiles/cam_1920x1080.json
  python multi_tag_pose.py --camera 0 --raw-detect
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

from camera_profile import CameraProfile
from config import get_config
from vision.camera import UndistortCache, open_camera
from vision.detector import create_detector, detect_tag
from vision.pnp import solve_pose_stable, quat_to_euler_deg


def _status_line(text):
    sys.stdout.write(f"\r\033[K{text}")
    sys.stdout.flush()


def _info_line(text):
    sys.stdout.write(f"\r\033[K{text}\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description="Multi-tag 6DOF pose terminal monitor")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--profile", default="camera_profiles/cam_1920x1080.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--raw-detect", action="store_true")
    parser.add_argument("--status-interval", type=float, default=0.5,
                        help="刷新间隔秒（默认0.5）")
    args = parser.parse_args()

    cfg = get_config(args.config)

    # --- Profile ---
    if os.path.exists(args.profile):
        profile = CameraProfile.load(args.profile)
    else:
        _info_line(f"[WARN] Profile not found: {args.profile}, fallback to embedded params")
        profile = CameraProfile(
            name="embedded", K=cfg.camera.K,
            dist_coeffs=np.zeros(5, dtype=np.float64),
            image_width=cfg.camera.image_width,
            image_height=cfg.camera.image_height,
            reprojection_error_px=0.0, calibration_target={},
        )

    # --- Camera ---
    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    detector = create_detector(cfg, refine_subpix=True)
    tag_size = cfg.tag.size
    undistorter = UndistortCache(alpha=1.0)
    pnp_flag = cfg.algorithms.algorithms.get("pnp", {}).get("flags", "IPPE_SQUARE")

    last_time = time.time()
    last_status = 0.0
    fps = 0.0
    method_str = "raw+dist" if args.raw_detect else "undistorted"

    _info_line(f"Camera  : {args.camera}  {args.width}x{args.height}  [{method_str}]")
    _info_line(f"Profile : {args.profile}")
    _info_line(f"Tag size: {tag_size:.3f}m  PnP: {pnp_flag}  Ctrl+C to exit")
    _info_line(f"{'Tag':>4s} {'dist(m)':>8s}  {'tx':>7s}  {'ty':>7s}  {'tz':>7s}  {'roll°':>7s}  {'pitch°':>7s}  {'yaw°':>7s}  {'reproj':>6s}  | FPS")
    _info_line("-" * 96)

    prev_tag_count = 0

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
                proc, K = undistorter.apply(frame, raw_K, dc)
                dist_coeffs = None

            corners, ids = detect_tag(proc, detector=detector, config=cfg)
            tag_count = len(ids) if ids is not None else 0

            if now - last_status >= args.status_interval:
                # 清除上一批输出
                if prev_tag_count > 0:
                    sys.stdout.write(f"\033[{prev_tag_count}A\033[J")
                    sys.stdout.flush()

                if ids is not None and tag_count > 0:
                    for i in range(tag_count):
                        result = solve_pose_stable(
                            [corners[i]], K, tag_size,
                            dist_coeffs=dist_coeffs,
                            flag=pnp_flag, previous_pose=None,
                        )
                        dist = result["distance_m"]
                        rvec = result["rvec"]
                        tvec = result["tvec"]
                        reproj = result.get("reproj_err", 0.0)

                        roll, pitch, yaw = 0.0, 0.0, 0.0
                        if rvec is not None and result.get("quat"):
                            q = result["quat"]
                            roll, pitch, yaw = quat_to_euler_deg(q)

                        tx, ty, tz = tvec if tvec else (0, 0, 0)
                        tid = int(ids[i][0])

                        _info_line(
                            f"{tid:>4d} {dist:>8.4f}  {tx:>7.4f}  {ty:>7.4f}  {tz:>7.4f}  "
                            f"{roll:>7.1f}  {pitch:>7.1f}  {yaw:>7.1f}  {reproj:>6.2f}  | {fps:.1f}"
                        )
                else:
                    _info_line(f"{'(no tag detected)':>40s}  | {fps:.1f}")

                prev_tag_count = max(tag_count, 1)
                last_status = now

    except KeyboardInterrupt:
        sys.stdout.write("\n")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
