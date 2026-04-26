"""
一键拍照 + 测距。打开摄像头 → 拍一张 → 输出距离 → 退出。

用法:
  python snap_measure.py
  python snap_measure.py --camera 0 --profile camera_profiles/cam_1920x1080.json
  python snap_measure.py --profile cam_1920x1080.json --save shot.jpg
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
from vision.pnp import solve_pose_stable


def main():
    parser = argparse.ArgumentParser(description="One-shot camera capture + distance measurement")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--profile", default="camera_profiles/cam_1920x1080.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--save", default=None, help="save captured frame to this path")
    parser.add_argument("--raw-detect", action="store_true")
    parser.add_argument("--warmup", type=int, default=5,
                        help="discard first N frames for auto-exposure to settle (default 5)")
    args = parser.parse_args()

    cfg = get_config(args.config)

    # --- Profile ---
    if os.path.exists(args.profile):
        profile = CameraProfile.load(args.profile)
    else:
        print(f"[WARN] Profile not found: {args.profile}, using embedded camera params")
        profile = CameraProfile(
            name="embedded",
            K=np.array([[cfg.camera.fx, 0, cfg.camera.cx],
                        [0, cfg.camera.fy, cfg.camera.cy],
                        [0, 0, 1]], dtype=np.float64),
            dist_coeffs=np.zeros(5, dtype=np.float64),
            image_width=cfg.camera.image_width,
            image_height=cfg.camera.image_height,
            reprojection_error_px=0.0,
            calibration_target={},
        )

    # --- 摄像头 ---
    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Cannot open camera {args.camera}")

    detector = create_detector(cfg, refine_subpix=True)
    tag_size = cfg.tag.size
    undistorter = UndistortCache(alpha=1.0)

    # 预热：丢弃前 N 帧让自动曝光稳定
    for _ in range(args.warmup):
        cap.read()

    # 正式抓一帧
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("ERROR: Failed to read frame from camera")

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

    t0 = time.perf_counter()
    corners, ids = detect_tag(proc, detector=detector, config=cfg)
    dt = time.perf_counter() - t0

    if ids is None or len(ids) == 0:
        print("No AprilTag detected.")
        if args.save:
            cv2.imwrite(args.save, frame)
            print(f"Frame saved to: {args.save}")
        sys.exit(1)

    tag_id = int(ids[0][0])
    pnp_flag = cfg.algorithms.algorithms.get("pnp", {}).get("flags", "IPPE_SQUARE")
    pnp_result = solve_pose_stable(corners, K, tag_size,
                                    dist_coeffs=dist_coeffs,
                                    flag=pnp_flag, previous_pose=None)
    raw_dist = pnp_result["distance_m"]
    rvec = pnp_result.get("rvec")
    tvec = pnp_result.get("tvec")

    # 可选：保存
    if args.save:
        cv2.imwrite(args.save, frame)
        print(f"Frame saved to: {args.save}")

    # 输出
    print(f" Tag ID   : {tag_id}")
    print(f" Distance : {raw_dist:.4f} m")
    if rvec is not None and tvec is not None:
        tv = np.asarray(tvec)
        print(f" tvec     : x={tv[0]:.4f}  y={tv[1]:.4f}  z={tv[2]:.4f} m")
        rv = np.degrees(np.asarray(rvec))
        print(f" rvec (°) : {rv[0]:.2f}  {rv[1]:.2f}  {rv[2]:.2f}")
    print(f" Detect   : {dt*1000:.1f} ms")
    print(f" OK")


if __name__ == "__main__":
    main()
