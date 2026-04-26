"""
Live AprilTag pose preview using a calibrated camera profile.

Controls:
  s        save current frame
  q / ESC  quit
"""

import argparse
import os
import time

import cv2
import numpy as np

from camera_profile import CameraProfile
from config import get_config
from vision.camera import UndistortCache, open_camera
from vision.detector import create_detector, detect_tag
from vision.drawing import draw_axes, draw_text
from vision.pnp import (
    PoseSmoother,
    quat_to_euler_deg,
    quat_to_rvec,
    solve_pose_stable,
)


def build_parser():
    parser = argparse.ArgumentParser(description="Live AprilTag pose preview")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--profile", default="camera_profiles/cam_1920x1080.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--save-dir", default="data/real")
    parser.add_argument("--raw-detect", action="store_true",
                        help="detect on raw distorted frames; default detects on undistorted frames")
    parser.add_argument("--pnp-flag", default="IPPE_SQUARE",
                        choices=["ITERATIVE", "P3P", "AP3P", "IPPE", "IPPE_SQUARE", "SQPNP"])
    parser.add_argument("--smooth-alpha", type=float, default=0.25,
                        help="pose smoothing factor; 1 disables smoothing")
    parser.add_argument("--max-rot-jump", type=float, default=35.0,
                        help="hold previous pose if candidate rotates more than this many degrees")
    parser.add_argument("--max-trans-jump", type=float, default=0.15,
                        help="hold previous pose if candidate translates more than this many meters")
    return parser


def main():
    args = build_parser().parse_args()
    cfg = get_config(args.config)
    profile = CameraProfile.load(args.profile)
    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {args.camera}")

    os.makedirs(args.save_dir, exist_ok=True)
    detector = create_detector(cfg, refine_subpix=True)
    tag_size = cfg.tag.size
    raw_dist_coeffs = profile.dist_coeffs
    saved = 0
    last_time = time.time()
    fps = 0.0
    smoother = PoseSmoother(alpha=max(0.0, min(1.0, args.smooth_alpha)))
    undistorter = UndistortCache(alpha=1.0)

    print(f"Camera : {args.camera}")
    print(f"Profile: {args.profile}")
    print(f"Tag    : {cfg.tag.family_name}, size={tag_size:.4f} m")
    print(f"Mode   : {'raw detect + distCoeffs PnP' if args.raw_detect else 'undistort frame + zero-dist PnP'}")
    print(f"PnP    : {args.pnp_flag}, smooth alpha={args.smooth_alpha}")
    print("Keys   : s save, q/ESC quit")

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
            if args.raw_detect:
                proc = frame
                K = raw_K
                dist_coeffs = raw_dist_coeffs
            else:
                proc, K = undistorter.apply(frame, raw_K, raw_dist_coeffs)
                dist_coeffs = None

            corners, ids = detect_tag(proc, detector=detector, config=cfg)

            display = proc.copy()
            if ids is not None and len(ids) > 0:
                cv2.aruco.drawDetectedMarkers(display, corners, ids)
                res = solve_pose_stable(
                    corners, K, tag_size, dist_coeffs,
                    previous_pose=smoother.previous_pose,
                    flag=args.pnp_flag,
                    max_rot_jump=args.max_rot_jump,
                    max_trans_jump=args.max_trans_jump,
                )
                if res["distance_m"] is not None:
                    quat, tvec = smoother.update(res["quat"], res["tvec"])
                    rvec = quat_to_rvec(quat)
                    tx, ty, tz = tvec.flatten()
                    qw, qx, qy, qz = quat
                    roll, pitch, yaw = quat_to_euler_deg(quat)
                    draw_axes(display, rvec, tvec, K, dist_coeffs, tag_size)
                    display = draw_text(display, [
                        f"{'HOLDING previous pose' if res.get('held') else f'DETECTED id={int(ids[0][0])}'}",
                        f"distance euclidean: {res['distance_m']:.3f} m",
                        f"distance smoothed : {float(np.linalg.norm(tvec)):.3f} m",
                        f"tvec: x={tx:.3f} y={ty:.3f} z={tz:.3f} m",
                        f"quat wxyz: {qw:.3f} {qx:.3f} {qy:.3f} {qz:.3f}",
                        f"euler from quat: roll={roll:.1f} pitch={pitch:.1f} yaw={yaw:.1f} deg",
                        f"reproj: {res.get('reproj_err', 0):.3f}px candidates: {res.get('candidates', 1)}",
                        f"jump: rot={res.get('jump_rot_deg', 0):.1f}deg trans={res.get('jump_trans_m', 0):.3f}m",
                        f"mode: {'raw' if args.raw_detect else 'undistorted'} / {args.pnp_flag}",
                        f"fps: {fps:.1f}",
                    ], ok=True)
                else:
                    smoother.reset()
                    display = draw_text(display, ["DETECTED but PnP failed", f"fps: {fps:.1f}"], ok=False)
            else:
                smoother.reset()
                display = draw_text(display, [
                    "NO TAG",
                    "Move AprilTag into view; avoid glare/blur",
                    f"mode: {'raw' if args.raw_detect else 'undistorted'} / {args.pnp_flag}",
                    f"fps: {fps:.1f}",
                ], ok=False)

            cv2.imshow("Live AprilTag Pose", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                path = os.path.join(args.save_dir, f"tag_live_{saved:03d}.jpg")
                cv2.imwrite(path, frame)
                print(f"Saved {path}")
                saved += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
