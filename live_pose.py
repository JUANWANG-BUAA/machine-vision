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

from config import get_config
from vision.camera import CameraSession, FpsCounter, open_camera
from vision.detector import create_detector, detect_tag
from vision.drawing import draw_axes, draw_text
from vision.pnp import (
    PoseSmoother,
    quat_to_euler_deg,
    quat_to_rvec,
    solve_pose_stable,
)

TAG_COLORS = [(0, 255, 0), (255, 255, 0), (0, 255, 255),
              (255, 0, 255), (255, 128, 0), (128, 255, 0)]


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
    session = CameraSession.from_profile(args.profile)
    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {args.camera}")

    os.makedirs(args.save_dir, exist_ok=True)
    detector = create_detector(cfg, refine_subpix=True)
    tag_size = cfg.tag.size
    saved = 0
    fps_counter = FpsCounter()
    smoother = PoseSmoother(alpha=max(0.0, min(1.0, args.smooth_alpha)))
    selected_tag_id = None  # None = auto-select closest
    show_all = False
    _held_count = 0

    print(f"Camera : {args.camera}")
    print(f"Profile: {session.name}")
    print(f"Tag    : {cfg.tag.family_name}, size={tag_size:.4f} m")
    print(f"Mode   : {'raw detect + distCoeffs PnP' if args.raw_detect else 'undistort frame + zero-dist PnP'}")
    print(f"PnP    : {args.pnp_flag}, smooth alpha={args.smooth_alpha}")
    print("Keys   : 0-9=lock tag ID  a=show all  d/BS=auto  s=save  q/ESC=quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            fps = fps_counter.update()
            proc, K, dist_coeffs = session.prepare(frame, raw_detect=args.raw_detect)

            corners, ids = detect_tag(proc, detector=detector, config=cfg)
            display = proc.copy()
            n_tags = len(ids) if ids is not None else 0

            if n_tags > 0:
                # Quick distance estimates for all tags
                ids_flat = [int(ids[i][0]) for i in range(n_tags)]
                tag_dists = []
                for i in range(n_tags):
                    quick = solve_pose_stable([corners[i]], K, tag_size, dist_coeffs,
                                              flag="HOMOGRAPHY")
                    tag_dists.append(quick.get("distance_m", float("inf")))

                # Resolve which tag to target
                if selected_tag_id is not None and selected_tag_id in ids_flat:
                    target_idx = ids_flat.index(selected_tag_id)
                else:
                    target_idx = int(np.argmin(tag_dists))
                    selected_tag_id = ids_flat[target_idx]

                # Full solve for selected tag
                res = solve_pose_stable(
                    [corners[target_idx]], K, tag_size, dist_coeffs,
                    previous_pose=smoother.previous_pose,
                    flag=args.pnp_flag,
                    max_rot_jump=args.max_rot_jump,
                    max_trans_jump=args.max_trans_jump,
                    held_count=_held_count,
                )
                _held_count = res.get("held_count", 0)

                # Draw all tags: corners + ID, axes only for selected (or all)
                draw_indices = range(n_tags) if show_all else [target_idx]
                for i in range(n_tags):
                    c = corners[i].reshape(4, 2).astype(np.int32)
                    tid = ids_flat[i]
                    color = TAG_COLORS[tid % len(TAG_COLORS)]
                    cv2.polylines(display, [c], True, color, 2)
                    cv2.putText(display, f"ID:{tid}", (c[0][0], c[0][1] - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                for i in draw_indices:
                    tag_res = solve_pose_stable([corners[i]], K, tag_size, dist_coeffs,
                                                 flag="HOMOGRAPHY")
                    if tag_res.get("rvec") is not None:
                        rv = np.array(tag_res["rvec"], dtype=np.float64).reshape(3, 1)
                        tv = np.array(tag_res["tvec"], dtype=np.float64).reshape(3, 1)
                        draw_axes(display, rv, tv, K, dist_coeffs, tag_size)

                if res["distance_m"] is not None:
                    quat, tvec = smoother.update(res["quat"], res["tvec"])
                    rvec = quat_to_rvec(quat)
                    tx, ty, tz = tvec.flatten()
                    qw, qx, qy, qz = quat
                    roll, pitch, yaw = quat_to_euler_deg(quat)
                    mode_tags = f" ({n_tags} tags)" if n_tags > 1 else ""
                    display = draw_text(display, [
                        f"{'HOLDING' if res.get('held') else 'DETECTED'} id={selected_tag_id}{mode_tags}"
                        + (" [ALL]" if show_all else ""),
                        f"distance euclidean: {res['distance_m']:.3f} m",
                        f"distance smoothed : {float(np.linalg.norm(tvec)):.3f} m",
                        f"tvec: x={tx:.3f} y={ty:.3f} z={tz:.3f} m",
                        f"quat wxyz: {qw:.3f} {qx:.3f} {qy:.3f} {qz:.3f}",
                        f"euler: roll={roll:.1f} pitch={pitch:.1f} yaw={yaw:.1f} deg",
                        f"reproj: {res.get('reproj_err', 0):.3f}px candidates: {res.get('candidates', 1)}",
                        f"jump: rot={res.get('jump_rot_deg', 0):.1f}deg trans={res.get('jump_trans_m', 0):.3f}m",
                        f"mode: {'raw' if args.raw_detect else 'undistorted'} / {args.pnp_flag}  fps: {fps:.1f}",
                    ], ok=True)
                else:
                    smoother.reset()
                    display = draw_text(display, ["DETECTED but PnP failed", f"fps: {fps:.1f}"], ok=False)
            else:
                smoother.reset()
                selected_tag_id = None
                show_all = False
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
            elif ord("0") <= key <= ord("9"):
                tid = key - ord("0")
                if n_tags > 0 and tid in ids_flat:
                    selected_tag_id = tid
                    show_all = False
                    smoother.reset()
            elif key in (ord("a"), ord("A")):
                show_all = not show_all
                if show_all:
                    selected_tag_id = None
            elif key in (8, ord("d"), ord("D")):  # Backspace or 'd' → back to auto
                selected_tag_id = None
                show_all = False
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
