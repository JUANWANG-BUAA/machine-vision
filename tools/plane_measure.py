"""
Measure physical distance between points on the AprilTag plane.

Click two points on screen → get real-world 3D distance in meters.

Controls:
  left click    select point
  right click   clear current selection
  r             reset all points
  s             save frame
  q / ESC       quit
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

# Allow running as `python tools/plane_measure.py` from the repo root.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from calib.profile import CameraProfile
from vision.camera import UndistortCache, open_camera
from vision.detector import create_aruco_detector, detect_tags
from vision.drawing import draw_axes, draw_text
from vision.geometry import ray_plane_intersection
from vision.pnp import solve_tag_pnp


def point_distance_3d(p1, p2):
    return float(np.linalg.norm(p1 - p2))


class CoplanarMeasurer:
    def __init__(self):
        self.points_2d = []   # list of (u, v) in image coords
        self.points_3d = []   # list of (x, y, z) in camera frame
        self.distances_mm = []  # pairwise distances

    def add_click(self, uv, K, rvec, tvec):
        pt_3d = ray_plane_intersection(uv, K, rvec, tvec)
        if pt_3d is None:
            return False
        self.points_2d.append(uv)
        self.points_3d.append(pt_3d)
        self._recalc()
        return True

    def clear_last(self):
        if self.points_2d:
            self.points_2d.pop()
            self.points_3d.pop()
            self._recalc()

    def reset(self):
        self.points_2d.clear()
        self.points_3d.clear()
        self.distances_mm.clear()

    def _recalc(self):
        if len(self.points_3d) >= 2:
            self.distances_mm = [
                point_distance_3d(self.points_3d[i], self.points_3d[i + 1]) * 1000.0
                for i in range(len(self.points_3d) - 1)
            ]
        else:
            self.distances_mm = []

    def latest_distance_mm(self):
        return self.distances_mm[-1] if self.distances_mm else None

    def total_distance_mm(self):
        """Total length from first to last point along the path."""
        if len(self.points_3d) >= 2:
            return point_distance_3d(self.points_3d[0], self.points_3d[-1]) * 1000.0
        return None

    def draw(self, img):
        n = len(self.points_2d)
        for i, pt in enumerate(self.points_2d):
            color = (0, 255, 255) if i < n - 1 else (0, 255, 0)
            cv2.circle(img, pt, 6, color, -1)
            cv2.circle(img, pt, 8, (255, 255, 255), 1)
            label = f"P{i}" if i != n - 1 else f"P{i} (last)"
            cv2.putText(img, label, (pt[0] + 12, pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        for i in range(n - 1):
            cv2.line(img, self.points_2d[i], self.points_2d[i + 1],
                     (0, 255, 255), 2, cv2.LINE_AA)
            # Label distance on the line
            mid = ((self.points_2d[i][0] + self.points_2d[i + 1][0]) // 2,
                   (self.points_2d[i][1] + self.points_2d[i + 1][1]) // 2 + 5)
            cv2.putText(img, f"{self.distances_mm[i]:.1f}mm", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        if n >= 2:
            total = self.total_distance_mm()
            p0 = self.points_2d[0]
            pn = self.points_2d[-1]
            mid = ((p0[0] + pn[0]) // 2, (p0[1] + pn[1]) // 2 - 12)
            cv2.putText(img, f"total: {total:.1f}mm", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.line(img, p0, pn, (0, 255, 0), 1, cv2.LINE_AA)


def on_mouse(event, x, y, flags, param):
    state = param
    if event == cv2.EVENT_LBUTTONDOWN:
        state["pending_click"] = (x, y)
    elif event == cv2.EVENT_RBUTTONDOWN:
        state["action"] = "clear_last"


def process_frame(frame, profile, detector, tag_size, pnp_flag="IPPE_SQUARE",
                  preprocess="bilateral", raw_detect=False, undistorter=None,
                  measurer=None, mouse_state=None, fps=0.0):
    """Process one frame: rectify, detect the tag, solve pose, draw overlay.

    Applies any pending mouse click in mouse_state to the measurer, then
    renders markers, axes, measurement points and the info text.

    Args:
        frame: raw BGR frame.
        profile: CameraProfile used for K scaling and distortion coeffs.
        detector: ArUco detector from create_aruco_detector.
        tag_size: tag edge length in meters.
        pnp_flag: PnP flag name (see vision.pnp.PNP_FLAGS).
        preprocess: detection preprocessing method name.
        raw_detect: detect on the raw distorted frame instead of the
                    undistorted one.
        undistorter: UndistortCache (created when None and needed).
        measurer: CoplanarMeasurer holding clicked points.
        mouse_state: dict with pending_click/action entries.
        fps: current FPS value for the info text.

    Returns:
        (display, tag_found): annotated image and whether a tag pose was
        solved this frame.
    """
    h, w = frame.shape[:2]
    raw_K = profile.get_scaled_K(w, h)
    raw_dist_coeffs = profile.dist_coeffs

    if raw_detect:
        proc = frame
        K = raw_K
        dist_coeffs = raw_dist_coeffs
    else:
        if undistorter is None:
            undistorter = UndistortCache(alpha=1.0)
        proc, K = undistorter.apply(frame, raw_K, raw_dist_coeffs)
        dist_coeffs = None

    corners, ids, _ = detect_tags(proc, detector, preprocess=preprocess)
    display = proc.copy()

    tag_found = ids is not None and len(ids) > 0
    tag_pose = None

    if tag_found:
        cv2.aruco.drawDetectedMarkers(display, corners, ids)
        res = solve_tag_pnp(corners, K, tag_size,
                            dist_coeffs=dist_coeffs, flags=pnp_flag)
        if res["error"] is None and res["distance_m"] > 0:
            rvec, tvec = res["rvec"], res["tvec"]
            tag_pose = (rvec, tvec)
            draw_axes(display, rvec, tvec, K, dist_coeffs, tag_size,
                      thickness=2, label_offset=(4, -4))

    # Handle mouse clicks
    if mouse_state is not None:
        if mouse_state.get("action") == "clear_last":
            if measurer is not None:
                measurer.clear_last()
            mouse_state["action"] = None

        if mouse_state.get("pending_click") is not None:
            uv = mouse_state["pending_click"]
            mouse_state["pending_click"] = None
            if tag_pose is not None and measurer is not None:
                rvec, tvec = tag_pose
                success = measurer.add_click(uv, K, rvec, tvec)
                if not success:
                    print("  Click rejected (ray parallel to plane or behind camera)")

    if measurer is not None:
        measurer.draw(display)

    # Build info text
    lines = []
    if tag_found:
        dist_pnp = float(np.linalg.norm(tvec)) if tag_pose else 0
        lines.append(f"TAG id={int(ids[0][0])}  dist={dist_pnp:.4f}m")
    else:
        lines.append("NO TAG - show the AprilTag to the camera")

    if measurer is not None:
        latest = measurer.latest_distance_mm()
        total = measurer.total_distance_mm()
        n_pts = len(measurer.points_2d)
        if n_pts >= 2:
            lines.append(f"Points: {n_pts}  last segment: {latest:.1f}mm  total span: {total:.1f}mm")
        elif n_pts == 1:
            lines.append(f"Points: {n_pts}  click second point to measure")
        else:
            lines.append("Click two points on the same plane as the tag")

    lines.append(f"fps: {fps:.1f}  mode: {'raw' if raw_detect else 'undistorted'}")
    draw_text(display, lines, ok=tag_found, font_scale=0.60,
              line_step=26, copy=False)

    return display, tag_found


def build_parser():
    parser = argparse.ArgumentParser(description="Measure distances on AprilTag plane")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--profile", required=True,
                        help="CameraProfile JSON (required)")
    parser.add_argument("--tag-size", type=float, default=0.1,
                        help="tag edge length in meters (default: 0.1)")
    parser.add_argument("--family", default="tag36h11",
                        help="tag family name, e.g. tag36h11 (default: tag36h11)")
    parser.add_argument("--preprocess", default="bilateral",
                        choices=["none", "bilateral", "gaussian", "median"],
                        help="detection preprocessing (default: bilateral)")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--save-dir", default="data/plane_measure")
    parser.add_argument("--pnp-flag", default="IPPE_SQUARE",
                        choices=["ITERATIVE", "P3P", "AP3P", "IPPE", "IPPE_SQUARE", "SQPNP"])
    parser.add_argument("--raw-detect", action="store_true",
                        help="detect on raw distorted frames instead of undistorted")
    return parser


def main():
    args = build_parser().parse_args()

    profile = CameraProfile.load(args.profile)
    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    os.makedirs(args.save_dir, exist_ok=True)
    detector = create_aruco_detector(args.family, corner_refine=True)
    tag_size = args.tag_size
    measurer = CoplanarMeasurer()
    saved = 0
    last_time = time.time()
    fps = 0.0
    undistorter = UndistortCache(alpha=1.0)

    mouse_state = {"pending_click": None, "action": None}
    cv2.namedWindow("Measure on Plane")
    cv2.setMouseCallback("Measure on Plane", on_mouse, mouse_state)

    print(f"Camera  : {args.camera}")
    print(f"Profile : {args.profile}")
    print(f"Tag size: {tag_size:.4f} m")
    print(f"Family  : {args.family}")
    print(f"PnP flag: {args.pnp_flag}")
    print(f"Mode    : {'raw detect' if args.raw_detect else 'undistort frame'}")
    print()
    print("Controls:")
    print("  left click   select point on tag plane")
    print("  right click  remove last point")
    print("  r            reset all points")
    print("  s            save frame")
    print("  q / ESC      quit")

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

            display, _ = process_frame(
                frame, profile, detector, tag_size,
                pnp_flag=args.pnp_flag, preprocess=args.preprocess,
                raw_detect=args.raw_detect, undistorter=undistorter,
                measurer=measurer, mouse_state=mouse_state, fps=fps)

            cv2.imshow("Measure on Plane", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("r"):
                measurer.reset()
            if key == ord("s"):
                path = os.path.join(args.save_dir, f"plane_{saved:03d}.jpg")
                cv2.imwrite(path, frame)
                print(f"Saved {path}")
                saved += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
