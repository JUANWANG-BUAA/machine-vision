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
import time

import cv2
import numpy as np

from config import get_config
from vision.camera import CameraSession, FpsCounter, open_camera
from vision.detector import create_detector, detect_tag
from vision.drawing import draw_axes, draw_text
from vision.geometry import dist_coeffs_array, tag_object_points
from vision.pnp import PNP_FLAGS


def ray_plane_intersection(uv, K, rvec, tvec):
    """Ray from camera center through pixel uv, intersected with the tag plane.

    Tag plane: defined by origin = tvec (tag center in camera frame),
               normal = R[:, 2] (Z axis of tag = last column of R).

    Returns 3D point in camera frame, or None if ray is parallel to plane.
    """
    R, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float64).reshape(3, 1))
    t = np.array(tvec, dtype=np.float64).reshape(3)

    # Ray direction: K⁻¹ @ [u, v, 1]ᵀ  (in camera frame)
    K_inv = np.linalg.inv(K)
    ray_dir = K_inv @ np.array([uv[0], uv[1], 1.0], dtype=np.float64)
    ray_dir = ray_dir / np.linalg.norm(ray_dir)

    # Tag plane: normal n = R[:, 2], point on plane = t
    n = R[:, 2]
    denom = float(np.dot(ray_dir, n))

    if abs(denom) < 1e-9:
        return None  # ray parallel to plane

    # Camera center is at (0,0,0). Ray: origin + s * dir, s >= 0.
    # Plane eq: n · P = n · t
    # n · (s * dir) = n · t  =>  s = (n · t) / (n · dir)
    s = float(np.dot(t, n)) / denom
    if s <= 0:
        return None  # intersection behind camera

    return ray_dir * s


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


def main():
    parser = argparse.ArgumentParser(description="Measure distances on AprilTag plane")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--profile", default="camera_profiles/cam_1920x1080.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--save-dir", default="data/plane_measure")
    parser.add_argument("--pnp-flag", default="IPPE_SQUARE",
                        choices=["ITERATIVE", "P3P", "AP3P", "IPPE", "IPPE_SQUARE", "SQPNP"])
    parser.add_argument("--raw-detect", action="store_true",
                        help="detect on raw distorted frames instead of undistorted")
    args = parser.parse_args()

    cfg = get_config(args.config)
    session = CameraSession.from_profile(args.profile)
    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    os.makedirs(args.save_dir, exist_ok=True)
    detector = create_detector(cfg, refine_subpix=True)
    tag_size = cfg.tag.size
    measurer = CoplanarMeasurer()
    saved = 0
    fps = 0.0
    fps_counter = FpsCounter()
    selected_tag_id = None  # None = auto-select closest
    show_all = False

    mouse_state = {"pending_click": None, "action": None}
    cv2.namedWindow("Measure on Plane")
    cv2.setMouseCallback("Measure on Plane", on_mouse, mouse_state)

    pnp_flag = PNP_FLAGS.get(args.pnp_flag, cv2.SOLVEPNP_IPPE_SQUARE)

    print(f"Camera  : {args.camera}")
    print(f"Profile : {session.name}")
    print(f"Tag size: {tag_size:.4f} m")
    print(f"PnP flag: {args.pnp_flag}")
    print(f"Mode    : {'raw detect' if args.raw_detect else 'undistort frame'}")
    print()
    print("Controls:")
    print("  left click    select point on tag plane")
    print("  right click   remove last point")
    print("  0-9           lock to tag ID  a=show all  d/BS=auto")
    print("  r             reset all points")
    print("  s             save frame")
    print("  q / ESC       quit")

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
            tag_found = n_tags > 0
            tag_pose = None
            target_tag_id = None

            if tag_found:
                ids_flat = [int(ids[i][0]) for i in range(n_tags)]
                # Quick distance estimates for target selection
                tag_dists = []
                for i in range(n_tags):
                    quick = cv2.solvePnP(tag_object_points(tag_size),
                                         corners[i].reshape(4, 2).astype(np.float64),
                                         K, dist_coeffs_array(dist_coeffs),
                                         flags=cv2.SOLVEPNP_IPPE_SQUARE)
                    if quick[0]:
                        tag_dists.append(float(np.linalg.norm(quick[2])))
                    else:
                        tag_dists.append(float("inf"))

                # Resolve target
                if selected_tag_id is not None and selected_tag_id in ids_flat:
                    target_idx = ids_flat.index(selected_tag_id)
                else:
                    target_idx = int(np.argmin(tag_dists))
                    selected_tag_id = ids_flat[target_idx]
                target_tag_id = selected_tag_id

                # Draw all tags
                cv2.aruco.drawDetectedMarkers(display, corners, ids)
                # Full PnP for selected tag to build measurement plane
                img_points = corners[target_idx].reshape(4, 2).astype(np.float64)
                dc = dist_coeffs_array(dist_coeffs)
                ok_pnp, rvec, tvec = cv2.solvePnP(
                    tag_object_points(tag_size), img_points, K, dc, flags=pnp_flag)
                if ok_pnp and float(np.linalg.norm(tvec)) > 0:
                    tag_pose = (rvec, tvec)
                    draw_axes(display, rvec, tvec, K, dist_coeffs, tag_size,
                              thickness=2, label_offset=(4, -4))

            # Handle mouse clicks
            if mouse_state.get("action") == "clear_last":
                measurer.clear_last()
                mouse_state["action"] = None

            if mouse_state.get("pending_click") is not None:
                uv = mouse_state["pending_click"]
                mouse_state["pending_click"] = None
                if tag_pose is not None:
                    rvec, tvec = tag_pose
                    success = measurer.add_click(uv, K, rvec, tvec)
                    if not success:
                        print("  Click rejected (ray parallel to plane or behind camera)")

            measurer.draw(display)

            # Build info text
            lines = []
            if tag_found:
                dist_pnp = float(np.linalg.norm(tvec)) if tag_pose else 0
                mode_tag = f" [{n_tags}t]" if n_tags > 1 else ""
                lines.append(f"TAG id={target_tag_id}{mode_tag}  dist={dist_pnp:.4f}m")
            else:
                lines.append("NO TAG - show the AprilTag to the camera")

            latest = measurer.latest_distance_mm()
            total = measurer.total_distance_mm()
            n_pts = len(measurer.points_2d)
            if n_pts >= 2:
                lines.append(f"Points: {n_pts}  last segment: {latest:.1f}mm  total span: {total:.1f}mm")
            elif n_pts == 1:
                lines.append(f"Points: {n_pts}  click second point to measure")
            else:
                lines.append("Click two points on the same plane as the tag")

            lines.append(f"fps: {fps:.1f}  mode: {'raw' if args.raw_detect else 'undistorted'}")
            draw_text(display, lines, ok=tag_found, font_scale=0.60,
                      line_step=26, copy=False)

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
            elif ord("0") <= key <= ord("9"):
                tid = key - ord("0")
                if tag_found and tid in ids_flat:
                    selected_tag_id = tid
                    show_all = False
            elif key in (ord("a"), ord("A")):
                show_all = not show_all
                if show_all:
                    selected_tag_id = None
            elif key in (8, ord("d"), ord("D")):
                selected_tag_id = None
                show_all = False
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
