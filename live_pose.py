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
from measure import measure_pnp


OBJ_POINTS_CACHE = {}


def create_detector(config=None):
    cfg = config or get_config()
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.tag.family)
    params = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect_tag(image, detector, config):
    filtered = image
    method = config.detection.preprocess
    if method == "bilateral":
        filtered = cv2.bilateralFilter(image, 9, 75, 75)
    elif method == "gaussian":
        filtered = cv2.GaussianBlur(image, (5, 5), 0)
    elif method == "median":
        filtered = cv2.medianBlur(image, 5)
    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    return corners, ids


def rvec_to_quat(rvec):
    R, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float64).reshape(3, 1))
    trace = np.trace(R)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        idx = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if idx == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif idx == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z], dtype=np.float64))


def quat_to_rvec(q):
    q = quat_normalize(q)
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    rvec, _ = cv2.Rodrigues(R)
    return rvec


def quat_to_euler_deg(q):
    q = quat_normalize(q)
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.degrees(np.arctan2(sinr_cosp, cosr_cosp))

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = np.degrees(np.copysign(np.pi / 2.0, sinp))
    else:
        pitch = np.degrees(np.arcsin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.degrees(np.arctan2(siny_cosp, cosy_cosp))
    return float(roll), float(pitch), float(yaw)


def quat_normalize(q):
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def quat_align(q, reference):
    if reference is not None and float(np.dot(q, reference)) < 0:
        return -q
    return q


def quat_angle_deg(q1, q2):
    q1 = quat_normalize(q1)
    q2 = quat_normalize(q2)
    dot = abs(float(np.dot(q1, q2)))
    dot = np.clip(dot, -1.0, 1.0)
    return float(np.degrees(2.0 * np.arccos(dot)))


def quat_lerp(q_prev, q_new, alpha):
    q_new = quat_align(quat_normalize(q_new), q_prev)
    return quat_normalize((1.0 - alpha) * q_prev + alpha * q_new)


def draw_text(img, lines, ok=True):
    out = img.copy()
    color = (40, 220, 40) if ok else (40, 40, 220)
    x, y = 14, 28
    for i, line in enumerate(lines):
        cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    color if i == 0 else (255, 255, 255), 2, cv2.LINE_AA)
        y += 28
    return out


def draw_axes(img, rvec, tvec, K, dist_coeffs, tag_size):
    axis_len = tag_size * 0.6
    obj = np.float32([
        [0, 0, 0],
        [axis_len, 0, 0],
        [0, axis_len, 0],
        [0, 0, -axis_len],
    ])
    dc = None if dist_coeffs is None else np.array(dist_coeffs, dtype=np.float64)
    pts, _ = cv2.projectPoints(obj, np.array(rvec), np.array(tvec), K, dc)
    pts = pts.reshape(-1, 2).astype(int)
    o, x, y, z = map(tuple, pts)
    cv2.line(img, o, x, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.line(img, o, y, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.line(img, o, z, (255, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, "X", x, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(img, "Y", y, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(img, "Z", z, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)


def get_tag_object_points(tag_size):
    if tag_size not in OBJ_POINTS_CACHE:
        s = tag_size
        OBJ_POINTS_CACHE[tag_size] = np.array([
            [-s / 2,  s / 2, 0],
            [ s / 2,  s / 2, 0],
            [ s / 2, -s / 2, 0],
            [-s / 2, -s / 2, 0],
        ], dtype=np.float64)
    return OBJ_POINTS_CACHE[tag_size]


def reprojection_error(obj_points, img_points, rvec, tvec, K, dist_coeffs):
    dc = None if dist_coeffs is None else np.array(dist_coeffs, dtype=np.float64)
    projected, _ = cv2.projectPoints(obj_points, rvec, tvec, K, dc)
    err = np.linalg.norm(img_points.reshape(-1, 2) - projected.reshape(-1, 2), axis=1)
    return float(np.mean(err))


def solve_pose_stable(corners, K, tag_size, dist_coeffs, previous_pose=None,
                      flag="IPPE_SQUARE", max_rot_jump=45.0, max_trans_jump=0.20):
    obj_points = get_tag_object_points(tag_size)
    img_points = corners[0].reshape(4, 2).astype(np.float64)
    dc = None if dist_coeffs is None else np.array(dist_coeffs, dtype=np.float64)

    if flag == "IPPE_SQUARE":
        try:
            result = cv2.solvePnPGeneric(
                obj_points, img_points, K, dc, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            ok, rvecs, tvecs = result[0], result[1], result[2]
            if ok and len(rvecs) > 0:
                candidates = []
                for rvec, tvec in zip(rvecs, tvecs):
                    if float(tvec.reshape(-1)[2]) <= 0:
                        continue
                    R, _ = cv2.Rodrigues(rvec)
                    if float(R[2, 2]) >= 0:
                        continue
                    err = reprojection_error(obj_points, img_points, rvec, tvec, K, dc)
                    temporal = 0.0
                    jump_ok = True
                    q = rvec_to_quat(rvec)
                    rot = 0.0
                    trans = 0.0
                    if previous_pose is not None:
                        prev_q, prev_t = previous_pose
                        q = quat_align(q, prev_q)
                        rot = quat_angle_deg(q, prev_q)
                        trans = float(np.linalg.norm(tvec.reshape(3, 1) - prev_t.reshape(3, 1)))
                        jump_ok = rot <= max_rot_jump and trans <= max_trans_jump
                        temporal = 0.20 * rot + 60.0 * trans
                    candidates.append((not jump_ok, err + temporal, err, rvec, tvec, q, len(rvecs), rot, trans))
                if candidates:
                    candidates.sort(key=lambda item: (item[0], item[1]))
                    jump_rejected, _, err, rvec, tvec, q, count, rot, trans = candidates[0]
                    if jump_rejected and previous_pose is not None:
                        prev_q, prev_t = previous_pose
                        prev_r = quat_to_rvec(prev_q)
                        return {
                            "distance_m": float(np.linalg.norm(prev_t)),
                            "rvec": prev_r.flatten().tolist(),
                            "tvec": prev_t.flatten().tolist(),
                            "quat": prev_q.tolist(),
                            "reproj_err": err,
                            "candidates": count,
                            "held": True,
                            "jump_rot_deg": rot,
                            "jump_trans_m": trans,
                        }
                    return {
                        "distance_m": float(np.linalg.norm(tvec)),
                        "rvec": rvec.flatten().tolist(),
                        "tvec": tvec.flatten().tolist(),
                        "quat": q.tolist(),
                        "reproj_err": err,
                        "candidates": count,
                        "held": False,
                        "jump_rot_deg": rot,
                        "jump_trans_m": trans,
                    }
        except cv2.error:
            pass

    res = measure_pnp(corners, K, tag_size, dist_coeffs=dist_coeffs, flags="ITERATIVE")
    if res["distance_m"] is None:
        return res
    rvec = np.array(res["rvec"], dtype=np.float64).reshape(3, 1)
    tvec = np.array(res["tvec"], dtype=np.float64).reshape(3, 1)
    res["reproj_err"] = reprojection_error(obj_points, img_points, rvec, tvec, K, dc)
    res["candidates"] = 1
    res["quat"] = rvec_to_quat(rvec).tolist()
    res["held"] = False
    res["jump_rot_deg"] = 0.0
    res["jump_trans_m"] = 0.0
    return res


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


class PoseSmoother:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.quat = None
        self.tvec = None

    def update(self, quat, tvec):
        quat = quat_normalize(np.array(quat, dtype=np.float64).reshape(4))
        tvec = np.array(tvec, dtype=np.float64).reshape(3, 1)
        if self.quat is None:
            self.quat = quat
            self.tvec = tvec
        else:
            a = self.alpha
            self.quat = quat_lerp(self.quat, quat, a)
            self.tvec = a * tvec + (1.0 - a) * self.tvec
        return self.quat.copy(), self.tvec.copy()

    def reset(self):
        self.quat = None
        self.tvec = None

    @property
    def previous_pose(self):
        if self.quat is None or self.tvec is None:
            return None
        return self.quat, self.tvec


def build_parser():
    parser = argparse.ArgumentParser(description="Live AprilTag pose preview")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--profile", default="camera_profiles/calib_000.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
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
    detector = create_detector(cfg)
    tag_size = cfg.tag.size
    raw_dist_coeffs = profile.dist_coeffs
    saved = 0
    last_time = time.time()
    fps = 0.0
    smoother = PoseSmoother(alpha=max(0.0, min(1.0, args.smooth_alpha)))
    new_K_cache = None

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
                if new_K_cache is None:
                    dc = np.array(raw_dist_coeffs, dtype=np.float64)
                    new_K_cache, _ = cv2.getOptimalNewCameraMatrix(
                        raw_K, dc, (w, h), alpha=1.0, newImgSize=(w, h)
                    )
                proc = cv2.undistort(
                    frame, raw_K, np.array(raw_dist_coeffs, dtype=np.float64), None, new_K_cache
                )
                K = new_K_cache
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
