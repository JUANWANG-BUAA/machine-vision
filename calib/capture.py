"""
Interactive checkerboard capture helper for camera calibration.

Default target matches the generated print sheet:
  - 9x6 inner corners
  - 20 mm squares, used later by calibrate_camera.py as --square 0.020

Controls:
  SPACE / s  save frame if quality checks pass
  f          force-save current frame
  q / ESC    quit
"""

import argparse
import os
import time

import cv2
import numpy as np


def parse_pattern(value: str) -> tuple[int, int]:
    parts = value.lower().strip().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("pattern must look like 9x6")
    return int(parts[0]), int(parts[1])


def next_index(out_dir: str, prefix: str) -> int:
    max_idx = -1
    if not os.path.isdir(out_dir):
        return 0
    for name in os.listdir(out_dir):
        if not name.startswith(prefix + "_"):
            continue
        stem, _ = os.path.splitext(name)
        try:
            max_idx = max(max_idx, int(stem.rsplit("_", 1)[1]))
        except (IndexError, ValueError):
            pass
    return max_idx + 1


def find_checkerboard(gray: np.ndarray, pattern: tuple[int, int]):
    flags = cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
        if found:
            return True, corners.astype(np.float32)

    classic_flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern, classic_flags)
    if found:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return found, corners


def assess_frame(frame: np.ndarray, pattern: tuple[int, int], args):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = find_checkerboard(gray, pattern)

    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(np.mean(gray))
    h, w = gray.shape

    metrics = {
        "found": found,
        "blur": blur,
        "mean": mean,
        "coverage": 0.0,
        "margin": 0.0,
    }

    if found and corners is not None:
        pts = corners.reshape(-1, 2)
        area = cv2.contourArea(cv2.convexHull(pts.astype(np.float32)))
        metrics["coverage"] = float(area / (w * h))
        min_x, min_y = np.min(pts, axis=0)
        max_x, max_y = np.max(pts, axis=0)
        metrics["margin"] = float(min(min_x, min_y, w - max_x, h - max_y))

    checks = [
        metrics["found"],
        metrics["blur"] >= args.min_blur,
        args.min_brightness <= metrics["mean"] <= args.max_brightness,
        metrics["coverage"] >= args.min_coverage,
        metrics["margin"] >= args.min_margin,
    ]
    ok = all(checks)
    return ok, metrics, corners


def draw_overlay(frame: np.ndarray, ok: bool, metrics: dict, corners, pattern, saved_count: int):
    view = frame.copy()
    if metrics["found"] and corners is not None:
        cv2.drawChessboardCorners(view, pattern, corners, True)

    color = (40, 200, 40) if ok else (40, 40, 220)
    status = "GOOD - press SPACE/s" if ok else "NOT GOOD - adjust board"
    lines = [
        status,
        f"saved: {saved_count}",
        f"found: {metrics['found']}",
        f"blur: {metrics['blur']:.0f}",
        f"brightness: {metrics['mean']:.0f}",
        f"coverage: {metrics['coverage'] * 100:.1f}%",
        f"margin: {metrics['margin']:.0f}px",
        "keys: SPACE/s save, f force, q quit",
    ]

    x, y = 16, 28
    for line in lines:
        cv2.putText(view, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    color if line == status else (255, 255, 255), 2, cv2.LINE_AA)
        y += 30
    return view


def open_camera(index: int, width: int | None, height: int | None):
    backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def build_parser():
    parser = argparse.ArgumentParser(description="Capture checkerboard images for calibration")
    parser.add_argument("--camera", type=int, default=1, help="camera index, default: 1")
    parser.add_argument("--output-dir", default="data/calib", help="where images are saved")
    parser.add_argument("--pattern", type=parse_pattern, default=parse_pattern("9x6"),
                        help="checkerboard inner corners, default: 9x6")
    parser.add_argument("--prefix", default="calib", help="output filename prefix")
    parser.add_argument("--width", type=int, default=None, help="requested capture width")
    parser.add_argument("--height", type=int, default=None, help="requested capture height")
    parser.add_argument("--min-blur", type=float, default=80.0,
                        help="minimum Laplacian variance")
    parser.add_argument("--min-coverage", type=float, default=0.05,
                        help="minimum board convex hull coverage of image area")
    parser.add_argument("--min-margin", type=float, default=12.0,
                        help="minimum detected-corner margin in pixels")
    parser.add_argument("--min-brightness", type=float, default=35.0)
    parser.add_argument("--max-brightness", type=float, default=225.0)
    return parser


def main():
    args = build_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {args.camera}")

    idx = next_index(args.output_dir, args.prefix)
    saved = 0
    window = "Calibration Capture"

    print(f"Camera index: {args.camera}")
    print(f"Output dir  : {args.output_dir}")
    print(f"Pattern     : {args.pattern[0]}x{args.pattern[1]} inner corners")
    print("Controls    : SPACE/s save, f force-save, q/ESC quit")

    try:
        while True:
            ok_read, frame = cap.read()
            if not ok_read:
                print("Failed to read frame")
                time.sleep(0.1)
                continue

            ok, metrics, corners = assess_frame(frame, args.pattern, args)
            view = draw_overlay(frame, ok, metrics, corners, args.pattern, saved)
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key in (32, ord("s"), ord("f")):
                force = key == ord("f")
                if ok or force:
                    path = os.path.join(args.output_dir, f"{args.prefix}_{idx:03d}.jpg")
                    cv2.imwrite(path, frame)
                    print(f"Saved {path}" + (" (forced)" if force and not ok else ""))
                    idx += 1
                    saved += 1
                else:
                    print("Not saved: quality checks failed. Press f to force-save.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
