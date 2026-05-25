"""Live camera workflow."""

from __future__ import annotations

import time

import cv2

from release import AprilTagEstimator

from .common import draw_roi_overlay, load_release_config, print_result


def run_camera(settings):
    cap = cv2.VideoCapture(settings.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.camera_height)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera: {settings.camera_index}")
    estimator = AprilTagEstimator(load_release_config(settings))
    last_print = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            result = estimator.process_frame(frame, roi=settings.roi)
            display = draw_roi_overlay(frame, result)
            now = time.time()
            if now - last_print > 1.0:
                print_result(result)
                last_print = now
            if settings.show_camera_window:
                cv2.imshow("AprilTag", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
