"""Live camera workflow."""

from __future__ import annotations

import time

import cv2

from release import AprilTagEstimator
from release.config import load_config
from vision.camera import open_camera

from .common import draw_roi_overlay, print_result


PRINT_INTERVAL_S = 1.0
MAX_READ_FAILURES = 30
READ_RETRY_DELAY_S = 0.01


def run_camera(settings):
    cap = open_camera(settings.camera_index, settings.camera_width,
                      settings.camera_height)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera: {settings.camera_index}")
    estimator = AprilTagEstimator(load_config(settings.config_path, settings.config_overrides))
    last_print = 0.0
    failures = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures >= MAX_READ_FAILURES:
                    print(f"camera read failed {failures} times in a row; exiting")
                    break
                time.sleep(READ_RETRY_DELAY_S)
                continue
            failures = 0
            result = estimator.process_frame(frame, roi=settings.roi)
            display = draw_roi_overlay(frame, result)
            now = time.time()
            if now - last_print > PRINT_INTERVAL_S:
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
