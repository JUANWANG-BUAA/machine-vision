"""Camera capture and undistortion helpers for live tools."""

import sys

import cv2
import numpy as np

from vision.geometry import dist_coeffs_array


def open_camera(index, width=None, height=None):
    """Open a camera; CAP_DSHOW is only used on Windows."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(index)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


class UndistortCache:
    """Cache undistortion maps for a stream resolution and camera profile."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self._key = None
        self._new_K = None
        self._map1 = None
        self._map2 = None

    def apply(self, frame, raw_K, dist_coeffs):
        h, w = frame.shape[:2]
        dc = dist_coeffs_array(dist_coeffs)
        if dc is None:
            return frame, raw_K

        key = (
            w,
            h,
            tuple(np.asarray(raw_K, dtype=np.float64).reshape(-1)),
            tuple(np.asarray(dc, dtype=np.float64).reshape(-1)),
            float(self.alpha),
        )
        if key != self._key:
            self._new_K, _ = cv2.getOptimalNewCameraMatrix(
                raw_K, dc, (w, h), alpha=self.alpha, newImgSize=(w, h)
            )
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                raw_K, dc, None, self._new_K, (w, h), cv2.CV_16SC2
            )
            self._key = key

        undistorted = cv2.remap(
            frame, self._map1, self._map2, interpolation=cv2.INTER_LINEAR
        )
        return undistorted, self._new_K

