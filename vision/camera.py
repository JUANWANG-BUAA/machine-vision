"""Camera capture, undistortion, and session management for live tools."""

import cv2
import numpy as np

from vision.geometry import dist_coeffs_array


# ── Camera capture ──────────────────────────────────────────


def open_camera(index, width=None, height=None):
    # CAP_DSHOW gives better perf on Windows; not available on Linux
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


# ── FPS counter ────────────────────────────────────────────


class FpsCounter:
    """Exponential moving average FPS counter.

    Usage:
        fps = FpsCounter()
        while True:
            ...  # process frame
            current = fps.update()
    """

    def __init__(self, alpha=0.9):
        self.alpha = alpha
        self._value = 0.0
        self._last_time = None

    def update(self):
        import time
        now = time.time()
        if self._last_time is None:
            self._last_time = now
            return 0.0
        dt = now - self._last_time
        self._last_time = now
        if dt <= 0:
            return self._value
        if self._value:
            self._value = self.alpha * self._value + (1.0 - self.alpha) * (1.0 / dt)
        else:
            self._value = 1.0 / dt
        return self._value

    def reset(self):
        self._value = 0.0
        self._last_time = None


# ── Camera session ──────────────────────────────────────────


class CameraSession:
    """Encapsulates camera profile loading + undistortion mode.

    Replaces the duplicated pattern across all live tools and scripts:

        # Before (15+ lines per script):
        profile = CameraProfile.load(path)
        h, w = frame.shape[:2]
        K = profile.get_scaled_K(w, h)
        if args.raw_detect:
            proc, K, dist_coeffs = frame, K, profile.dist_coeffs
        else:
            proc, K = undistorter.apply(frame, K, profile.dist_coeffs)
            dist_coeffs = None

        # After (2 lines):
        session = CameraSession.from_profile(path)
        proc, K, dist_coeffs = session.prepare(frame, raw_detect=False)
    """

    def __init__(self, profile):
        self.profile = profile
        self._undistorter = UndistortCache(alpha=1.0)

    @classmethod
    def from_profile(cls, profile_path):
        from camera_profile import CameraProfile
        return cls(CameraProfile.load(profile_path))

    @classmethod
    def from_embedded_config(cls, config=None):
        from camera_profile import CameraProfile
        from config import get_config
        if config is None:
            config = get_config()
        cam = config.camera
        profile = CameraProfile(
            name="embedded",
            K=np.array([[cam.fx, 0, cam.cx],
                        [0, cam.fy, cam.cy],
                        [0, 0, 1]], dtype=np.float64),
            dist_coeffs=np.zeros(5, dtype=np.float64),
            image_width=cam.image_width,
            image_height=cam.image_height,
            reprojection_error_px=0.0,
            calibration_target={},
        )
        return cls(profile)

    @property
    def name(self):
        return self.profile.name

    def prepare(self, frame, raw_detect=False):
        """Prepare frame for detection.

        Args:
            frame: BGR image (any resolution)
            raw_detect: if True, detect on raw frame with dist_coeffs passed to PnP

        Returns:
            proc: processed frame (BGR)
            K: camera intrinsics (3x3), scaled to frame resolution
            dist_coeffs: list or None (None when undistorted)
        """
        h, w = frame.shape[:2]
        raw_K = self.profile.get_scaled_K(w, h)
        dc = self.profile.dist_coeffs

        if raw_detect:
            return frame, raw_K, dc
        else:
            proc, K = self._undistorter.apply(frame, raw_K, dc)
            return proc, K, None

