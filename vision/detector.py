"""Pluggable AprilTag/marker detector registry.

Usage:
  from vision.detector import create_detector, detect_tag

To add a new detector:
  1. Define create_xxx(config) and detect_xxx(image, detector, config)
  2. Call register_detector("xxx", create_xxx, detect_xxx)
  3. Set detection.type = "xxx" in pipeline_config.json
"""

import cv2

from config import get_config


# ── Detector registry ──────────────────────────────────────

DETECTORS = {}


def register_detector(name, create_fn, detect_fn):
    """Register a detection method.

    Args:
        name: detector name (matches config detection.type)
        create_fn: fn(config) -> detector_object
        detect_fn: fn(image, detector, config) -> (corners, ids)
                   corners: list[np.ndarray], each (1, 4, 2) TL/TR/BR/BL
                   ids: np.ndarray (N, 1) int32, or None
    """
    if name in DETECTORS:
        raise ValueError(f"Detector '{name}' already registered")
    DETECTORS[name] = {"create": create_fn, "detect": detect_fn}


# ── ROI tracking state (module-level, shared across frames) ─

_roi_state = {"tracking": False, "cx": 0, "cy": 0}


def _roi_crop(image, size):
    """Crop a square ROI around last known tag center. Returns (roi, ox, oy)."""
    margin = size // 2
    h, w = image.shape[:2]
    cx = max(0, min(w - 1, int(_roi_state["cx"])))
    cy = max(0, min(h - 1, int(_roi_state["cy"])))
    x1 = max(0, cx - margin)
    y1 = max(0, cy - margin)
    x2 = min(w, cx + margin)
    y2 = min(h, cy + margin)
    return image[y1:y2, x1:x2], x1, y1


def _update_roi(corners):
    """Update tracking state from detected corners."""
    if corners and len(corners) > 0:
        c = corners[0].reshape(4, 2)
        _roi_state["cx"] = int(c[:, 0].mean())
        _roi_state["cy"] = int(c[:, 1].mean())
        _roi_state["tracking"] = True


def _reset_roi():
    _roi_state["tracking"] = False


# ── ArUco implementation ───────────────────────────────────

def _create_aruco(config):
    cfg = config or get_config()
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.tag.family)
    params = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(dictionary, params)


def _detect_aruco(image, detector, config):
    cfg = config or get_config()
    detector = detector or _create_aruco(cfg)

    roi_cfg = getattr(cfg.detection, "roi", {})
    if roi_cfg.get("enabled", False) and _roi_state["tracking"]:
        roi, ox, oy = _roi_crop(image, roi_cfg.get("size", 500))

        filtered = preprocess_image(roi, method=cfg.detection.preprocess)
        gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            for c in corners:
                c[:, :, 0] += ox
                c[:, :, 1] += oy
            _update_roi(corners)
            return corners, ids
        # ROI miss → fall through to full-frame

    # Full-frame detection
    filtered = preprocess_image(image, method=cfg.detection.preprocess)
    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is not None and len(ids) > 0:
        _update_roi(corners)
    else:
        _reset_roi()
    return corners, ids


register_detector("aruco", _create_aruco, _detect_aruco)


# ── Preprocessing (shared by all detectors) ────────────────

def preprocess_image(image, method="bilateral"):
    if method == "none":
        return image
    if method == "bilateral":
        return cv2.bilateralFilter(image, 9, 75, 75)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(image, 5)
    return image


# ── Public API (dispatchers) ───────────────────────────────

def create_detector(config=None, refine_subpix=False):
    """Create a detector based on config detection.type."""
    cfg = config or get_config()
    det_type = getattr(cfg.detection, "type", "aruco")
    if det_type not in DETECTORS:
        raise ValueError(
            f"Unknown detector type: '{det_type}'. "
            f"Available: {list(DETECTORS.keys())}")
    return DETECTORS[det_type]["create"](cfg)


def detect_tag(image, detector=None, config=None):
    """Detect tags in image using the configured detector."""
    cfg = config or get_config()
    det_type = getattr(cfg.detection, "type", "aruco")
    if det_type not in DETECTORS:
        raise ValueError(
            f"Unknown detector type: '{det_type}'. "
            f"Available: {list(DETECTORS.keys())}")
    return DETECTORS[det_type]["detect"](image, detector, cfg)
