"""Pluggable AprilTag/marker detector registry.

Usage:
  from vision.detector import create_detector, detect_tag

To add a new detector:
  1. Define create_xxx(config) and detect_xxx(image, detector, config)
  2. Call register_detector("xxx", create_xxx, detect_xxx)
  3. Set detection.type = "xxx" in pipeline_config.json
"""

import re

import cv2
import numpy as np

from config import get_config
from vision.roi import (
    DetectionSession,
    MultiRoiTracker,
    RoiTracker,
    _square_roi,
)


# ── Detector registry ──────────────────────────────────────

DETECTORS = {}


def register_detector(name, create_fn, detect_fn):
    if name in DETECTORS:
        raise ValueError(f"Detector '{name}' already registered")
    DETECTORS[name] = {"create": create_fn, "detect": detect_fn}


# ── Module-level singletons for backward compat ─────────────

_roi_tracker = RoiTracker()
_multi_roi_tracker = MultiRoiTracker()


# Subpixel corner refinement parameters (ArUco)
SUBPIX_WIN_SIZE = 5
SUBPIX_MAX_ITER = 30
SUBPIX_MIN_ACCURACY = 0.01


# ── Shared ROI-first detection dispatcher ──────────────────

def _use_multi_roi(config):
    cfg = config or get_config()
    roi_cfg = getattr(cfg.detection, "roi", {})
    return roi_cfg.get("enabled", False) and roi_cfg.get("multi_mode", "off") != "off"


def _resolve_trackers(session):
    """Return (roi_tracker, multi_roi_tracker) from session or module singletons."""
    if session is not None:
        return session.roi_tracker, session.multi_roi_tracker
    return _roi_tracker, _multi_roi_tracker


def _roi_or_full(image, config, detect_fn, session=None):
    roi, multi = _resolve_trackers(session)

    cfg = config or get_config()
    roi_cfg = getattr(cfg.detection, "roi", {})

    if not roi_cfg.get("enabled", False):
        result = detect_fn(image)
        return _finalize_detection(result, roi, multi)

    if _use_multi_roi(cfg):
        return _detect_multi_roi(image, cfg, detect_fn, multi)
    else:
        return _detect_single_roi(image, cfg, detect_fn, roi, multi)


def _finalize_detection(result, roi, multi):
    if result is not None:
        corners, ids = result
        if ids is not None and len(ids) > 0:
            roi.update(corners)
            return corners, ids
    roi.reset()
    multi.reset()
    return [], None


def _detect_single_roi(image, cfg, detect_fn, roi, multi):
    roi_cfg = getattr(cfg.detection, "roi", {})
    roi_size = roi_cfg.get("size", 500)

    if roi.tracking:
        cropped, ox, oy = roi.crop(image, roi_size)
        result = detect_fn(cropped)
        if result is not None:
            corners, ids = result
            for c in corners:
                c[:, :, 0] += ox
                c[:, :, 1] += oy
            roi.update(corners)
            return corners, ids

    result = detect_fn(image)
    return _finalize_detection(result, roi, multi)


def _sync_multi_tracker(cfg, multi):
    roi_cfg = getattr(cfg.detection, "roi", {})
    multi.roi_size = roi_cfg.get("size", 500)
    multi.union_threshold = roi_cfg.get("union_area_threshold", 0.6)
    multi.full_frame_interval = roi_cfg.get("full_frame_interval", 30)
    multi.prediction_alpha = roi_cfg.get("prediction_alpha", 0.7)


def _detect_multi_roi(image, cfg, detect_fn, multi):
    _sync_multi_tracker(cfg, multi)

    # ── Mode decision (BEFORE detection) ─
    if multi._pending_full:
        multi.mode = "full"
        multi._pending_full = False
    elif multi.frame_count > 0 and multi.frame_count % multi.full_frame_interval == 0:
        multi.mode = "full"

    if multi.mode == "full":
        result = detect_fn(image)
        if result is not None:
            corners, ids = result
            if ids is not None and len(ids) > 0:
                multi.update(corners, ids)
                return corners, ids
        multi.reset()
        return [], None

    # ROI mode(s): union or per_tag
    rois = multi.get_rois(image.shape)
    all_corners = []
    all_ids_list = []

    for roi_slice_y, roi_slice_x, ox, oy in rois:
        roi = image[roi_slice_y, roi_slice_x]
        if roi.shape[0] < 10 or roi.shape[1] < 10:
            continue
        result = detect_fn(roi)
        if result is not None:
            corners, ids = result
            for c in corners:
                c[:, :, 0] += ox
                c[:, :, 1] += oy
            all_corners.extend(corners)
            if ids is not None:
                all_ids_list.append(ids)

    if all_ids_list:
        all_ids = np.vstack(all_ids_list)
    else:
        all_ids = None

    if multi.check_completeness(all_ids):
        multi.update(all_corners, all_ids)
        return all_corners, all_ids

    multi.force_full_frame()
    return all_corners if all_corners else [], all_ids


# ── ArUco implementation ───────────────────────────────────

def _create_aruco(config):
    cfg = config or get_config()
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.tag.family)
    params = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = SUBPIX_WIN_SIZE
        params.cornerRefinementMaxIterations = SUBPIX_MAX_ITER
        params.cornerRefinementMinAccuracy = SUBPIX_MIN_ACCURACY
    return cv2.aruco.ArucoDetector(dictionary, params)


def _detect_aruco(image, detector, config, session=None):
    cfg = config or get_config()
    detector = detector or _create_aruco(cfg)

    def _detect(img):
        filtered = preprocess_image(img, method=cfg.detection.preprocess)
        gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None and len(ids) > 0:
            return corners, ids
        return None

    return _roi_or_full(image, cfg, _detect, session=session)


register_detector("aruco", _create_aruco, _detect_aruco)


# ── AprilRobotics apriltag (pure C) implementation ─────────

_ARUCO_TO_APRILTAG_FAMILY = {
    "DICT_APRILTAG_16h5": "tag16h5",
    "DICT_APRILTAG_25h9": "tag25h9",
    "DICT_APRILTAG_36h10": "tag36h10",
    "DICT_APRILTAG_36h11": "tag36h11",
}


def _apriltag_family(aruco_family_name):
    if aruco_family_name in _ARUCO_TO_APRILTAG_FAMILY:
        return _ARUCO_TO_APRILTAG_FAMILY[aruco_family_name]
    m = re.search(r"(\d+h\d+)", aruco_family_name)
    if m:
        return "tag" + m.group(1)
    raise ValueError(f"Cannot map tag family to apriltag: {aruco_family_name}")


def _create_apriltag(config):
    cfg = config or get_config()
    import apriltag
    family = _apriltag_family(cfg.tag.family_name)
    options = apriltag.DetectorOptions(families=family, nthreads=3,
                                       quad_decimate=1.0, refine_edges=True,
                                       refine_decode=False, refine_pose=False)
    return apriltag.Detector(options)


def _to_aruco_format(detections):
    if not detections:
        return [], None
    corners_list = []
    ids_list = []
    for d in detections:
        c = d.corners.astype(np.float32)[[2, 3, 0, 1]].reshape(1, 4, 2)
        corners_list.append(c)
        ids_list.append(d.tag_id)
    return corners_list, np.array(ids_list, dtype=np.int32).reshape(-1, 1)


def _detect_apriltag(image, detector, config, session=None):
    cfg = config or get_config()
    detector = detector or _create_apriltag(cfg)

    def _detect(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        detections = detector.detect(gray)
        corners, ids = _to_aruco_format(detections)
        if ids is not None and len(ids) > 0:
            return corners, ids
        return None

    return _roi_or_full(image, cfg, _detect, session=session)


register_detector("apriltag", _create_apriltag, _detect_apriltag)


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


# ── Public API ─────────────────────────────────────────────

def create_detector(config=None, refine_subpix=False):
    """Create a DetectionSession with a fresh detector and tracker instances.

    Returns:
        DetectionSession: bundles detector + roi_tracker + multi_roi_tracker.
        Each call returns a clean session — no cross-sample state pollution.
    """
    cfg = config or get_config()
    det_type = getattr(cfg.detection, "type", "aruco")
    if det_type not in DETECTORS:
        raise ValueError(
            f"Unknown detector type: '{det_type}'. "
            f"Available: {list(DETECTORS.keys())}")
    detector = DETECTORS[det_type]["create"](cfg)
    return DetectionSession(detector, config=cfg)


def detect_tag(image, detector=None, config=None, session=None):
    """Detect tags in image using the configured detector.

    Args:
        image: BGR image to detect tags in.
        detector: raw detector object, OR DetectionSession (backward compat).
        config: Config object (optional).
        session: DetectionSession (optional). When provided, uses session's
                 ROI tracker instances instead of module-level singletons.

    Returns:
        (corners, ids) tuple.
    """
    cfg = config or get_config()

    # Unwrap DetectionSession if passed as 'detector' (backward compat with
    # callers that predate the DetectionSession API).
    if isinstance(detector, DetectionSession):
        if session is None:
            session = detector
        detector = detector.detector

    det_type = getattr(cfg.detection, "type", "aruco")
    if det_type not in DETECTORS:
        raise ValueError(
            f"Unknown detector type: '{det_type}'. "
            f"Available: {list(DETECTORS.keys())}")
    return DETECTORS[det_type]["detect"](image, detector, cfg, session=session)
