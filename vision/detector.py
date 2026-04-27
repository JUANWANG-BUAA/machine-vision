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


# ── ROI tracking ─────────────────────────────────────────


class RoiTracker:
    """Track a single tag center for ROI-based detection acceleration."""

    def __init__(self):
        self.tracking = False
        self.cx = 0
        self.cy = 0

    def crop(self, image, size):
        """Crop a square ROI around the last known tag center."""
        margin = size // 2
        h, w = image.shape[:2]
        cx = max(0, min(w - 1, int(self.cx)))
        cy = max(0, min(h - 1, int(self.cy)))
        x1 = max(0, cx - margin)
        y1 = max(0, cy - margin)
        x2 = min(w, cx + margin)
        y2 = min(h, cy + margin)
        return image[y1:y2, x1:x2], x1, y1

    def update(self, corners):
        """Update tracking state from detected corners (tracks first tag only)."""
        if corners and len(corners) > 0:
            c = corners[0].reshape(4, 2)
            self.cx = int(c[:, 0].mean())
            self.cy = int(c[:, 1].mean())
            self.tracking = True

    def reset(self):
        self.tracking = False


# Module-level singleton for backward compat
_roi_tracker = RoiTracker()


# ── Multi-ROI tracker ────────────────────────────────────


class MultiRoiTracker:
    """Adaptive multi-ROI tracker for multiple AprilTags.

    Modes (auto-selected per frame):
      "full"    — full-frame scan (initial, or after tag loss, or every N frames)
      "union"   — single enlarged bounding box covering all tags
      "per_tag" — individual small ROIs, one per tracked tag

    Strategy: compute union bounding box of all tags. If its area <
    union_threshold of frame area, use single UNION ROI. Otherwise use
    per-tag PER_TAG ROIs (total pixels still much less than full frame).

    Every full_frame_interval frames, force a full-frame scan to catch
    newly entered tags or recover from tracking drift.
    """

    def __init__(self, roi_size=500, union_threshold=0.6,
                 full_frame_interval=30, prediction_alpha=0.7):
        self.roi_size = roi_size
        self.union_threshold = union_threshold
        self.full_frame_interval = full_frame_interval
        self.prediction_alpha = prediction_alpha
        self.tags = {}             # {tag_id: {"cx", "cy", "size_px"}}
        self.mode = "full"         # "full" | "union" | "per_tag"
        self.frame_count = 0
        self._pending_full = False

    # ── public API ──────────────────────────────────────────

    def update(self, corners, ids):
        """Update tracked tag states from detection results (EMA smoothing)."""
        self.frame_count += 1
        new_tags = {}
        if ids is not None:
            for i in range(len(ids)):
                tid = int(ids[i][0])
                c = corners[i].reshape(4, 2)
                cx = float(c[:, 0].mean())
                cy = float(c[:, 1].mean())
                edge = float(max(np.ptp(c[:, 0]), np.ptp(c[:, 1])))

                prev = self.tags.get(tid)
                if prev and self.frame_count > 1:
                    a = self.prediction_alpha
                    cx = a * cx + (1.0 - a) * prev["cx"]
                    cy = a * cy + (1.0 - a) * prev["cy"]
                    edge = a * edge + (1.0 - a) * prev["size_px"]

                new_tags[tid] = {"cx": cx, "cy": cy, "size_px": edge}

        self.tags = new_tags

        if self._pending_full:
            self.mode = "full"
            self._pending_full = False
        elif self.frame_count % self.full_frame_interval == 0:
            self.mode = "full"
        elif len(self.tags) == 0:
            self.mode = "full"
        elif self.mode == "full":
            # Transition from full-frame → ROI-based (mode refined by get_rois)
            self.mode = "union"

    def get_rois(self, image_shape):
        """Return list of (y_slice, x_slice, ox, oy) for current mode.

        Side-effect: may flip mode from "union" to "per_tag" based on
        the actual union box area vs frame area.
        """
        h, w = image_shape[:2]
        frame_area = h * w
        n = len(self.tags)
        roi_size = self.roi_size

        if n == 0:
            return []

        if n == 1:
            # Degenerate: single tag → simple square ROI
            _, state = next(iter(self.tags.items()))
            return [_square_roi(state["cx"], state["cy"], roi_size, w, h)]

        # Multi-tag: compute union bounding box
        all_cx = [s["cx"] for s in self.tags.values()]
        all_cy = [s["cy"] for s in self.tags.values()]
        max_sz = max(s["size_px"] for s in self.tags.values())
        pad = max_sz * 1.2  # 120% of largest tag for padding

        min_x = max(0, int(min(all_cx) - pad))
        max_x = min(w, int(max(all_cx) + pad))
        min_y = max(0, int(min(all_cy) - pad))
        max_y = min(h, int(max(all_cy) + pad))

        union_area = (max_x - min_x) * (max_y - min_y)

        if union_area < frame_area * self.union_threshold:
            self.mode = "union"
            return [(slice(min_y, max_y), slice(min_x, max_x), min_x, min_y)]
        else:
            self.mode = "per_tag"
            rois = []
            for tid, state in self.tags.items():
                # ROI proportional to tag size, bounded by [roi_size/3, roi_size]
                margin = max(int(state["size_px"] * 1.5), roi_size // 3)
                margin = min(margin, roi_size)
                rois.append(_square_roi(state["cx"], state["cy"], margin, w, h))
            return rois

    def check_completeness(self, detected_ids):
        """True if all tracked tags were found in the latest detection."""
        if not self.tags:
            return detected_ids is not None and len(detected_ids) > 0
        if detected_ids is None:
            return False
        detected_set = set(int(d[0]) for d in detected_ids)
        tracked_set = set(self.tags.keys())
        return tracked_set.issubset(detected_set)

    def force_full_frame(self):
        """Force next detection to be full-frame."""
        self._pending_full = True

    def reset(self):
        """Clear all state — next detection will be full-frame."""
        self.tags.clear()
        self.mode = "full"
        self.frame_count = 0
        self._pending_full = False

    @property
    def active(self):
        """Whether multi-ROI tracking is active (has known tags)."""
        return len(self.tags) > 0

    @property
    def tag_count(self):
        return len(self.tags)


def _square_roi(cx, cy, size, img_w, img_h):
    """Return (y_slice, x_slice, ox, oy) for a square ROI around (cx, cy)."""
    margin = size // 2
    cx = max(0, min(img_w - 1, int(cx)))
    cy = max(0, min(img_h - 1, int(cy)))
    x1 = max(0, cx - margin)
    y1 = max(0, cy - margin)
    x2 = min(img_w, cx + margin)
    y2 = min(img_h, cy + margin)
    return (slice(y1, y2), slice(x1, x2), x1, y1)


# Module-level singleton for multi-ROI tracking
_multi_roi_tracker = MultiRoiTracker()


def _roi_crop(image, size):
    return _roi_tracker.crop(image, size)


def _update_roi(corners):
    _roi_tracker.update(corners)


def _reset_roi():
    _roi_tracker.reset()
    _multi_roi_tracker.reset()


# Subpixel corner refinement parameters (ArUco)
SUBPIX_WIN_SIZE = 5
SUBPIX_MAX_ITER = 30
SUBPIX_MIN_ACCURACY = 0.01

# ── Shared ROI-first detection dispatcher ────────────────


def _use_multi_roi(config):
    """Check if multi-ROI tracking is enabled in config."""
    cfg = config or get_config()
    roi_cfg = getattr(cfg.detection, "roi", {})
    return roi_cfg.get("enabled", False) and roi_cfg.get("multi_mode", "off") != "off"


def _roi_or_full(image, config, detect_fn):
    """Detection dispatch: full-frame, single-ROI, or multi-ROI based on config.

    detect_fn(img) -> (corners, ids) or None
    """
    cfg = config or get_config()
    roi_cfg = getattr(cfg.detection, "roi", {})

    if not roi_cfg.get("enabled", False):
        # ROI disabled entirely → full-frame always
        result = detect_fn(image)
        return _finalize_detection(result)

    if _use_multi_roi(cfg):
        return _detect_multi_roi(image, cfg, detect_fn)
    else:
        return _detect_single_roi(image, cfg, detect_fn)


def _finalize_detection(result):
    """Update tracking state from detection result."""
    if result is not None:
        corners, ids = result
        if ids is not None and len(ids) > 0:
            _update_roi(corners)
            return corners, ids
    _reset_roi()
    return [], None


def _detect_single_roi(image, cfg, detect_fn):
    """Single-tag ROI: try ROI first, fall back to full-frame."""
    global _roi_tracker
    roi_cfg = getattr(cfg.detection, "roi", {})
    roi_size = roi_cfg.get("size", 500)

    if _roi_tracker.tracking:
        roi, ox, oy = _roi_crop(image, roi_size)
        result = detect_fn(roi)
        if result is not None:
            corners, ids = result
            for c in corners:
                c[:, :, 0] += ox
                c[:, :, 1] += oy
            _update_roi(corners)
            return corners, ids
        # ROI miss → fall through to full-frame

    result = detect_fn(image)
    return _finalize_detection(result)


def _sync_multi_tracker(cfg):
    """Apply config values to the module-level multi-ROI tracker."""
    global _multi_roi_tracker
    roi_cfg = getattr(cfg.detection, "roi", {})
    size = roi_cfg.get("size", 500)
    threshold = roi_cfg.get("union_area_threshold", 0.6)
    interval = roi_cfg.get("full_frame_interval", 30)
    alpha = roi_cfg.get("prediction_alpha", 0.7)
    if (_multi_roi_tracker.roi_size != size or
            _multi_roi_tracker.union_threshold != threshold or
            _multi_roi_tracker.full_frame_interval != interval or
            _multi_roi_tracker.prediction_alpha != alpha):
        _multi_roi_tracker = MultiRoiTracker(
            roi_size=size, union_threshold=threshold,
            full_frame_interval=interval, prediction_alpha=alpha)


def _detect_multi_roi(image, cfg, detect_fn):
    """Multi-ROI dispatch: full, union, or per_tag based on tracker mode."""
    global _multi_roi_tracker
    _sync_multi_tracker(cfg)
    roi_cfg = getattr(cfg.detection, "roi", {})
    roi_size = roi_cfg.get("size", 500)

    tracker = _multi_roi_tracker

    if tracker.mode == "full":
        # Full-frame scan → build initial tag states
        result = detect_fn(image)
        if result is not None:
            corners, ids = result
            if ids is not None and len(ids) > 0:
                tracker.update(corners, ids)
                return corners, ids
        tracker.reset()
        return [], None

    # ROI mode(s): union or per_tag
    rois = tracker.get_rois(image.shape)
    all_corners = []
    all_ids_list = []

    for roi_slice_y, roi_slice_x, ox, oy in rois:
        roi = image[roi_slice_y, roi_slice_x]
        # Skip tiny ROIs (shouldn't happen, but guard)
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

    # Check if all tracked tags were found
    if tracker.check_completeness(all_ids):
        tracker.update(all_corners, all_ids)
        return all_corners, all_ids

    # Missing tags → force full-frame next time
    tracker.force_full_frame()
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


def _detect_aruco(image, detector, config):
    cfg = config or get_config()
    detector = detector or _create_aruco(cfg)

    def _detect(img):
        filtered = preprocess_image(img, method=cfg.detection.preprocess)
        gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None and len(ids) > 0:
            return corners, ids
        return None

    return _roi_or_full(image, cfg, _detect)


register_detector("aruco", _create_aruco, _detect_aruco)


# ── AprilRobotics apriltag (pure C) implementation ───────────

_ARUCO_TO_APRILTAG_FAMILY = {
    "DICT_APRILTAG_16h5": "tag16h5",
    "DICT_APRILTAG_25h9": "tag25h9",
    "DICT_APRILTAG_36h10": "tag36h10",
    "DICT_APRILTAG_36h11": "tag36h11",
}


def _apriltag_family(aruco_family_name):
    """Map OpenCV ArUco family name to apriltag family string."""
    if aruco_family_name in _ARUCO_TO_APRILTAG_FAMILY:
        return _ARUCO_TO_APRILTAG_FAMILY[aruco_family_name]
    # Fallback: extract e.g. "36h11" from "DICT_APRILTAG_36h11"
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
    """Convert apriltag Detection objects to ArUco-compatible (corners, ids).

    apriltag corner order: BR → BL → TL → TR  (rotation-invariant, corner 0 = black corner)
    ArUco/project order:   TL → TR → BR → BL
    Reindex: [2, 3, 0, 1]
    """
    if not detections:
        return [], None
    corners_list = []
    ids_list = []
    for d in detections:
        c = d.corners.astype(np.float32)[[2, 3, 0, 1]].reshape(1, 4, 2)
        corners_list.append(c)
        ids_list.append(d.tag_id)
    return corners_list, np.array(ids_list, dtype=np.int32).reshape(-1, 1)


def _detect_apriltag(image, detector, config):
    cfg = config or get_config()
    detector = detector or _create_apriltag(cfg)

    def _detect(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        detections = detector.detect(gray)
        corners, ids = _to_aruco_format(detections)
        if ids is not None and len(ids) > 0:
            return corners, ids
        return None

    return _roi_or_full(image, cfg, _detect)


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
