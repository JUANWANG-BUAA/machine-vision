"""Pluggable AprilTag/marker detector layer.

This is the single detection layer of the project. It has no dependency on
any upper-level package (experiment/release/runner/calib/tools); all inputs
are explicit parameters.

Public API:
    TAG_FAMILIES            family name -> cv2.aruco DICT_* constant
    resolve_family(family)  name or constant -> cv2.aruco constant
    create_aruco_detector(family, corner_refine=True) -> ArucoDetector
    preprocess_image(image, method) -> filtered image
    detect_tags(image, detector, preprocess="none") -> (corners, ids, rejected)

Detector registry (plugin mechanism, see AGENTS.md):
    register_detector(name, create_fn, detect_fn)
    DETECTORS
    create_detector(name="aruco", **kwargs)   name-based create dispatch
    detect(image, detector, name="aruco", **kwargs)  name-based detect dispatch

To add a new detector:
    1. Define create_xxx(**kwargs) and detect_xxx(image, detector, **kwargs)
    2. Call register_detector("xxx", create_xxx, detect_xxx)
    3. Select it by name at the call site (e.g. config detection.type)
"""

import cv2


# ── Tag families ───────────────────────────────────────────

# Built dynamically from cv2.aruco DICT_* constants:
#   DICT_APRILTAG_36H11 -> "tag36h11", DICT_4X4_50 -> "4x4_50", ...
TAG_FAMILIES = {}
for _name in dir(cv2.aruco):
    if not _name.startswith("DICT_"):
        continue
    _const = getattr(cv2.aruco, _name)
    if not isinstance(_const, int):
        continue
    _short = _name[len("DICT_"):]
    if _short.startswith("APRILTAG_"):
        _short = "TAG" + _short[len("APRILTAG_"):]
    TAG_FAMILIES[_short.lower()] = _const
del _name, _const, _short


def resolve_family(family):
    """Resolve a tag family to a cv2.aruco DICT_* constant.

    Args:
        family: family name string (e.g. "tag36h11", "4x4_100") or an
                already-resolved cv2.aruco dictionary constant.

    Returns:
        int: cv2.aruco DICT_* constant usable with getPredefinedDictionary.

    Raises:
        ValueError: if the family is neither a known name nor a known constant.
    """
    if isinstance(family, str):
        key = family.lower()
        if key in TAG_FAMILIES:
            return TAG_FAMILIES[key]
        raise ValueError(
            f"Unknown tag family: '{family}'. "
            f"Available: {sorted(TAG_FAMILIES.keys())}")
    if isinstance(family, int) and family in TAG_FAMILIES.values():
        return family
    raise ValueError(
        f"Invalid tag family: {family!r}. "
        f"Pass a family name (e.g. 'tag36h11') or a cv2.aruco DICT_* constant.")


# ── ArUco construction (single entry point) ────────────────

def create_aruco_detector(family, corner_refine=True):
    """Create a cv2.aruco.ArucoDetector. Sole ArUco constructor in the project.

    Args:
        family: tag family name or cv2.aruco constant (see resolve_family).
        corner_refine: True -> CORNER_REFINE_SUBPIX with winSize=5,
                       maxIter=30, minAcc=0.01; False -> CORNER_REFINE_NONE.

    Returns:
        cv2.aruco.ArucoDetector
    """
    dictionary = cv2.aruco.getPredefinedDictionary(resolve_family(family))
    params = cv2.aruco.DetectorParameters()
    if corner_refine and hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.01
    else:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    return cv2.aruco.ArucoDetector(dictionary, params)


# ── Preprocessing (shared by all detectors) ────────────────

def preprocess_image(image, method="bilateral"):
    """Apply an optional denoising filter. Authoritative implementation."""
    if method == "none":
        return image
    if method == "bilateral":
        return cv2.bilateralFilter(image, 9, 75, 75)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(image, 5)
    return image


# ── Detection (single entry point) ─────────────────────────

def detect_tags(image, detector, preprocess="none"):
    """Detect tags in a BGR image.

    Args:
        image: BGR image (np.ndarray).
        detector: detector object with a detectMarkers method
                  (e.g. from create_aruco_detector).
        preprocess: preprocessing method name (see preprocess_image).

    Returns:
        (corners, ids, rejected): raw detectMarkers output.
        corners: list[np.ndarray], each (1, 4, 2) in TL/TR/BR/BL order.
        ids: np.ndarray (N, 1) int32, or None when nothing detected.
    """
    filtered = preprocess_image(image, preprocess)
    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray)
    return corners, ids, rejected


# ── Detector registry ──────────────────────────────────────

DETECTORS = {}


def register_detector(name, create_fn, detect_fn):
    """Register a detection method.

    Args:
        name: detector name (matched by name at the call site)
        create_fn: fn(**kwargs) -> detector_object
        detect_fn: fn(image, detector, **kwargs) -> (corners, ids, rejected)
                   corners: list[np.ndarray], each (1, 4, 2) TL/TR/BR/BL
                   ids: np.ndarray (N, 1) int32, or None
    """
    if name in DETECTORS:
        raise ValueError(f"Detector '{name}' already registered")
    DETECTORS[name] = {"create": create_fn, "detect": detect_fn}


def _resolve(name):
    """Look up a registered detector entry, or raise ValueError."""
    if name not in DETECTORS:
        raise ValueError(
            f"Unknown detector type: '{name}'. "
            f"Available: {list(DETECTORS.keys())}")
    return DETECTORS[name]


def create_detector(name="aruco", **kwargs):
    """Create a detector by registry name; kwargs pass through to create_fn."""
    return _resolve(name)["create"](**kwargs)


def detect(image, detector, name="aruco", **kwargs):
    """Detect tags via a registered detector; kwargs pass through to detect_fn."""
    return _resolve(name)["detect"](image, detector, **kwargs)


# ── Built-in: aruco ────────────────────────────────────────

def _create_aruco(family="tag36h11", corner_refine=True):
    return create_aruco_detector(family, corner_refine=corner_refine)


def _detect_aruco(image, detector, preprocess="none"):
    if detector is None:
        raise ValueError(
            "detector must not be None; create one via create_detector()")
    return detect_tags(image, detector, preprocess=preprocess)


register_detector("aruco", _create_aruco, _detect_aruco)
