"""AprilTag/Aruco detector setup and preprocessing helpers."""

import cv2

from config import get_config


def create_detector(config=None, refine_subpix=False):
    cfg = config or get_config()
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.tag.family)
    params = cv2.aruco.DetectorParameters()
    if refine_subpix and hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(dictionary, params)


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


def detect_tag(image, detector=None, config=None):
    cfg = config or get_config()
    detector = detector or create_detector(cfg)
    filtered = preprocess_image(image, method=cfg.detection.preprocess)
    corners, ids, _ = detector.detectMarkers(
        cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY))
    return corners, ids

