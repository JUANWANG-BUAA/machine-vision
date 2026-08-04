"""Shared checkerboard helpers for the calibration tools.

Pattern convention (used by every calib tool):
    pattern = (cols, rows), matching the OpenCV patternSize argument --
    cols = number of inner corners per row, rows = number of inner
    corners per column. The string form is "<cols>x<rows>", e.g. "9x6"
    means 9 corners per row and 6 rows.
"""

import cv2
import numpy as np


def parse_pattern(value):
    """Parse a "<cols>x<rows>" string into an OpenCV patternSize tuple.

    Args:
        value: pattern string, e.g. "9x6" -> (9, 6). The first number is
               the corner count per row (cols), the second the corner
               count per column (rows).

    Returns:
        tuple[int, int]: (cols, rows) usable directly as patternSize.

    Raises:
        ValueError: if the string is not "<int>x<int>".
    """
    parts = str(value).strip().lower().split("x")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid checkerboard pattern '{value}'; "
            f"expected '<cols>x<rows>', e.g. '9x6'"
        )
    try:
        cols, rows = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(
            f"Invalid checkerboard pattern '{value}'; "
            f"both parts must be integers, e.g. '9x6'"
        ) from None
    if cols < 2 or rows < 2:
        raise ValueError(
            f"Invalid checkerboard pattern '{value}'; "
            f"cols and rows must both be >= 2"
        )
    return cols, rows


def find_corners(gray, pattern):
    """Find checkerboard corners, SB detector first with classic fallback.

    Tries cv2.findChessboardCornersSB (EXHAUSTIVE + ACCURACY) when
    available; otherwise falls back to cv2.findChessboardCorners with
    adaptive thresholding followed by cornerSubPix refinement.

    Args:
        gray: grayscale image (np.ndarray).
        pattern: (cols, rows) OpenCV patternSize.

    Returns:
        (found, corners): found is bool; corners is an (N, 1, 2) float32
        array of corner positions, or None when not found.
    """
    sb_flags = cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, pattern, sb_flags)
        if found:
            return True, corners.astype(np.float32)

    classic_flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern, classic_flags)
    if not found:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners


def make_object_points(pattern, square_size):
    """Build the (Z=0) object points of a checkerboard in meters.

    Args:
        pattern: (cols, rows) OpenCV patternSize.
        square_size: checkerboard square edge length in meters.

    Returns:
        np.ndarray: (cols * rows, 3) float32 object points, x cycling
        over cols fastest, matching the corner order returned by
        find_corners.
    """
    cols, rows = pattern
    objp = np.zeros((cols * rows, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    return objp
