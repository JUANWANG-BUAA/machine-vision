"""Synthetic marker frames for ROI/debug workflows, examples, and tests.

Moved here from runner/roi_debug.py so both runner/ and tests/ can render
fixed-slot marker frames without depending on runner internals.
"""

import cv2
import numpy as np

# Fixed marker slots on the canvas: tag_id -> (x, y) top-left corner.
MARKER_SLOTS = {0: (250, 450), 1: (1450, 450)}
MARKER_SIZE = 180
CANVAS_SIZE = (1920, 1080)  # (width, height)


def make_marker_frame(config, tag_ids):
    """Render a white 1920x1080 frame with the given tag ids at fixed slots.

    Args:
        config: release VisionConfig (uses config.tag.family_id).
        tag_ids: iterable of tag ids; each must exist in MARKER_SLOTS.

    Returns:
        BGR uint8 frame with the markers pasted at their slots.
    """
    dictionary = cv2.aruco.getPredefinedDictionary(config.tag.family_id)
    image = np.full((1080, 1920, 3), 255, np.uint8)
    for tag_id in tag_ids:
        marker = cv2.aruco.generateImageMarker(dictionary, tag_id, MARKER_SIZE)
        marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        x, y = MARKER_SLOTS[tag_id]
        image[y:y + MARKER_SIZE, x:x + MARKER_SIZE] = marker
    return image
