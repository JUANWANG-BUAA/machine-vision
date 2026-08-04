"""Dynamic ROI tracking state machine for the release estimator.

RoiTracker owns the dynamic-ROI state that used to live inside
AprilTagEstimator (last ROI, miss count, frame index). The estimator asks
for the next ROI before detection and reports the outcome afterwards,
so metadata is always built from already-updated state.

roi_source values: "full" / "argument" / "full_scan" / "dynamic" / "config".
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

Roi = Tuple[int, int, int, int]


def normalize_roi(roi, image_width: int, image_height: int) -> Optional[Roi]:
    """Clip an (x, y, w, h) ROI to the image bounds. None means full frame."""
    if roi is None:
        return None
    if len(roi) != 4:
        raise ValueError("roi must be a tuple/list: (x, y, w, h)")
    x, y, w, h = [int(round(v)) for v in roi]
    x = max(0, min(x, image_width - 1))
    y = max(0, min(y, image_height - 1))
    w = max(1, min(w, image_width - x))
    h = max(1, min(h, image_height - y))
    return (x, y, w, h)


def expand_bbox_to_roi(bbox, image_width: int, image_height: int,
                       expand: float) -> Optional[Roi]:
    """Grow one tag bbox around its center into a next-frame dynamic ROI."""
    x, y, w, h = [float(v) for v in bbox]
    cx = x + w / 2.0
    cy = y + h / 2.0
    nw = max(1.0, w * expand)
    nh = max(1.0, h * expand)
    nx = cx - nw / 2.0
    ny = cy - nh / 2.0
    return normalize_roi((nx, ny, nw, nh), image_width, image_height)


def expand_bboxes_to_roi(bboxes: Sequence, image_width: int,
                         image_height: int, expand: float) -> Optional[Roi]:
    """Union multiple tag bboxes and grow them into one dynamic ROI."""
    if not bboxes:
        return None
    boxes = np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
    x0 = np.min(boxes[:, 0])
    y0 = np.min(boxes[:, 1])
    x1 = np.max(boxes[:, 0] + boxes[:, 2])
    y1 = np.max(boxes[:, 1] + boxes[:, 3])
    return expand_bbox_to_roi(
        (x0, y0, x1 - x0, y1 - y0), image_width, image_height, expand
    )


class RoiTracker:
    """Owns the dynamic-ROI state machine used between frames.

    The decision order in next_roi() mirrors the historical estimator
    behavior: explicit argument > periodic full scan > dynamic ROI >
    configured static ROI > full frame.
    """

    def __init__(self, enabled: bool = False, expand: float = 1.5,
                 miss_fallback: int = 3, full_scan_interval: int = 10,
                 config_roi: Optional[Sequence[int]] = None):
        self.enabled = bool(enabled)
        self.expand = float(expand)
        self.miss_fallback = int(miss_fallback)
        self.full_scan_interval = int(full_scan_interval)
        self.config_roi = config_roi
        self._last_roi: Optional[Roi] = None
        self._miss_count = 0
        self._frame_index = 0

    @property
    def frame_index(self) -> int:
        return self._frame_index

    @property
    def miss_count(self) -> int:
        return self._miss_count

    @property
    def last_roi(self) -> Optional[Roi]:
        return self._last_roi

    def reset(self):
        """Clear all tracking state (e.g. when the scene/target changes)."""
        self._last_roi = None
        self._miss_count = 0
        self._frame_index = 0

    def next_roi(self, explicit_roi, image_width: int,
                 image_height: int) -> Tuple[Optional[Roi], str]:
        """Decide the ROI for the next frame.

        Returns (roi, source) where roi is None for a full-frame scan and
        source is one of "argument", "full_scan", "dynamic", "config",
        "full".
        """
        self._frame_index += 1
        force_full_scan = (
            explicit_roi is None
            and self.enabled
            and self.full_scan_interval > 0
            and self._frame_index % self.full_scan_interval == 0
        )
        if explicit_roi is not None:
            return normalize_roi(explicit_roi, image_width, image_height), "argument"
        if force_full_scan:
            return None, "full_scan"
        if self.enabled and self._last_roi is not None:
            return normalize_roi(self._last_roi, image_width, image_height), "dynamic"
        if self.config_roi is not None:
            return normalize_roi(self.config_roi, image_width, image_height), "config"
        return None, "full"

    def on_detected(self, bboxes: Sequence, image_width: int,
                    image_height: int):
        """Update tracking after a frame with usable detections.

        bboxes should cover every tracked tag (before selection
        truncation) so the next dynamic ROI contains all of them.
        """
        if not self.enabled:
            return
        self._miss_count = 0
        self._last_roi = expand_bboxes_to_roi(
            bboxes, image_width, image_height, self.expand
        )

    def on_miss(self):
        """Update tracking after a frame without usable detections."""
        if not self.enabled:
            return
        self._miss_count += 1
        if self._miss_count >= self.miss_fallback:
            self._last_roi = None

    def state_dict(self) -> dict:
        """Snapshot used for the metadata["dynamic_roi"] block."""
        return {
            "enabled": self.enabled,
            "expand": self.expand,
            "miss_fallback": self.miss_fallback,
            "full_scan_interval": self.full_scan_interval,
            "frame_index": self._frame_index,
            "miss_count": self._miss_count,
            "next_roi": self._last_roi,
        }
