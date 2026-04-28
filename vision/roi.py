"""ROI tracking for accelerated AprilTag detection.

RoiTracker: single-tag ROI tracking with center-of-mass.
MultiRoiTracker: adaptive multi-tag tracking with union / per_tag modes.
DetectionSession: bundles a detector with per-session tracker instances.
"""

import numpy as np


class RoiTracker:
    """Track a single tag center for ROI-based detection acceleration."""

    def __init__(self):
        self.tracking = False
        self.cx = 0
        self.cy = 0

    def crop(self, image, size):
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
        if corners and len(corners) > 0:
            c = corners[0].reshape(4, 2)
            self.cx = int(c[:, 0].mean())
            self.cy = int(c[:, 1].mean())
            self.tracking = True

    def reset(self):
        self.tracking = False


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

    State machine invariants:
      - tags dict is ONLY populated from full-frame scan results (mode="full").
        ROI-mode detections (union/per_tag) only UPDATE existing entries, never add.
      - _pending_full MUST be cleared before mode decision (checked before
        mode="full" periodic trigger, so it can't be overwritten).
      - mode transitions: full→union (after successful full scan with tags),
        union→per_tag (when union area exceeds threshold),
        any→full (on tag loss / pending_full / periodic interval).
      - check_completeness returns False when any tracked tag is missing from
        detection results, triggering force_full_frame for the next frame.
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

        if len(self.tags) == 0:
            self.mode = "full"
        elif self.mode == "full":
            self.mode = "union"

    def get_rois(self, image_shape):
        h, w = image_shape[:2]
        frame_area = h * w
        n = len(self.tags)
        roi_size = self.roi_size

        if n == 0:
            return []

        if n == 1:
            _, state = next(iter(self.tags.items()))
            half = max(roi_size // 2, int(state["size_px"] * 1.2))
            return [_square_roi(state["cx"], state["cy"], half * 2, w, h)]

        all_cx = [s["cx"] for s in self.tags.values()]
        all_cy = [s["cy"] for s in self.tags.values()]
        max_sz = max(s["size_px"] for s in self.tags.values())
        pad = max_sz * 1.5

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
                half = max(roi_size // 2, int(state["size_px"] * 1.2))
                rois.append(_square_roi(state["cx"], state["cy"], half * 2, w, h))
            return rois

    def check_completeness(self, detected_ids):
        if not self.tags:
            return detected_ids is not None and len(detected_ids) > 0
        if detected_ids is None:
            return False
        detected_set = set(int(d[0]) for d in detected_ids)
        tracked_set = set(self.tags.keys())
        return tracked_set.issubset(detected_set)

    def force_full_frame(self):
        self._pending_full = True

    def reset(self):
        self.tags.clear()
        self.mode = "full"
        self.frame_count = 0
        self._pending_full = False

    @property
    def active(self):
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


class DetectionSession:
    """Bundles a detector with per-session ROI tracker instances.

    Each call to create_detector() returns a fresh session with clean
    tracker state — no cross-sample state pollution.
    """

    def __init__(self, detector, config=None):
        self.detector = detector
        self.config = config
        self.roi_tracker = RoiTracker()
        self.multi_roi_tracker = MultiRoiTracker()
