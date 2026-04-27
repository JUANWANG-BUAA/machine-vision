# Adaptive Multi-ROI Tracking for AprilTag Detection

Date: 2026-04-27

## Motivation

Current ROI tracker (`RoiTracker` in `vision/detector.py`) tracks only a single tag center. When multiple tags are present:

| Scenario | Pixels scanned | Typical FPS (RPi4 1080p) |
|----------|---------------|---------------------------|
| No ROI (multi-tag fallback) | 2.07M (full frame) | ~15 FPS |
| Single-tag ROI (original) | 250K (500×500) | ~30 FPS |

Goal: recover most of the ROI speedup when 2+ tags are in frame.

## Design: Adaptive Hybrid ROI

### Strategy Selection

```
Frame 1: Full-frame detection
  ↓
  Learn tag positions, compute bounding boxes
  ↓
  if union_box_area < frame_area × 0.6:
      → Mode UNION: single enlarged ROI
  else:
      → Mode PER_TAG: individual ROIs per tag

Frame 2-N:
  UNION mode:  detect on single ROI → check all tags present → fallback on loss
  PER_TAG mode: detect on each ROI sequentially → check each tag present
  ↓
  Every 30th frame: full-frame scan (catch newly entered tags)
  ↓
  Any tag lost: immediate full-frame recovery
```

### UNION Mode

```
Tags clustered together:
  ┌─────────────────────────┐
  │                         │
  │   ┌─────────────────┐   │
  │   │ ┌─────┐ ┌─────┐ │   │
  │   │ │ Tag0│ │ Tag1│ │   │  ← union bounding box
  │   │ └─────┘ │     │ │   │    + 50% padding
  │   │         │Tag2 │ │   │
  │   │         └─────┘ │   │
  │   └─────────────────┘   │
  │                         │
  └─────────────────────────┘

  Single detectMarkers() call on cropped region.
  Fastest when tags are close (< 60% frame area).
```

### PER_TAG Mode

```
Tags spread apart:
  ┌─────────────────────────┐
  │  ┌─────┐                │
  │  │Tag0 │                │  ← individual ROI 500×500
  │  └─────┘                │     centered on predicted position
  │                         │
  │           ┌─────┐       │
  │           │Tag1 │       │  ← each ROI gets one detectMarkers()
  │           └─────┘       │
  │                         │
  │                ┌─────┐  │
  │                │Tag2 │  │
  │                └─────┘  │
  └─────────────────────────┘

  N × detectMarkers() on N small regions.
  Total pixels = N × 250K, still << 2.07M for N < 8.
```

### Motion Prediction

Each tag's ROI center uses EMA of previous positions:

```python
pred_cx = alpha * current_cx + (1 - alpha) * prev_cx
pred_cy = alpha * current_cy + (1 - alpha) * prev_cy
```

ROI is centered on predicted position with padding proportional to tag size (e.g., 150% of tag edge length).

### Fallback Triggers

| Condition | Action |
|-----------|--------|
| Any tracked tag not detected in its ROI | Immediate full-frame scan |
| Frame counter % 30 == 0 | Scheduled full-frame scan |
| ROI mode change (layout shift) | Full-frame to re-learn positions |
| `_roi_tracker.reset()` called externally | Full-frame on next call |

## Implementation Plan

### 1. `vision/detector.py` — `MultiRoiTracker` class

```python
class MultiRoiTracker:
    """Adaptive multi-ROI tracker for multiple AprilTags."""
    
    def __init__(self):
        self.tags = {}          # {tag_id: RoiState}
        self.mode = "full"      # "full" | "union" | "per_tag"
        self.frame_count = 0
        self.full_frame_every = 30
    
    def update(self, corners, ids):
        """Update tracked tag states from detection results."""
        ...
    
    def get_rois(self, frame_shape):
        """Return list of (roi_slice, ox, oy) for current mode."""
        ...
    
    def check_completeness(self, detected_ids):
        """Check if all tracked tags were found. Returns bool."""
        ...
    
    def force_full_frame(self):
        """Force next detection to be full-frame."""
        ...
```

### 2. `vision/detector.py` — Refactor `_detect_aruco` / `_detect_apriltag`

Replace single-ROI logic with multi-ROI dispatch:

```python
def _detect_aruco(image, detector, config):
    cfg = config or get_config()
    detector = detector or _create_aruco(cfg)
    
    roi_cfg = getattr(cfg.detection, "roi", {})
    if not roi_cfg.get("enabled", False):
        # Full-frame only
        ...
    
    tracker = _get_multi_tracker()
    
    if tracker.mode == "full":
        result = _detect_full(image, ...)
        tracker.update(result.corners, result.ids)
        return result
    
    # ROI mode(s)
    rois = tracker.get_rois(image.shape)
    all_corners, all_ids = [], []
    for roi_slice, ox, oy in rois:
        partial = _detect_on_roi(roi_slice, ...)
        offset_corners(partial, ox, oy)
        all_corners.extend(...)
        all_ids.extend(...)
    
    if tracker.check_completeness(all_ids):
        tracker.update(all_corners, all_ids)
        return all_corners, merge_ids(all_ids)
    
    # Fallback: full-frame
    tracker.force_full_frame()
    return _detect_full(image, ...)
```

### 3. Configuration (`pipeline_config.json`)

```json
"detection": {
    "roi": {
        "enabled": true,
        "size": 500,
        "multi_mode": "adaptive",     // "adaptive" | "union" | "per_tag" | "off"
        "union_area_threshold": 0.6,  // switch to per_tag if union > 60% frame
        "full_frame_interval": 30,    // full scan every N frames
        "prediction_alpha": 0.7       // EMA alpha for position prediction
    }
}
```

### 4. Expected Performance

RPi4, 1080p, 0.1m tags:

| Tags | Layout | Mode | Pixels scanned | Est. FPS |
|------|--------|------|---------------|----------|
| 1 | — | single ROI | 250K | 30 |
| 2 | close | union | 350K | 28 |
| 2 | far apart | 2× per_tag | 500K | 24 |
| 3 | close | union | 500K | 24 |
| 3 | far apart | 3× per_tag | 750K | 20 |
| 5 | close | union | 800K | 18 |
| 5 | far apart | 5× per_tag | 1.25M | 14 |

### 5. Migration Path

- `RoiTracker` (current single-tag) stays as-is for backward compat
- `MultiRoiTracker` is new, used when `roi.multi_mode != "off"`
- Detection functions dispatch to old or new tracker based on config
- `_roi_or_full()` helper updated to accept multi-ROI tracker

### 6. Files Changed

| File | Change |
|------|--------|
| `vision/detector.py` | Add `MultiRoiTracker`, update `_roi_or_full`, `_detect_aruco`, `_detect_apriltag` |
| `pipeline_config.json` | Add `roi.multi_*` fields |
| `config.py` | Update `DetectionConfig` defaults |
