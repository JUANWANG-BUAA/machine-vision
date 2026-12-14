"""Shared helpers for workflow tasks."""

from __future__ import annotations

import csv
import glob
import json
import os
import re

import cv2

from release import draw_result
from vision.drawing import COLORS, draw_badge


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
CSV_FIELDS = [
    "image", "true_m", "detected", "tag_count", "tag_id", "distance_m",
    "depth_m", "error_m", "abs_error_mm", "reprojection_error_px",
    "held", "roi_source", "tvec", "rvec", "error",
]


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def collect_images(patterns):
    paths = []
    for pattern in patterns:
        if os.path.isdir(pattern):
            for ext in IMAGE_EXTS:
                paths.extend(glob.glob(os.path.join(pattern, f"*{ext}")))
        else:
            paths.extend(glob.glob(pattern))
    return sorted({p for p in paths if os.path.splitext(p)[1].lower() in IMAGE_EXTS})


def parse_distance_m(path):
    name = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"(?:^|[_-])d(\d+(?:\.\d+)?)(m|cm|mm)?(?:$|[_-])", name, re.I)
    if not m:
        return None
    value_text, unit = m.group(1), (m.group(2) or "").lower()
    value = float(value_text)
    if unit == "m":
        return value
    if unit == "cm":
        return value / 100.0
    if unit == "mm":
        return value / 1000.0
    return value if "." in value_text else value / 100.0


def pose_distance(pose):
    return pose.effective_distance_m


def pose_depth(pose):
    return pose.effective_depth_m


def iter_frame_results(estimator, paths, roi=None):
    """Yield (path, FrameResult) for each readable image in paths.

    Tracking state is reset before every frame so each image is treated
    as an independent sample.
    """
    for path in paths:
        frame = cv2.imread(path)
        if frame is None:
            continue
        estimator.reset_tracking()
        yield path, estimator.process_frame(frame, roi=roi)


def _fmt_m(value):
    return "NA" if value is None else f"{value:.4f}m"


def print_result(result):
    print(f"detected: {result.detected}")
    if result.error:
        print(f"error: {result.error}")
    print(f"roi_source: {result.metadata.get('roi_source')}")
    print(f"timing_ms: {result.metadata.get('timing_ms')}")
    for idx, tag in enumerate(result.tags):
        pose = tag.pose
        reproj = pose.reprojection_error_px
        reproj_s = "NA" if reproj is None else f"{reproj:.3f}px"
        print(
            f"tag[{idx}] id={tag.tag_id} distance={_fmt_m(pose_distance(pose))} "
            f"depth={_fmt_m(pose_depth(pose))} reproj={reproj_s} "
            f"held={pose.held}"
        )


def write_json(path, data):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"saved: {path}")


def draw_roi_overlay(image, result):
    out = draw_result(image, result, copy=True)
    current = result.metadata.get("roi")
    next_roi = result.metadata.get("dynamic_roi", {}).get("next_roi")
    specs = (
        ("CURRENT ROI", current, (220, 80, 240), True),
        ("NEXT ROI", next_roi, (250, 175, 45), False),
    )
    for label, roi, color, place_top in specs:
        if roi is None:
            continue
        x, y, w, h = [int(v) for v in roi]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)
        badge_y = max(4, y - 28) if place_top else min(out.shape[0] - 28, y + h + 4)
        draw_badge(
            out, f"{label} {w}x{h}", (x, badge_y),
            bg_color=COLORS["panel_bg"],
            text_color=color,
            border_color=color,
            scale=0.48,
            pad_x=6,
            pad_y=4,
        )
    return out


def result_row(path, true_m, result):
    row = {
        "image": path,
        "true_m": true_m,
        "detected": result.detected,
        "tag_count": len(result.tags),
        "roi_source": result.metadata.get("roi_source"),
        "error": result.error,
    }
    if not result.tags:
        return row

    tag = result.tags[0]
    pose = tag.pose
    measured = pose_distance(pose)
    row.update({
        "tag_id": tag.tag_id,
        "distance_m": measured,
        "depth_m": pose_depth(pose),
        "reprojection_error_px": pose.reprojection_error_px,
        "held": pose.held,
        "tvec": json.dumps(pose.tvec),
        "rvec": json.dumps(pose.rvec),
    })
    if true_m is not None and measured is not None:
        row["error_m"] = measured - true_m
        row["abs_error_mm"] = abs(measured - true_m) * 1000.0
    return row


def write_rows_csv(path, rows, fieldnames=CSV_FIELDS):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def percentile(values, pct):
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]
