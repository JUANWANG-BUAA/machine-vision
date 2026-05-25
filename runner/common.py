"""Shared helpers for workflow tasks."""

from __future__ import annotations

import csv
import glob
import json
import os
import re
from copy import deepcopy

import cv2

from release import draw_result
from release.config import VisionConfig


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
CSV_FIELDS = [
    "image", "true_m", "detected", "tag_count", "tag_id", "distance_m",
    "depth_m", "error_m", "abs_error_mm", "reprojection_error_px",
    "held", "roi_source", "tvec", "rvec", "error",
]


def merge_dict(base, updates):
    result = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def load_release_config(settings):
    with open(settings.config_path, "r", encoding="utf-8") as f:
        return VisionConfig.from_dict(merge_dict(json.load(f), settings.config_overrides))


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
    return pose.distance_corrected_m or pose.distance_m


def pose_depth(pose):
    return pose.depth_corrected_m or pose.depth_m


def print_result(result):
    print(f"detected: {result.detected}  error: {result.error}")
    print(f"roi_source: {result.metadata.get('roi_source')}")
    print(f"timing_ms: {result.metadata.get('timing_ms')}")
    for idx, tag in enumerate(result.tags):
        pose = tag.pose
        print(
            f"tag[{idx}] id={tag.tag_id} distance={pose_distance(pose):.4f}m "
            f"depth={pose_depth(pose):.4f}m reproj={pose.reprojection_error_px:.3f}px "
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
    for label, roi, color in (
        ("current_roi", current, (255, 0, 255)),
        ("next_roi", next_roi, (255, 180, 0)),
    ):
        if roi is None:
            continue
        x, y, w, h = [int(v) for v in roi]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)
        cv2.putText(out, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2, cv2.LINE_AA)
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


def write_rows_csv(path, rows):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def percentile(values, pct):
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]
