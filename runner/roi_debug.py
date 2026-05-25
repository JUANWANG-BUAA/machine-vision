"""Dynamic ROI debug workflow."""

from __future__ import annotations

import csv
import json
import os

import cv2
import numpy as np

from release import AprilTagEstimator
from release.config import VisionConfig

from .common import draw_roi_overlay, ensure_dir, merge_dict


def make_marker_frame(config, tag_ids):
    dictionary = cv2.aruco.getPredefinedDictionary(config.tag.family_id)
    image = np.full((1080, 1920, 3), 255, np.uint8)
    slots = {0: (250, 450), 1: (1450, 450)}
    for tag_id in tag_ids:
        marker = cv2.aruco.generateImageMarker(dictionary, tag_id, 180)
        marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        x, y = slots[tag_id]
        image[y:y + 180, x:x + 180] = marker
    return image


def run_roi_debug(settings):
    with open(settings.config_path, encoding="utf-8") as f:
        raw = json.load(f)
    overrides = merge_dict(settings.config_overrides, {
        "detection": {
            "dynamic_roi": {"enabled": True, "full_scan_interval": 3, "expand": 1.5}
        },
        "tag": {"target_ids": None},
        "selection": {"max_tags": None},
    })
    config = VisionConfig.from_dict(merge_dict(raw, overrides))
    estimator = AprilTagEstimator(config)
    sequence = [[0], [0, 1], [0, 1], [0, 1]]
    out_dir = ensure_dir(os.path.join(settings.output_dir, "roi_debug"))
    rows = []
    for idx, tag_ids in enumerate(sequence):
        frame = make_marker_frame(config, tag_ids)
        result = estimator.process_frame(frame)
        rows.append({
            "frame": idx,
            "visible_tags": json.dumps(tag_ids),
            "detected_tags": json.dumps([tag.tag_id for tag in result.tags]),
            "roi_source": result.metadata.get("roi_source"),
            "roi": json.dumps(result.metadata.get("roi")),
            "next_roi": json.dumps(result.metadata.get("dynamic_roi", {}).get("next_roi")),
        })
        cv2.imwrite(os.path.join(out_dir, f"frame_{idx:02d}.jpg"), draw_roi_overlay(frame, result))
    ensure_dir(settings.output_dir)
    with open(os.path.join(settings.output_dir, "roi_debug.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("ROI debug sequence:")
    for row in rows:
        print(row)
    print(f"saved: {out_dir}")
