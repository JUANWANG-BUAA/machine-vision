"""Dynamic ROI debug workflow."""

from __future__ import annotations

import json
import os

import cv2

from release import AprilTagEstimator
from release.config import load_config, merge_dict
from sim.markers import make_marker_frame

from .common import draw_roi_overlay, ensure_dir, write_rows_csv


CSV_FIELDS = ["frame", "visible_tags", "detected_tags", "roi_source", "roi", "next_roi"]


def run_roi_debug(settings):
    # Merge order matters: the task-forced dynamic-ROI values must win over
    # user config_overrides, so user overrides are the merge base and the
    # forced values are applied on top.
    overrides = merge_dict(settings.config_overrides, {
        "detection": {
            "dynamic_roi": {"enabled": True, "full_scan_interval": 3, "expand": 1.5}
        },
        "tag": {"target_ids": None},
        "selection": {"max_tags": None},
    })
    config = load_config(settings.config_path, overrides)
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
    write_rows_csv(os.path.join(settings.output_dir, "roi_debug.csv"), rows,
                   fieldnames=CSV_FIELDS)
    print("ROI debug sequence:")
    for row in rows:
        print(row)
    print(f"saved: {out_dir}")
