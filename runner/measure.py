"""Image and folder measurement workflows."""

from __future__ import annotations

import os

import cv2

from release import AprilTagEstimator

from .common import (
    collect_images,
    draw_roi_overlay,
    ensure_dir,
    load_release_config,
    parse_distance_m,
    print_result,
    result_row,
    write_json,
    write_rows_csv,
)
from .evaluate import summary_for_rows
from .plot import save_distance_plot


def run_image(settings):
    frame = cv2.imread(settings.image_path)
    if frame is None:
        raise SystemExit(f"cannot read image: {settings.image_path}")
    result = AprilTagEstimator(load_release_config(settings)).process_frame(frame, roi=settings.roi)
    print_result(result)
    write_json(os.path.join(settings.output_dir, "image_result.json"), result.to_dict())
    cv2.imwrite(os.path.join(ensure_dir(settings.output_dir), "image_debug.jpg"), draw_roi_overlay(frame, result))


def run_folder(settings):
    images = collect_images(settings.image_patterns)
    if not images:
        raise SystemExit(f"no images found: {settings.image_patterns}")
    estimator = AprilTagEstimator(load_release_config(settings))
    rows = []
    debug_dir = ensure_dir(os.path.join(settings.output_dir, "debug"))
    for path in images:
        frame = cv2.imread(path)
        if frame is None:
            continue
        estimator.reset_tracking()
        result = estimator.process_frame(frame, roi=settings.roi)
        rows.append(result_row(path, parse_distance_m(path), result))
        if settings.save_debug_images:
            cv2.imwrite(os.path.join(debug_dir, os.path.basename(path)), draw_roi_overlay(frame, result))

    write_rows_csv(os.path.join(settings.output_dir, "details.csv"), rows)
    summary = summary_for_rows(rows)
    write_json(os.path.join(settings.output_dir, "summary.json"), summary)
    if summary["valid_labels"]:
        print(
            f"images={summary['images']} detected={summary['detected']} "
            f"mean_abs={summary['mean_abs_error_mm']:.1f}mm "
            f"rmse={summary['rmse_mm']:.1f}mm max_abs={summary['max_abs_error_mm']:.1f}mm"
        )
    else:
        print(f"images={summary['images']} detected={summary['detected']}")
    save_distance_plot(os.path.join(settings.output_dir, "distance_plot.png"), rows, settings)
