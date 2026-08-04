"""Generate curated demo images for README and presentations."""

from __future__ import annotations

import itertools
import statistics

import cv2
import numpy as np

import _context

ROOT = _context.ROOT

from release import AprilTagEstimator, draw_result, load_config
from runner.benchmark import time_frames
from runner.common import (
    collect_images,
    iter_frame_results,
    parse_distance_m,
    result_row,
)
from runner.evaluate import summary_for_rows, valid_rows
from runner.plot import import_pyplot
from sim.markers import MARKER_SIZE, MARKER_SLOTS, make_marker_frame
from vision.drawing import put_text_outlined

plt = import_pyplot()

CONFIG_PATH = ROOT / "release" / "default_config.json"
ASSET_DIR = ROOT / "examples" / "assets"
CURRENT_ROI_COLOR = (255, 0, 255)
NEXT_ROI_COLOR = (255, 180, 0)
BENCH_LOOPS = 120
BENCH_WARMUP = 10


def demo_config(extra=None):
    overrides = {"tag": {"target_ids": None}, "selection": {"max_tags": None}}
    if extra:
        overrides.update(extra)
    return load_config(str(CONFIG_PATH), overrides)


def save_image(path, image, max_width=1280, quality=92):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        image = cv2.resize(image, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    print(f"saved: {path.relative_to(ROOT)}")


def add_title(image, title, subtitle=""):
    out = image.copy()
    h, w = out.shape[:2]
    band_h = 66 if subtitle else 46
    band = np.zeros((band_h, w, 3), dtype=np.uint8)
    cv2.putText(band, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, (255, 255, 255), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(band, subtitle, (16, 56), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (180, 220, 255), 1, cv2.LINE_AA)
    return np.vstack([band, out])


def draw_roi(image, roi, label, color, thickness=3):
    if roi is None:
        return
    x, y, w, h = [int(round(v)) for v in roi]
    cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)
    put_text_outlined(image, f"{label}  x={x} y={y} w={w} h={h}",
                      (x + 8, max(30, y - 12)), color, scale=0.58, thickness=2)


def detection_asset(image_path, output_name, title):
    config = demo_config()
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise SystemExit(f"cannot read image: {image_path}")
    result = AprilTagEstimator(config).process_frame(frame)
    debug = draw_result(frame, result, show_axes=True, show_panel=True)
    tags = ", ".join(str(tag.tag_id) for tag in result.tags) or "none"
    subtitle = f"detected={result.detected} tags={tags} roi={result.metadata.get('roi_source')}"
    save_image(ASSET_DIR / output_name, add_title(debug, title, subtitle))


def distance_plot_asset():
    config = demo_config()
    estimator = AprilTagEstimator(config)
    paths = collect_images([str(ROOT / "data" / "real_distance" / "*.jpg")])
    rows = [
        result_row(path, parse_distance_m(path), result)
        for path, result in iter_frame_results(estimator, paths)
    ]
    valid = valid_rows(rows)
    if not valid:
        raise SystemExit("no valid real-distance samples for distance plot")
    summary = summary_for_rows(rows)

    order = np.argsort([row["true_m"] for row in valid])
    xs = np.asarray([valid[i]["true_m"] for i in order])
    ys = np.asarray([valid[i]["distance_m"] for i in order])
    errors = (ys - xs) * 1000.0
    mean_abs = summary["mean_abs_error_mm"]
    rmse = summary["rmse_mm"]
    lo, hi = min(xs.tolist() + ys.tolist()), max(xs.tolist() + ys.tolist())

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    ax = axes[0]
    ax.scatter(xs, ys, s=52, color="#1f77b4", label="measured")
    ax.plot([lo, hi], [lo, hi], "--", color="#222222", linewidth=1.2, label="ideal")
    ax.set_xlabel("True distance (m)")
    ax.set_ylabel("Measured distance (m)")
    ax.set_title("Measured vs True")
    ax.grid(True, alpha=0.28)
    ax.legend()
    ax.text(0.04, 0.96, f"n={len(xs)}  mean abs={mean_abs:.1f} mm  RMSE={rmse:.1f} mm",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9})
    ax = axes[1]
    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.plot(xs, errors, "o-", color="#d62728", linewidth=1.6)
    ax.fill_between(xs, -mean_abs, mean_abs, color="#d62728", alpha=0.12,
                    label=f"mean abs {mean_abs:.1f} mm")
    ax.set_xlabel("True distance (m)")
    ax.set_ylabel("Error (mm)")
    ax.set_title("Residual Error")
    ax.grid(True, alpha=0.28)
    ax.legend()
    fig.suptitle("Real Dataset Distance Report", y=0.98, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = ASSET_DIR / "distance_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"saved: {path.relative_to(ROOT)}")


def roi_sequence_asset():
    config = demo_config({
        "detection": {
            "dynamic_roi": {"enabled": True, "full_scan_interval": 3, "expand": 1.5}
        },
    })
    estimator = AprilTagEstimator(config)
    frames = []
    for idx, tag_ids in enumerate([[0], [0, 1], [0, 1], [0, 1]]):
        frame = make_marker_frame(config, tag_ids)
        result = estimator.process_frame(frame)
        debug = draw_result(frame, result, show_panel=True)
        draw_roi(debug, result.metadata.get("roi"), "current ROI", CURRENT_ROI_COLOR, 4)
        draw_roi(debug, result.metadata.get("dynamic_roi", {}).get("next_roi"),
                 "next union ROI", NEXT_ROI_COLOR, 4)
        for tag_id in tag_ids:
            sx, sy = MARKER_SLOTS[tag_id]
            visible = any(tag.tag_id == tag_id for tag in result.tags)
            label = f"visible tag {tag_id}" if visible else f"visible tag {tag_id} outside ROI"
            color = (0, 180, 0) if visible else (0, 0, 255)
            cv2.rectangle(debug, (sx, sy), (sx + MARKER_SIZE, sy + MARKER_SIZE),
                          color, 2, cv2.LINE_AA)
            put_text_outlined(debug, label, (sx, sy - 16), color, scale=0.68, thickness=2)
        detected = [tag.tag_id for tag in result.tags]
        if result.metadata.get("roi_source") == "dynamic" and len(detected) < len(tag_ids):
            note = "dynamic crop misses new tag"
        elif result.metadata.get("roi_source") == "full_scan":
            note = "periodic full scan restores multi-tag union"
        else:
            note = "tracking"
        title = f"frame {idx}: visible={tag_ids} detected={detected} source={result.metadata.get('roi_source')} - {note}"
        debug = add_title(debug, title)
        debug = cv2.resize(debug, (640, int(debug.shape[0] * 640 / debug.shape[1])),
                           interpolation=cv2.INTER_AREA)
        frames.append(debug)
    top = np.hstack(frames[:2])
    bottom = np.hstack(frames[2:])
    sheet = np.vstack([top, bottom])
    save_image(ASSET_DIR / "roi_full_scan_sequence.jpg", sheet, max_width=1400, quality=92)


def multitag_union_roi_asset():
    config = demo_config({
        "detection": {"dynamic_roi": {"enabled": True, "expand": 1.5}},
    })
    frame = make_marker_frame(config, [0, 1])
    result = AprilTagEstimator(config).process_frame(frame)
    debug = draw_result(frame, result, show_axes=False, show_panel=True)
    draw_roi(debug, result.metadata.get("dynamic_roi", {}).get("next_roi"),
             "next frame union ROI", NEXT_ROI_COLOR, 5)
    for tag in result.tags:
        x, y, w, h = [int(round(v)) for v in tag.bbox]
        put_text_outlined(debug, f"bbox contributes tag {tag.tag_id}",
                          (x, y + h + 28), (0, 130, 255), scale=0.68, thickness=2)
    subtitle = "All detected tag boxes are merged, expanded, and reused as the next dynamic ROI"
    save_image(ASSET_DIR / "multitag_union_roi.jpg",
               add_title(debug, "Multi-tag Union ROI", subtitle),
               max_width=1280, quality=92)


def _union_rois(rois):
    """Bounding union of (x, y, w, h) rectangles; None entries ignored."""
    rois = [roi for roi in rois if roi is not None]
    if not rois:
        return None
    arr = np.asarray(rois, dtype=np.float64).reshape(-1, 4)
    x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x1 = float((arr[:, 0] + arr[:, 2]).max())
    y1 = float((arr[:, 1] + arr[:, 3]).max())
    return (int(x0), int(y0), max(1, int(x1 - x0)), max(1, int(y1 - y0)))


def _bench(config, frames, roi):
    estimator = AprilTagEstimator(config)
    stream = itertools.islice(itertools.cycle(frames), BENCH_WARMUP + BENCH_LOOPS)
    times, _ = time_frames(estimator, stream, roi=roi, warmup=BENCH_WARMUP)
    mean_ms = statistics.mean(times)
    return mean_ms, 1000.0 / mean_ms


def optimization_plot_asset():
    config = demo_config({
        "detection": {"dynamic_roi": {"enabled": True, "expand": 1.5}},
    })
    paths = collect_images([str(ROOT / "data" / "real_distance" / "*.jpg")])
    estimator = AprilTagEstimator(config)
    frames = []
    next_rois = []
    for path in paths:
        frame = cv2.imread(path)
        if frame is None:
            continue
        frames.append(frame)
        result = estimator.process_frame(frame)
        next_rois.append(result.metadata.get("dynamic_roi", {}).get("next_roi"))
    roi = _union_rois(next_rois)
    if not frames or roi is None:
        raise SystemExit("cannot build benchmark frames or ROI")

    full_mean, full_fps = _bench(config, frames, roi=None)
    crop_mean, crop_fps = _bench(config, frames, roi=roi)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    labels = ["Full frame", "Union ROI"]
    colors = ["#8c564b", "#2ca02c"]

    ax = axes[0]
    bars = ax.bar(labels, [full_mean, crop_mean], color=colors)
    ax.set_ylabel("Mean latency (ms/frame)")
    ax.set_title("Latency")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, [full_mean, crop_mean]):
        ax.text(bar.get_x() + bar.get_width() / 2, value,
                f"{value:.2f} ms", ha="center", va="bottom", fontsize=10)

    ax = axes[1]
    bars = ax.bar(labels, [full_fps, crop_fps], color=colors)
    ax.set_ylabel("Throughput (FPS)")
    ax.set_title("Throughput")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, [full_fps, crop_fps]):
        ax.text(bar.get_x() + bar.get_width() / 2, value,
                f"{value:.1f}", ha="center", va="bottom", fontsize=10)

    preview = frames[0].copy()
    draw_roi(preview, roi, "benchmark ROI", NEXT_ROI_COLOR, 6)
    axes[2].imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Union ROI Preview")
    axes[2].axis("off")

    speedup = full_mean / crop_mean
    fig.suptitle(f"Full Frame vs ROI Optimization  -  speedup {speedup:.2f}x",
                 y=0.98, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = ASSET_DIR / "optimization_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"saved: {path.relative_to(ROOT)}")


def main():
    detection_asset(ROOT / "data" / "images" / "test_000.png",
                    "synthetic_detection.jpg",
                    "Synthetic AprilTag Detection")
    detection_asset(ROOT / "data" / "real_distance" / "d050_001.jpg",
                    "real_detection.jpg",
                    "Real Image Detection")
    roi_sequence_asset()
    multitag_union_roi_asset()
    distance_plot_asset()
    optimization_plot_asset()


if __name__ == "__main__":
    main()
