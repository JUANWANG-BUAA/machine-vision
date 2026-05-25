"""Generate curated demo images for README and presentations."""

from __future__ import annotations

import json
import os
import statistics
import time

import cv2
import numpy as np

import _context

ROOT = _context.ROOT
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data" / "results" / ".matplotlib"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from release import AprilTagEstimator, draw_result
from release.config import VisionConfig
from runner.common import collect_images, merge_dict, parse_distance_m
from runner.roi_debug import make_marker_frame


CONFIG_PATH = ROOT / "release" / "default_config.json"
ASSET_DIR = ROOT / "examples" / "assets"
CORNER_NAMES = ("C0", "C1", "C2", "C3")
MARKER_SLOTS = {0: (250, 450), 1: (1450, 450)}
MARKER_SIZE = 180


def load_config(overrides=None):
    with CONFIG_PATH.open(encoding="utf-8") as f:
        raw = json.load(f)
    return VisionConfig.from_dict(merge_dict(raw, overrides or {}))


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


def put_label(image, text, org, color, scale=0.62, thickness=2):
    x, y = int(org[0]), int(org[1])
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (20, 20, 20), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_roi(image, roi, label, color, thickness=3):
    if roi is None:
        return
    x, y, w, h = [int(round(v)) for v in roi]
    cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)
    put_label(image, f"{label}  x={x} y={y} w={w} h={h}",
              (x + 8, max(30, y - 12)), color, 0.58, 2)


def info_panel(image, rows, x=18, y=18):
    line_h = 24
    width = max(360, max(cv2.getTextSize(row, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
                         for row in rows) + 32)
    height = line_h * len(rows) + 20
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.62, image, 0.38, 0, image)
    cv2.rectangle(image, (x, y), (x + width, y + height), (255, 255, 255), 1)
    for idx, row in enumerate(rows):
        cv2.putText(image, row, (x + 14, y + 26 + idx * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)


def fmt_num(value, unit="", digits=3):
    return "NA" if value is None else f"{float(value):.{digits}f}{unit}"


def draw_tag_details(image, result, show_axes=True):
    out = image.copy()
    camera = result.camera or {}
    K = camera.get("K")
    dist = camera.get("dist_coeffs_used_for_pose")
    tag_size = float(result.metadata.get("tag_size_m", 0.1))
    colors = [(0, 220, 255), (60, 180, 75), (255, 120, 40), (180, 80, 255)]

    for idx, tag in enumerate(result.tags):
        color = colors[idx % len(colors)]
        pts = np.asarray(tag.corners, dtype=np.int32).reshape(4, 2)
        cv2.polylines(out, [pts], True, color, 3, cv2.LINE_AA)
        for name, pt in zip(CORNER_NAMES, pts):
            cv2.circle(out, tuple(pt), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, tuple(pt), 6, color, 2, cv2.LINE_AA)
            put_label(out, name, pt + np.array([8, -8]), color, 0.52, 1)

        x, y, w, h = [int(round(v)) for v in tag.bbox]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 80, 80), 2,
                      cv2.LINE_AA)
        pose = tag.pose
        if show_axes and pose.ok and K is not None and pose.rvec is not None:
            cv2.drawFrameAxes(
                out,
                np.asarray(K, dtype=np.float64),
                None if dist is None else np.asarray(dist, dtype=np.float64),
                np.asarray(pose.rvec, dtype=np.float64).reshape(3, 1),
                np.asarray(pose.tvec, dtype=np.float64).reshape(3, 1),
                tag_size * 0.65,
                3,
            )

        tvec = pose.tvec or [None, None, None]
        rvec = pose.rvec or [None, None, None]
        dist_m = pose.distance_corrected_m or pose.distance_m
        depth_m = pose.depth_corrected_m or pose.depth_m
        rows = [
            f"tag id: {tag.tag_id}   area: {tag.area_px2:.0f}px2",
            f"distance: {fmt_num(dist_m, ' m')}   depth: {fmt_num(depth_m, ' m')}",
            f"tvec xyz: {fmt_num(tvec[0])}, {fmt_num(tvec[1])}, {fmt_num(tvec[2])} m",
            f"rvec xyz: {fmt_num(rvec[0])}, {fmt_num(rvec[1])}, {fmt_num(rvec[2])} rad",
            f"reproj: {fmt_num(pose.reprojection_error_px, 'px', 2)}   pnp: {pose.pnp_flag}",
        ]
        info_panel(out, rows, x=max(12, x - 24), y=min(out.shape[0] - 150, y + h + 18))

    timing = result.metadata.get("timing_ms", {})
    rows = [
        f"roi source: {result.metadata.get('roi_source')}",
        f"tags: {[tag.tag_id for tag in result.tags]}",
        f"timing: detect={timing.get('detect', 0):.2f}ms total={timing.get('total', 0):.2f}ms",
    ]
    if show_axes:
        rows.append("axis colors: X red, Y green, Z blue")
    info_panel(out, rows)
    return out


def draw_tag_outline(image, result):
    out = image.copy()
    colors = [(0, 220, 255), (60, 180, 75), (255, 120, 40), (180, 80, 255)]
    for idx, tag in enumerate(result.tags):
        color = colors[idx % len(colors)]
        pts = np.asarray(tag.corners, dtype=np.int32).reshape(4, 2)
        cv2.polylines(out, [pts], True, color, 3, cv2.LINE_AA)
        for corner_idx, pt in enumerate(pts):
            cv2.circle(out, tuple(pt), 5, color, -1, cv2.LINE_AA)
            put_label(out, f"id={tag.tag_id} c{corner_idx}",
                      pt + np.array([8, -8]), color, 0.52, 1)
        x, y, w, h = [int(round(v)) for v in tag.bbox]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 80, 80), 2,
                      cv2.LINE_AA)
    return out


def detection_asset(image_path, output_name, title):
    config = load_config({"tag": {"target_ids": None}, "selection": {"max_tags": None}})
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise SystemExit(f"cannot read image: {image_path}")
    result = AprilTagEstimator(config).process_frame(frame)
    debug = draw_tag_details(frame, result) if result.tags else draw_result(frame, result)
    tags = ", ".join(str(tag.tag_id) for tag in result.tags) or "none"
    subtitle = f"detected={result.detected} tags={tags} roi={result.metadata.get('roi_source')}"
    save_image(ASSET_DIR / output_name, add_title(debug, title, subtitle))


def distance_plot_asset():
    config = load_config({"tag": {"target_ids": None}, "selection": {"max_tags": None}})
    estimator = AprilTagEstimator(config)
    xs, ys, errors = [], [], []
    for path in collect_images([str(ROOT / "data" / "real_distance" / "*.jpg")]):
        frame = cv2.imread(path)
        true_m = parse_distance_m(path)
        if frame is None or true_m is None:
            continue
        estimator.reset_tracking()
        result = estimator.process_frame(frame)
        if not result.tags:
            continue
        measured = result.tags[0].pose.distance_corrected_m or result.tags[0].pose.distance_m
        if measured is None:
            continue
        xs.append(true_m)
        ys.append(measured)
        errors.append((measured - true_m) * 1000.0)

    if not xs:
        raise SystemExit("no valid real-distance samples for distance plot")

    order = np.argsort(xs)
    xs = np.asarray(xs)[order]
    ys = np.asarray(ys)[order]
    errors = np.asarray(errors)[order]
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
    mean_abs = statistics.mean(abs(e) for e in errors)
    rmse = (statistics.mean(e * e for e in errors)) ** 0.5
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
    config = load_config({
        "tag": {"target_ids": None},
        "selection": {"max_tags": None},
        "detection": {
            "dynamic_roi": {"enabled": True, "full_scan_interval": 3, "expand": 1.5}
        },
    })
    estimator = AprilTagEstimator(config)
    frames = []
    for idx, tag_ids in enumerate([[0], [0, 1], [0, 1], [0, 1]]):
        frame = make_marker_frame(config, tag_ids)
        result = estimator.process_frame(frame)
        debug = draw_tag_outline(frame, result) if result.tags else draw_result(frame, result)
        current = result.metadata.get("roi")
        next_roi = result.metadata.get("dynamic_roi", {}).get("next_roi")
        draw_roi(debug, current, "current ROI", (255, 0, 255), 4)
        draw_roi(debug, next_roi, "next union ROI", (255, 180, 0), 4)
        for tag_id in tag_ids:
            sx, sy = MARKER_SLOTS[tag_id]
            visible = any(tag.tag_id == tag_id for tag in result.tags)
            label = f"visible tag {tag_id}" if visible else f"visible tag {tag_id} outside ROI"
            color = (0, 180, 0) if visible else (0, 0, 255)
            cv2.rectangle(debug, (sx, sy), (sx + MARKER_SIZE, sy + MARKER_SIZE),
                          color, 2, cv2.LINE_AA)
            put_label(debug, label, (sx, sy - 16), color, 0.68, 2)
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
    config = load_config({
        "tag": {"target_ids": None},
        "selection": {"max_tags": None},
        "detection": {"dynamic_roi": {"enabled": True, "expand": 1.5}},
    })
    frame = make_marker_frame(config, [0, 1])
    result = AprilTagEstimator(config).process_frame(frame)
    debug = draw_tag_details(frame, result, show_axes=False)
    draw_roi(debug, result.metadata.get("dynamic_roi", {}).get("next_roi"),
             "next frame union ROI", (255, 180, 0), 5)
    for tag in result.tags:
        x, y, w, h = [int(round(v)) for v in tag.bbox]
        put_label(debug, f"bbox contributes tag {tag.tag_id}",
                  (x, y + h + 28), (0, 130, 255), 0.68, 2)
    subtitle = "All detected tag boxes are merged, expanded, and reused as the next dynamic ROI"
    save_image(ASSET_DIR / "multitag_union_roi.jpg",
               add_title(debug, "Multi-tag Union ROI", subtitle),
               max_width=1280, quality=92)


def expanded_union_roi(config, image_paths, expand=1.7):
    boxes = []
    estimator = AprilTagEstimator(config)
    for path in image_paths:
        frame = cv2.imread(path)
        if frame is None:
            continue
        result = estimator.process_frame(frame)
        boxes.extend(tag.bbox for tag in result.tags)
    if not boxes:
        return None
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x0 = float(np.min(arr[:, 0]))
    y0 = float(np.min(arr[:, 1]))
    x1 = float(np.max(arr[:, 0] + arr[:, 2]))
    y1 = float(np.max(arr[:, 1] + arr[:, 3]))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    w, h = (x1 - x0) * expand, (y1 - y0) * expand
    sample = cv2.imread(image_paths[0])
    ih, iw = sample.shape[:2]
    x = max(0, int(round(cx - w / 2.0)))
    y = max(0, int(round(cy - h / 2.0)))
    w = min(iw - x, int(round(w)))
    h = min(ih - y, int(round(h)))
    return (x, y, max(1, w), max(1, h))


def benchmark_mode(config, frames, roi=None, loops=120, warmup=10):
    estimator = AprilTagEstimator(config)
    for i in range(warmup):
        estimator.process_frame(frames[i % len(frames)], roi=roi)
    times = []
    for i in range(loops):
        frame = frames[i % len(frames)]
        start = time.perf_counter()
        result = estimator.process_frame(frame, roi=roi)
        times.append((time.perf_counter() - start) * 1000.0)
        if not result.detected:
            raise RuntimeError("benchmark frame not detected")
    mean_ms = statistics.mean(times)
    return {"mean_ms": mean_ms, "fps": 1000.0 / mean_ms}


def optimization_plot_asset():
    config = load_config({"tag": {"target_ids": None}, "selection": {"max_tags": None}})
    image_paths = collect_images([str(ROOT / "data" / "real_distance" / "*.jpg")])
    frames = [cv2.imread(path) for path in image_paths]
    frames = [frame for frame in frames if frame is not None]
    roi = expanded_union_roi(config, image_paths)
    if not frames or roi is None:
        raise SystemExit("cannot build benchmark frames or ROI")

    full = benchmark_mode(config, frames, roi=None)
    cropped = benchmark_mode(config, frames, roi=roi)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    labels = ["Full frame", "Union ROI"]
    colors = ["#8c564b", "#2ca02c"]

    ax = axes[0]
    values = [full["mean_ms"], cropped["mean_ms"]]
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel("Mean latency (ms/frame)")
    ax.set_title("Latency")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value,
                f"{value:.2f} ms",
                ha="center", va="bottom", fontsize=10)

    ax = axes[1]
    values = [full["fps"], cropped["fps"]]
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel("Throughput (FPS)")
    ax.set_title("Throughput")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value,
                f"{value:.1f}",
                ha="center", va="bottom", fontsize=10)

    preview = frames[0].copy()
    draw_roi(preview, roi, "benchmark ROI", (255, 180, 0), 6)
    axes[2].imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Union ROI Preview")
    axes[2].axis("off")

    speedup = full["mean_ms"] / cropped["mean_ms"]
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
