"""Generate curated demo images and verified showcase metrics for README and GitHub Pages."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import time

import cv2
import numpy as np

import _context

ROOT = _context.ROOT

from release import AprilTagEstimator, draw_result, load_config
from release.config import merge_dict
from runner.common import (
    collect_images,
    iter_frame_results,
    parse_distance_m,
    result_row,
)
from runner.evaluate import summary_for_rows, valid_rows
from runner.plot import import_pyplot, save_distance_plot, style_axes
from sim.markers import MARKER_SIZE, MARKER_SLOTS, make_marker_frame
from vision.drawing import COLORS, draw_badge

plt = import_pyplot()

CONFIG_PATH = ROOT / "release" / "default_config.json"
ASSET_DIR = ROOT / "examples" / "assets"
DOCS_ASSET_DIR = ROOT / "docs" / "assets"
CURRENT_ROI_COLOR = (220, 80, 240)
NEXT_ROI_COLOR = (250, 175, 45)
BENCH_ROUNDS = 6
BENCH_WARMUP = 1


def demo_config(extra=None):
    overrides = {"tag": {"target_ids": None}, "selection": {"max_tags": None}}
    if extra:
        overrides = merge_dict(overrides, extra)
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
    band_h = 68 if subtitle else 48
    band = np.full((band_h, w, 3), COLORS["panel_bg"], dtype=np.uint8)
    cv2.line(band, (0, band_h - 1), (w, band_h - 1), COLORS["panel_border"], 1)
    cv2.rectangle(band, (0, 0), (5, band_h - 1), (36, 196, 250), -1)
    cv2.putText(band, title, (18, 29), cv2.FONT_HERSHEY_SIMPLEX,
                0.76, COLORS["white"], 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(band, subtitle, (18, 55), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, COLORS["muted"], 1, cv2.LINE_AA)
    return np.vstack([band, out])


def draw_roi_box(image, roi, label, color, place_top=True, thickness=3):
    if roi is None:
        return
    x, y, w, h = [int(round(v)) for v in roi]
    cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)
    badge_y = max(6, y - 30) if place_top else min(image.shape[0] - 32, y + h + 6)
    draw_badge(
        image, f"{label}  ({w}x{h})", (x, badge_y),
        bg_color=COLORS["panel_bg"],
        text_color=color,
        border_color=color,
        scale=0.50,
        pad_x=7,
        pad_y=4,
    )


def detection_asset(image_path, output_name, title):
    config = demo_config({"detection": {"dynamic_roi": {"enabled": False}}})
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise SystemExit(f"cannot read image: {image_path}")
    result = AprilTagEstimator(config).process_frame(frame)
    debug = draw_result(frame, result, show_axes=True, show_panel=True)
    tags = ", ".join(f"#{tag.tag_id}" for tag in result.tags) or "none"
    timing = (result.metadata.get("timing_ms") or {}).get("total", 0.0)
    subtitle = (
        f"frame {result.image_width}x{result.image_height}  |  "
        f"tags: {tags}  |  roi={result.metadata.get('roi_source')}  |  "
        f"total={timing:.2f} ms"
    )
    save_image(ASSET_DIR / output_name, add_title(debug, title, subtitle))


def distance_plot_asset():
    config = demo_config({"detection": {"dynamic_roi": {"enabled": False}}})
    estimator = AprilTagEstimator(config)
    paths = collect_images([str(ROOT / "data" / "real_distance" / "*.jpg")])
    rows = []
    samples = []
    for path, result in iter_frame_results(estimator, paths):
        true_m = parse_distance_m(path)
        row = result_row(path, true_m, result)
        rows.append(row)
        if row.get("detected") and row.get("distance_m") is not None:
            samples.append({
                "file": os.path.basename(path),
                "true_m": round(float(true_m), 4),
                "distance_m": round(float(row["distance_m"]), 4),
                "depth_m": round(float(row["depth_m"]), 4) if row.get("depth_m") is not None else None,
                "error_mm": round((float(row["distance_m"]) - float(true_m)) * 1000.0, 2),
                "abs_error_mm": round(float(row["abs_error_mm"]), 2),
                "reprojection_error_px": round(float(row["reprojection_error_px"]), 3)
                if row.get("reprojection_error_px") is not None else None,
            })
    valid = valid_rows(rows)
    if not valid:
        raise SystemExit("no valid real-distance samples for distance plot")
    summary = summary_for_rows(rows)
    save_distance_plot(
        ASSET_DIR / "distance_comparison.png",
        rows,
        title="Real Dataset Monocular Distance Evaluation (1920x1080)",
        dpi=180,
    )
    return summary, samples


def roi_sequence_asset():
    config = demo_config({
        "detection": {
            "dynamic_roi": {"enabled": True, "full_scan_interval": 3, "expand": 1.5}
        },
    })
    estimator = AprilTagEstimator(config)
    frames = []
    sequence_meta = []
    for idx, tag_ids in enumerate([[0], [0, 1], [0, 1], [0, 1]]):
        frame = make_marker_frame(config, tag_ids)
        result = estimator.process_frame(frame)
        debug = draw_result(frame, result, show_panel=True)
        cur_roi = result.metadata.get("roi")
        next_roi = result.metadata.get("dynamic_roi", {}).get("next_roi")
        draw_roi_box(debug, cur_roi, "Current ROI", CURRENT_ROI_COLOR, place_top=True, thickness=4)
        draw_roi_box(debug, next_roi, "Next Union ROI", NEXT_ROI_COLOR, place_top=False, thickness=4)
        for tag_id in tag_ids:
            sx, sy = MARKER_SLOTS[tag_id]
            visible = any(tag.tag_id == tag_id for tag in result.tags)
            if not visible:
                cv2.rectangle(debug, (sx, sy), (sx + MARKER_SIZE, sy + MARKER_SIZE),
                              COLORS["error"], 3, cv2.LINE_AA)
                draw_badge(
                    debug, f"Tag #{tag_id} outside ROI (missed)",
                    (sx - 20, sy + MARKER_SIZE + 8),
                    bg_color=COLORS["panel_bg"],
                    text_color=COLORS["error"],
                    border_color=COLORS["error"],
                    scale=0.52,
                    pad_x=7,
                    pad_y=4,
                )
        detected = [tag.tag_id for tag in result.tags]
        roi_source = result.metadata.get("roi_source")
        if roi_source == "dynamic" and len(detected) < len(tag_ids):
            note = "dynamic crop misses newly entered tag #1"
        elif roi_source == "full_scan":
            note = "periodic full scan restores multi-tag union"
        elif roi_source == "dynamic":
            note = "tracking both tags inside union ROI"
        else:
            note = "initial full-frame discovery"
        sequence_meta.append({
            "frame": idx,
            "visible_tags": tag_ids,
            "detected_tags": detected,
            "roi_source": roi_source,
            "note": note,
        })
        title = f"Frame {idx} | visible={tag_ids} detected={detected} | source={roi_source}"
        debug = add_title(debug, title, note)
        debug = cv2.resize(debug, (700, int(debug.shape[0] * 700 / debug.shape[1])),
                           interpolation=cv2.INTER_AREA)
        frames.append(debug)
    top = np.hstack(frames[:2])
    bottom = np.hstack(frames[2:])
    sheet = np.vstack([top, bottom])
    save_image(ASSET_DIR / "roi_full_scan_sequence.jpg", sheet, max_width=1400, quality=92)
    return sequence_meta


def multitag_union_roi_asset():
    config = demo_config({
        "detection": {"dynamic_roi": {"enabled": True, "expand": 1.5}},
    })
    frame = make_marker_frame(config, [0, 1])
    result = AprilTagEstimator(config).process_frame(frame)
    debug = draw_result(frame, result, show_axes=False, show_panel=True)
    next_roi = result.metadata.get("dynamic_roi", {}).get("next_roi")
    draw_roi_box(debug, next_roi, "Next Frame Union ROI", NEXT_ROI_COLOR,
                 place_top=False, thickness=5)
    for tag in result.tags:
        x, y, w, h = [int(round(v)) for v in tag.bbox]
        draw_badge(
            debug, f"contributes bbox #{tag.tag_id}",
            (x, y + h + 10),
            bg_color=COLORS["panel_bg"],
            text_color=NEXT_ROI_COLOR,
            border_color=NEXT_ROI_COLOR,
            scale=0.52,
            pad_x=7,
            pad_y=4,
        )
    subtitle = "All detected tag boxes are merged, expanded (1.5x), and reused as next dynamic ROI"
    save_image(ASSET_DIR / "multitag_union_roi.jpg",
               add_title(debug, "Multi-tag Union ROI", subtitle),
               max_width=1280, quality=92)


def _bench_frames(config, frames):
    estimator = AprilTagEstimator(config)
    for _ in range(BENCH_WARMUP):
        estimator.reset_tracking()
        for frame in frames:
            estimator.process_frame(frame)

    per_frame_ms = []
    last_roi = None
    for _ in range(BENCH_ROUNDS):
        estimator.reset_tracking()
        for frame in frames:
            t0 = time.perf_counter()
            res = estimator.process_frame(frame)
            per_frame_ms.append((time.perf_counter() - t0) * 1000.0)
            if res.metadata.get("roi") is not None:
                last_roi = res.metadata.get("roi")
    mean_ms = statistics.mean(per_frame_ms)
    return mean_ms, 1000.0 / mean_ms, last_roi


def optimization_plot_asset():
    paths = collect_images([str(ROOT / "data" / "real_distance" / "*.jpg")])
    frames = [cv2.imread(path) for path in paths]
    frames = [f for f in frames if f is not None]
    if not frames:
        raise SystemExit("cannot load real_distance frames for benchmark")

    cfg_full = demo_config({"detection": {"dynamic_roi": {"enabled": False}}})
    cfg_dyn = demo_config({
        "detection": {"dynamic_roi": {"enabled": True, "expand": 1.5, "full_scan_interval": 10}},
    })

    full_mean, full_fps, _ = _bench_frames(cfg_full, frames)
    dyn_mean, dyn_fps, sample_roi = _bench_frames(cfg_dyn, frames)
    speedup = full_mean / dyn_mean

    fig, axes = plt.subplots(
        1, 3, figsize=(12.2, 4.2), facecolor="#FFFFFF",
        gridspec_kw={"width_ratios": [1, 1, 1.38]},
    )
    labels = ["Full Frame", "Dynamic ROI"]
    colors = ["#64748B", "#0F766E"]

    ax = axes[0]
    style_axes(ax)
    bars = ax.bar(labels, [full_mean, dyn_mean], color=colors, width=0.52)
    ax.set_ylabel("Mean latency (ms / frame)", fontsize=10, color="#1E293B")
    ax.set_title("Per-Frame Latency", fontsize=11, fontweight="bold", color="#0F172A", pad=8)
    ax.set_ylim(0, max(full_mean, dyn_mean) * 1.22)
    for bar, value in zip(bars, [full_mean, dyn_mean]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + max(full_mean, dyn_mean) * 0.03,
                f"{value:.2f} ms", ha="center", va="bottom", fontsize=9.5,
                fontweight="bold", color="#0F172A")

    ax = axes[1]
    style_axes(ax)
    bars = ax.bar(labels, [full_fps, dyn_fps], color=colors, width=0.52)
    ax.set_ylabel("Throughput (FPS)", fontsize=10, color="#1E293B")
    ax.set_title("Pipeline Throughput", fontsize=11, fontweight="bold", color="#0F172A", pad=8)
    ax.set_ylim(0, max(full_fps, dyn_fps) * 1.22)
    for bar, value in zip(bars, [full_fps, dyn_fps]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + max(full_fps, dyn_fps) * 0.03,
                f"{value:.1f} FPS", ha="center", va="bottom", fontsize=9.5,
                fontweight="bold", color="#0F172A")

    preview_frame = frames[-1].copy()
    draw_roi_box(preview_frame, sample_roi, "Dynamic ROI Crop", NEXT_ROI_COLOR,
                 place_top=True, thickness=6)
    axes[2].imshow(cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB))
    axes[2].set_title("1920x1080 Dynamic ROI Preview (1.5m)", fontsize=11, fontweight="bold",
                      color="#0F172A", pad=8)
    axes[2].axis("off")

    fig.suptitle(
        f"Full Frame vs Dynamic ROI Benchmark (1920x1080)  ·  {speedup:.2f}x Speedup",
        y=0.98, fontsize=13, fontweight="bold", color="#0F172A",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = ASSET_DIR / "optimization_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"saved: {path.relative_to(ROOT)}")

    return {
        "resolution": f"{frames[0].shape[1]}x{frames[0].shape[0]}",
        "frame_count": len(frames),
        "rounds": BENCH_ROUNDS,
        "full_frame_ms": round(full_mean, 3),
        "full_frame_fps": round(full_fps, 1),
        "dynamic_roi_ms": round(dyn_mean, 3),
        "dynamic_roi_fps": round(dyn_fps, 1),
        "speedup": round(speedup, 2),
    }


def sync_docs_assets(summary, samples, sequence_meta, benchmark):
    DOCS_ASSET_DIR.mkdir(parents=True, exist_ok=True)
    for item in ASSET_DIR.iterdir():
        if item.is_file() and item.suffix.lower() in (".jpg", ".jpeg", ".png"):
            shutil.copy2(item, DOCS_ASSET_DIR / item.name)
    payload = {
        "distance_summary": {
            "count": summary.get("valid", len(samples)),
            "mean_abs_error_mm": round(float(summary["mean_abs_error_mm"]), 2),
            "rmse_mm": round(float(summary["rmse_mm"]), 2),
            "max_abs_error_mm": round(float(summary["max_abs_error_mm"]), 2),
        },
        "distance_samples": samples,
        "benchmark": benchmark,
        "roi_sequence": sequence_meta,
    }
    out_json = DOCS_ASSET_DIR / "showcase_data.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {out_json.relative_to(ROOT)}")


def main():
    detection_asset(ROOT / "data" / "images" / "test_000.png",
                    "synthetic_detection.jpg",
                    "Synthetic AprilTag 6DOF Detection")
    detection_asset(ROOT / "data" / "real_distance" / "d050_001.jpg",
                    "real_detection.jpg",
                    "Real Dataset 6DOF Detection & HUD")
    seq_meta = roi_sequence_asset()
    multitag_union_roi_asset()
    summary, samples = distance_plot_asset()
    benchmark = optimization_plot_asset()
    sync_docs_assets(summary, samples, seq_meta, benchmark)


if __name__ == "__main__":
    main()
