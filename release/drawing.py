"""release 包的调试绘制工具。

基于 vision.drawing 的共享原语（调色板、描边文字、信息面板、坐标轴），
所有线宽和字号随图像分辨率自适应缩放。
"""

from __future__ import annotations

import cv2
import numpy as np

from vision.drawing import (
    COLORS,
    TAG_PALETTE,
    draw_axes,
    info_panel,
    put_text_outlined,
)

# Corner semantic names; corners are stored in TL/TR/BR/BL order.
CORNER_NAMES = ("TL", "TR", "BR", "BL")


def _fmt_m(value) -> str:
    return "NA" if value is None else f"{value:.3f}m"


def _tag_lines(tag) -> str:
    pose = tag.pose
    dist_s = _fmt_m(pose.effective_distance_m)
    depth_s = _fmt_m(pose.effective_depth_m)
    err = pose.reprojection_error_px
    err_s = "NA" if err is None else f"{err:.2f}px"
    return f"id={tag.tag_id} dist={dist_s} depth={depth_s} reproj={err_s}"


def draw_result(frame_bgr, result, copy: bool = True, show_axes: bool = False,
                show_panel: bool = True, show_corners: bool = False):
    """把 FrameResult 画到图像上，方便现场调试。

    Args:
        frame_bgr: 原始 BGR 图像。
        result: AprilTagEstimator.process_frame() 返回的 FrameResult。
        copy: True 时返回新图；False 时原地绘制。
        show_axes: True 时用 K 和 rvec/tvec 绘制 tag 坐标轴
                   （cv2.drawFrameAxes，X 红 / Y 绿 / Z 蓝）。
        show_panel: True 时在左上角绘制半透明信息面板
                    （每 tag 一行：ID、距离、深度、重投影误差）。
        show_corners: True 时标注四个角点（TL/TR/BR/BL 语义名）。
    """
    out = frame_bgr.copy() if copy else frame_bgr
    height, width = out.shape[:2]
    # UI scale adapts to the frame resolution (1.0 at 1080p).
    ui = max(0.5, height / 1080.0)
    thick = max(1, int(round(2 * ui)))
    font = 0.6 * ui

    if result is None or not result.detected:
        text = "No target tag"
        if result is not None and result.error:
            text += f": {result.error}"
        put_text_outlined(out, text, (int(20 * ui), int(40 * ui)),
                          COLORS["error"], scale=0.8 * ui, thickness=thick)
        return out

    K = None
    dist_coeffs = None
    tag_size = None
    if show_axes:
        raw_K = result.camera.get("K") if result.camera else None
        if raw_K is not None:
            K = np.asarray(raw_K, dtype=np.float64).reshape(3, 3)
            dist_coeffs = result.camera.get("dist_coeffs_used_for_pose")
        if result.metadata:
            tag_size = result.metadata.get("tag_size_m")

    for idx, tag in enumerate(result.tags):
        color = TAG_PALETTE[idx % len(TAG_PALETTE)]
        pts = np.asarray(tag.corners, dtype=np.int32).reshape(4, 2)
        cv2.polylines(out, [pts], True, color, thick, cv2.LINE_AA)

        if show_corners:
            radius = max(2, int(round(5 * ui)))
            for name, pt in zip(CORNER_NAMES, pts):
                cv2.circle(out, tuple(pt), radius, color, -1)
                put_text_outlined(out, name, tuple(pt + np.array([6, -6])),
                                  color, scale=0.5 * ui,
                                  thickness=max(1, thick - 1))

        x, y, w, h = [int(round(v)) for v in tag.bbox]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)

        pose = tag.pose
        dist_s = _fmt_m(pose.effective_distance_m)
        depth_s = _fmt_m(pose.effective_depth_m)
        label = f"id={tag.tag_id} dist={dist_s} depth={depth_s}"
        put_text_outlined(out, label, (x, max(int(20 * ui), y - int(10 * ui))),
                          color, scale=font, thickness=thick)

        if (show_axes and K is not None and tag_size
                and pose.ok and pose.rvec is not None and pose.tvec is not None):
            draw_axes(out, pose.rvec, pose.tvec, K, dist_coeffs, tag_size,
                      thickness=thick)

    if show_panel:
        lines = [_tag_lines(tag) for tag in result.tags]
        info_panel(out, lines, org=(int(10 * ui), int(10 * ui)),
                   scale=0.55 * ui, line_h=max(16, int(24 * ui)),
                   min_width=int(360 * ui))

    return out
