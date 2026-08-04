"""Shared OpenCV drawing helpers.

All helpers draw in place on the given image and return it (draw_text
keeps its legacy copy parameter for backward compatibility).
"""

import cv2
import numpy as np

from vision.geometry import dist_coeffs_array

# BGR color palette shared by all drawing helpers.
COLORS = {
    "ok": (40, 220, 40),
    "error": (40, 40, 220),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "x_axis": (0, 0, 255),
    "y_axis": (0, 255, 0),
    "z_axis": (255, 0, 0),
}

# Per-tag palette for multi-tag overlays (cycle by tag index).
TAG_PALETTE = [
    (0, 220, 255),
    (60, 180, 75),
    (255, 120, 40),
    (180, 80, 255),
]


def put_text_outlined(img, text, org, color, scale=0.6, thickness=1,
                      outline_color=None, font=cv2.FONT_HERSHEY_SIMPLEX):
    """Draw text with a dark outline so it stays readable on any background."""
    if outline_color is None:
        outline_color = COLORS["black"]
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, text, org, font, scale, outline_color,
                thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)
    return img


def info_panel(img, lines, org=(10, 10), scale=0.55, line_h=24,
               min_width=360, alpha=0.62, bg_color=None,
               border_color=None, text_color=None):
    """Draw a semi-transparent info panel with one text row per line.

    The panel width adapts to the longest line. Draws in place and
    returns img.
    """
    if not lines:
        return img
    if bg_color is None:
        bg_color = COLORS["black"]
    if border_color is None:
        border_color = COLORS["white"]
    if text_color is None:
        text_color = COLORS["white"]
    x, y = int(org[0]), int(org[1])
    text_w = max(
        cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        for line in lines
    )
    width = max(min_width, text_w + 32)
    height = line_h * len(lines) + 20
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), bg_color, -1)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + width, y + height), border_color, 1)
    for idx, line in enumerate(lines):
        cv2.putText(img, line, (x + 14, y + 26 + idx * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, 1,
                    cv2.LINE_AA)
    return img


def draw_text(img, lines, ok=True, origin=(14, 28), font_scale=0.65,
              line_step=28, copy=True):
    out = img.copy() if copy else img
    color = COLORS["ok"] if ok else COLORS["error"]
    x, y = origin
    for i, line in enumerate(lines):
        put_text_outlined(out, line, (x, y),
                          color if i == 0 else COLORS["white"],
                          scale=font_scale, thickness=2)
        y += line_step
    return out


def draw_axes(img, rvec, tvec, K, dist_coeffs, tag_size, thickness=3,
              label_offset=(0, 0)):
    """Draw the tag coordinate frame (X red, Y green, Z blue) on img."""
    axis_len = tag_size * 0.6
    dc = dist_coeffs_array(dist_coeffs)
    rvec = np.array(rvec)
    tvec = np.array(tvec)
    cv2.drawFrameAxes(img, K, dc, rvec, tvec, axis_len, thickness)
    # Project the axis tips only to place the labels.
    obj = np.float32([
        [axis_len, 0, 0],
        [0, axis_len, 0],
        [0, 0, axis_len],
    ])
    pts, _ = cv2.projectPoints(obj, rvec, tvec, K, dc)
    pts = pts.reshape(-1, 2).astype(int)
    x, y, z = map(tuple, pts)
    dx, dy = label_offset
    put_text_outlined(img, "X", (x[0] + dx, x[1] + dy),
                      COLORS["x_axis"], 0.6, 2)
    put_text_outlined(img, "Y", (y[0] + dx, y[1] + dy),
                      COLORS["y_axis"], 0.6, 2)
    put_text_outlined(img, "Z", (z[0] + dx, z[1] + dy),
                      COLORS["z_axis"], 0.6, 2)
    return img
