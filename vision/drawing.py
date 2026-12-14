"""Shared OpenCV drawing helpers.

All helpers draw in place on the given image and return it (draw_text
keeps its legacy copy parameter for backward compatibility).
"""

import cv2
import numpy as np

from vision.geometry import dist_coeffs_array

# BGR color palette shared by all drawing helpers.
COLORS = {
    "ok": (120, 210, 60),
    "error": (72, 72, 235),
    "warn": (45, 175, 245),
    "white": (248, 250, 252),
    "black": (16, 20, 26),
    "panel_bg": (20, 24, 31),
    "panel_border": (78, 88, 104),
    "muted": (175, 185, 200),
    "x_axis": (70, 75, 245),
    "y_axis": (95, 215, 95),
    "z_axis": (255, 175, 65),
}

# Per-tag palette for multi-tag overlays (cycle by tag index).
TAG_PALETTE = [
    (36, 196, 250),   # amber-gold
    (110, 215, 110),  # emerald
    (250, 165, 65),   # sky-cobalt
    (205, 120, 245),  # coral-violet
]


def put_text_outlined(img, text, org, color, scale=0.6, thickness=1,
                      outline_color=None, font=cv2.FONT_HERSHEY_SIMPLEX):
    """Draw text with a dark outline so it stays readable on any background."""
    if outline_color is None:
        outline_color = COLORS["black"]
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, text, org, font, scale, outline_color,
                thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)
    return img


def draw_badge(img, text, org, bg_color=None, text_color=None,
               border_color=None, scale=0.52, thickness=1,
               pad_x=8, pad_y=5, alpha=0.84):
    """Draw a compact translucent label badge anchored at top-left org=(x, y)."""
    if bg_color is None:
        bg_color = COLORS["panel_bg"]
    if text_color is None:
        text_color = COLORS["white"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    bw = tw + pad_x * 2
    bh = th + baseline + pad_y * 2
    img_h, img_w = img.shape[:2]
    x = max(2, min(int(org[0]), max(2, img_w - bw - 2)))
    y = max(2, min(int(org[1]), max(2, img_h - bh - 2)))

    x2, y2 = min(img_w, x + bw), min(img_h, y + bh)
    if x2 > x and y2 > y:
        roi = img[y:y2, x:x2]
        bg = np.full_like(roi, bg_color, dtype=np.uint8)
        cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0, roi)
        if border_color is not None:
            cv2.rectangle(img, (x, y), (x2 - 1, y2 - 1), border_color, 1, cv2.LINE_AA)
        text_org = (x + pad_x, y + pad_y + th)
        cv2.putText(img, text, text_org, font, scale, text_color,
                    thickness, cv2.LINE_AA)
    return (x, y, x2 - x, y2 - y)


def draw_corner_brackets(img, pts, color, thickness=2, frac=0.24):
    """Draw precision L-shaped corner brackets around a 4-point quad."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    for i in range(4):
        p = pts[i]
        p_prev = pts[(i - 1) % 4]
        p_next = pts[(i + 1) % 4]
        a = p + (p_prev - p) * frac
        b = p + (p_next - p) * frac
        pi = tuple(np.round(p).astype(int))
        ai = tuple(np.round(a).astype(int))
        bi = tuple(np.round(b).astype(int))
        cv2.line(img, ai, pi, color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, pi, bi, color, thickness + 1, cv2.LINE_AA)
    return img


def info_panel(img, lines, org=(10, 10), scale=0.55, line_h=24,
               min_width=360, alpha=0.78, bg_color=None,
               border_color=None, text_color=None,
               header=None, accent_color=None):
    """Draw a semi-transparent HUD panel with an optional header and accent bar."""
    if not lines and not header:
        return img
    if bg_color is None:
        bg_color = COLORS["panel_bg"]
    if border_color is None:
        border_color = COLORS["panel_border"]
    if text_color is None:
        text_color = COLORS["white"]
    if accent_color is None:
        accent_color = COLORS["ok"]

    font = cv2.FONT_HERSHEY_SIMPLEX
    all_rows = ([header] if header else []) + list(lines)
    text_w = max(cv2.getTextSize(row, font, scale, 1)[0][0] for row in all_rows)
    img_h, img_w = img.shape[:2]
    width = min(max(min_width, text_w + 36), max(80, img_w - 8))
    header_pad = (line_h + 10) if header else 0
    height = min(line_h * len(lines) + header_pad + 18, max(40, img_h - 8))

    x = max(4, min(int(org[0]), max(4, img_w - width - 4)))
    y = max(4, min(int(org[1]), max(4, img_h - height - 4)))
    x2, y2 = min(img_w, x + width), min(img_h, y + height)

    roi = img[y:y2, x:x2]
    bg = np.full_like(roi, bg_color, dtype=np.uint8)
    cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0, roi)
    cv2.rectangle(img, (x, y), (x2 - 1, y2 - 1), border_color, 1, cv2.LINE_AA)

    # Left 3px status accent stripe
    stripe_w = max(2, min(4, int(round(scale * 6))))
    cv2.rectangle(img, (x, y), (min(x2 - 1, x + stripe_w), y2 - 1), accent_color, -1)

    cur_y = y + 24
    if header:
        cv2.putText(img, header, (x + 16, cur_y), font, scale,
                    accent_color, 2, cv2.LINE_AA)
        sep_y = cur_y + 8
        cv2.line(img, (x + 12, sep_y), (x2 - 12, sep_y), border_color, 1, cv2.LINE_AA)
        cur_y = sep_y + line_h
    for line in lines:
        if cur_y < y2 - 6:
            cv2.putText(img, line, (x + 16, cur_y), font, scale,
                        text_color, 1, cv2.LINE_AA)
        cur_y += line_h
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
              label_offset=(6, -4)):
    """Draw the tag coordinate frame (X red, Y green, Z blue) on img."""
    axis_len = tag_size * 0.6
    dc = dist_coeffs_array(dist_coeffs)
    rvec = np.array(rvec)
    tvec = np.array(tvec)
    cv2.drawFrameAxes(img, K, dc, rvec, tvec, axis_len, thickness)
    # Project the axis tips slightly past the arrowheads so labels stay legible.
    obj = np.float32([
        [axis_len * 1.12, 0, 0],
        [0, axis_len * 1.12, 0],
        [0, 0, axis_len * 1.14],
    ])
    pts, _ = cv2.projectPoints(obj, rvec, tvec, K, dc)
    pts = pts.reshape(-1, 2).astype(int)
    x, y, z = map(tuple, pts)
    dx, dy = label_offset
    label_scale = max(0.55, min(0.85, thickness * 0.28))
    put_text_outlined(img, "X", (x[0] + dx, x[1] + dy),
                      COLORS["x_axis"], label_scale, 2)
    put_text_outlined(img, "Y", (y[0] + dx, y[1] + dy),
                      COLORS["y_axis"], label_scale, 2)
    put_text_outlined(img, "Z", (z[0] + dx, z[1] + dy),
                      COLORS["z_axis"], label_scale, 2)
    return img
