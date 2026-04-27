"""Shared OpenCV drawing helpers."""

import cv2
import numpy as np

from vision.geometry import dist_coeffs_array

AXIS_LENGTH_RATIO = 0.6  # 3D axis length expressed as fraction of tag size


def draw_text(img, lines, ok=True, origin=(14, 28), font_scale=0.65,
              line_step=28, copy=True):
    out = img.copy() if copy else img
    color = (40, 220, 40) if ok else (40, 40, 220)
    x, y = origin
    for i, line in enumerate(lines):
        cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    color if i == 0 else (255, 255, 255), 2, cv2.LINE_AA)
        y += line_step
    return out


def draw_axes(img, rvec, tvec, K, dist_coeffs, tag_size, thickness=3,
              label_offset=(0, 0)):
    axis_len = tag_size * AXIS_LENGTH_RATIO
    obj = np.float32([
        [0, 0, 0],
        [axis_len, 0, 0],
        [0, axis_len, 0],
        [0, 0, -axis_len],
    ])
    pts, _ = cv2.projectPoints(
        obj, np.array(rvec), np.array(tvec), K, dist_coeffs_array(dist_coeffs))
    pts = pts.reshape(-1, 2).astype(int)
    o, x, y, z = map(tuple, pts)
    cv2.line(img, o, x, (0, 0, 255), thickness, cv2.LINE_AA)
    cv2.line(img, o, y, (0, 255, 0), thickness, cv2.LINE_AA)
    cv2.line(img, o, z, (255, 0, 0), thickness, cv2.LINE_AA)
    dx, dy = label_offset
    cv2.putText(img, "X", (x[0] + dx, x[1] + dy), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 255), 2)
    cv2.putText(img, "Y", (y[0] + dx, y[1] + dy), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2)
    cv2.putText(img, "Z", (z[0] + dx, z[1] + dy), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 0, 0), 2)

