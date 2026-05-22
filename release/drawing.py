"""release 包的调试绘制工具。"""

from __future__ import annotations

import cv2
import numpy as np


def draw_result(frame_bgr, result, copy: bool = True):
    """把 FrameResult 画到图像上，方便现场调试。

    Args:
        frame_bgr: 原始 BGR 图像。
        result: AprilTagEstimator.process_frame() 返回的 FrameResult。
        copy: True 时返回新图；False 时原地绘制。
    """
    out = frame_bgr.copy() if copy else frame_bgr
    if out is None:
        return out

    if result is None or not result.detected:
        text = "No target tag"
        if result is not None and result.error:
            text += f": {result.error}"
        cv2.putText(out, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2, cv2.LINE_AA)
        return out

    for tag in result.tags:
        pts = np.asarray(tag.corners, dtype=np.int32).reshape(4, 2)
        cv2.polylines(out, [pts], True, (0, 255, 255), 2, cv2.LINE_AA)
        for idx, pt in enumerate(pts):
            cv2.circle(out, tuple(pt), 5, (0, 255, 0), -1)
            cv2.putText(out, str(idx), tuple(pt + np.array([6, -6])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                        cv2.LINE_AA)

        x, y, w, h = [int(round(v)) for v in tag.bbox]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 1, cv2.LINE_AA)

        pose = tag.pose
        distance = pose.distance_corrected_m or pose.distance_m
        depth = pose.depth_corrected_m or pose.depth_m
        dist_s = "NA" if distance is None else f"{distance:.3f}m"
        depth_s = "NA" if depth is None else f"{depth:.3f}m"
        label = f"id={tag.tag_id} dist={dist_s} depth={depth_s}"
        cv2.putText(out, label, (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3,
                    cv2.LINE_AA)
        cv2.putText(out, label, (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1,
                    cv2.LINE_AA)

    return out
