"""Minimal release SDK demo: load config, detect one image, draw, print.

Run from the repository root:

    python examples/quickstart.py
"""

import cv2

import _context

ROOT = _context.ROOT

from release import AprilTagEstimator, draw_result, load_config

IMAGE_PATH = ROOT / "data" / "real_distance" / "d050_001.jpg"
OUTPUT_PATH = ROOT / "data" / "results" / "examples" / "quickstart.jpg"


def main():
    frame = cv2.imread(str(IMAGE_PATH))
    if frame is None:
        raise SystemExit(f"cannot read image: {IMAGE_PATH}")

    estimator = AprilTagEstimator(load_config(overrides={
        "tag": {"target_ids": None},
        "selection": {"max_tags": None},
    }))
    result = estimator.process_frame(frame)

    print(f"detected: {result.detected}")
    for tag in result.tags:
        pose = tag.pose
        distance = pose.effective_distance_m
        depth = pose.effective_depth_m
        dist_s = "NA" if distance is None else f"{distance:.4f}m"
        depth_s = "NA" if depth is None else f"{depth:.4f}m"
        print(f"tag id={tag.tag_id} distance={dist_s} depth={depth_s}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_PATH), draw_result(frame, result))
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
