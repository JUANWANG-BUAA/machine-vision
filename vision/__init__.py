"""Shared helpers for the AprilTag monocular vision scripts."""

from vision import camera, drawing, geometry, pnp
from vision.camera import UndistortCache, open_camera
from vision.drawing import (
    COLORS,
    TAG_PALETTE,
    draw_axes,
    draw_text,
    info_panel,
    put_text_outlined,
)
from vision.geometry import (
    dist_coeffs_array,
    euler_to_R,
    quat_align,
    quat_angle_deg,
    quat_lerp,
    quat_normalize,
    ray_plane_intersection,
    rotation_to_euler_deg,
    tag_object_points,
)
from vision.pnp import (
    PNP_FLAGS,
    PoseCandidate,
    PoseSmoother,
    compute_reprojection_error,
    image_points_from_corners,
    project_tag_points,
    quat_to_rvec,
    rvec_to_quat,
    solve_pose_stable,
    solve_tag_pnp,
)

__all__ = [
    "camera",
    "drawing",
    "geometry",
    "pnp",
    "UndistortCache",
    "open_camera",
    "COLORS",
    "TAG_PALETTE",
    "draw_axes",
    "draw_text",
    "info_panel",
    "put_text_outlined",
    "dist_coeffs_array",
    "euler_to_R",
    "quat_align",
    "quat_angle_deg",
    "quat_lerp",
    "quat_normalize",
    "ray_plane_intersection",
    "rotation_to_euler_deg",
    "tag_object_points",
    "PNP_FLAGS",
    "PoseCandidate",
    "PoseSmoother",
    "compute_reprojection_error",
    "image_points_from_corners",
    "project_tag_points",
    "quat_to_rvec",
    "rvec_to_quat",
    "solve_pose_stable",
    "solve_tag_pnp",
]
