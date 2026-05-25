# Release SDK

`release/` 是对外集成层：输入 OpenCV BGR 图像，输出 AprilTag 检测、距离、6DOF 位姿、ROI 元数据。外部小车、机器人、ROS、视频流服务优先依赖这里，不直接调用 `runner/` 或 `experiment/`。

## 最小接口

```python
from release import AprilTagEstimator, load_config

config = load_config("release/default_config.json")
estimator = AprilTagEstimator(config)

result = estimator.process_frame(frame_bgr)
result = estimator.process_frame(frame_bgr, roi=(x, y, w, h))

if result.detected:
    tag = result.tags[0]
    pose = tag.pose
    print(tag.tag_id, pose.depth_m, pose.distance_m, pose.tvec, pose.rvec)
```

命令行 smoke test：

```bash
python -m release.cli --image data/real_distance/d050_001.jpg --compact
python -m release.cli --image data/real_distance/d050_001.jpg --debug-image /tmp/tag_debug.jpg
```

## 默认配置

`default_config.json` 是 demo 配置，不是通用相机参数。上车至少替换：

| 字段 | 说明 |
| --- | --- |
| `camera.K` | 当前分辨率对应内参。SDK 会按输入帧尺寸缩放。 |
| `camera.dist_coeffs` | 标定得到的畸变参数。 |
| `camera.image_width`, `camera.image_height` | 标定分辨率。 |
| `tag.family` | AprilTag 字典。 |
| `tag.size_m` | 打印外框真实边长，单位 m。 |

默认实时策略：`camera.undistort=false`，不整帧 remap；PnP 直接使用 `dist_coeffs`，更适合实时系统。

## ROI 与多 Tag

| 配置 | 行为 |
| --- | --- |
| `process_frame(frame, roi=(x,y,w,h))` | 只检测 ROI，角点自动映射回原图坐标。 |
| `detection.roi` | 固定配置 ROI。 |
| `detection.dynamic_roi.enabled=true` | 使用上一帧检测 bbox 外扩作为下一帧 ROI。 |
| `detection.dynamic_roi.full_scan_interval=10` | 每 10 帧强制全图检测，发现 ROI 外新 tag，降低漏检。 |
| `detection.dynamic_roi.miss_fallback=3` | 连续丢失后回退全图或固定 ROI。 |
| `tag.target_ids=null` | 不按 ID 过滤。 |
| `selection.max_tags=null` | 输出所有目标 tag。 |
| `selection.sort_by` | `detected`, `tag_id`, `area`, `distance`。 |

动态 ROI 的下一帧区域是所有已检测 tag bbox 的外扩并集，不是单 tag 裁剪。

## 返回字段

```python
result.detected
result.error
result.tags
result.metadata["timing_ms"]
result.metadata["roi_source"]      # full, dynamic, config, external
result.metadata["roi"]
result.metadata["dynamic_roi"]

tag = result.tags[0]
tag.tag_id
tag.corners                       # TL, TR, BR, BL
tag.center_px
tag.bbox
tag.area_px2
tag.avg_edge_px

pose = tag.pose
pose.ok
pose.distance_m                   # 欧几里得距离
pose.depth_m                      # tvec[2]，前向距离
pose.distance_corrected_m
pose.depth_corrected_m
pose.tvec                         # [tx, ty, tz]
pose.rvec
pose.reprojection_error_px
pose.pnp_flag
pose.candidates
pose.held
pose.jump_rot_deg
pose.jump_trans_m
pose.error

payload = result.to_dict()
```

控制建议：停车距离优先用 `pose.depth_m`；左右纠偏用 `pose.tvec[0]`；`pose.distance_m` 是相机到 tag 中心的欧几里得距离。

## 配置骨架

```json
{
  "camera": {
    "image_width": 1920,
    "image_height": 1080,
    "K": [[...], [...], [...]],
    "dist_coeffs": [...],
    "undistort": false
  },
  "tag": {
    "family": "DICT_APRILTAG_36h11",
    "size_m": 0.1,
    "target_ids": null
  },
  "detection": {
    "preprocess": "none",
    "corner_refine": true,
    "roi": null,
    "dynamic_roi": {
      "enabled": false,
      "expand": 1.5,
      "miss_fallback": 3,
      "full_scan_interval": 10
    }
  },
  "selection": {
    "sort_by": "distance",
    "max_tags": null
  },
  "pose": {
    "pnp_flag": "IPPE_SQUARE",
    "stable": true,
    "smooth_alpha": 1.0,
    "max_rot_jump_deg": 45.0,
    "max_trans_jump_m": 0.2
  },
  "distance_correction": {
    "enabled": false,
    "slope": 1.0,
    "intercept_m": 0.0,
    "apply_to": "distance"
  }
}
```

线性距离校正公式：`corrected = (raw - intercept_m) / slope`。

## Debug 绘制

```python
from release import draw_result

debug_frame = draw_result(frame_bgr, result)
```
