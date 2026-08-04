# Release SDK

`release/` 提供稳定的 AprilTag 检测与位姿估计接口。输入为 OpenCV BGR 图像，输出包含 tag ID、角点、距离、6DOF 位姿、ROI 状态和耗时信息，适用于机器人、小车、ROS 节点和视频流服务集成。

## 基本接口

```python
from release import AprilTagEstimator, load_config

config = load_config()  # 默认加载 release/default_config.json
# 也可以传自定义路径，并用 overrides 深合并覆盖部分字段：
# config = load_config("my_config.json", overrides={"tag": {"size_m": 0.05}})
estimator = AprilTagEstimator(config)

result = estimator.process_frame(frame_bgr)
result = estimator.process_frame(frame_bgr, roi=(x, y, w, h))

if result.detected:
    tag = result.tags[0]
    pose = tag.pose
    print(tag.tag_id, pose.depth_m, pose.distance_m, pose.tvec, pose.rvec)
```

命令行验证：

```bash
python -m release.cli --image data/real_distance/d050_001.jpg --compact
python -m release.cli --image data/real_distance/d050_001.jpg --debug-image /tmp/tag_debug.jpg
```

CLI 退出码约定：`0`=成功检测到 tag；`1`=未检测到 tag；`2`=输入错误（读图失败、`--roi` 格式错误等）。

## 配置要求

`default_config.json` 内嵌的相机内参是 demo 快照（取自 `camera_profiles/cam_1920x1080.json` 的 1920x1080 标定结果），仅用于跑通示例和测试。实际部署时必须替换为自己的标定，涉及以下字段：

| 字段 | 说明 |
| --- | --- |
| `camera.K` | 标定分辨率下的相机内参矩阵。 |
| `camera.dist_coeffs` | 标定得到的畸变参数。 |
| `camera.image_width`, `camera.image_height` | 标定图像分辨率。 |
| `tag.family` | AprilTag 字典。 |
| `tag.size_m` | 实际打印外框边长，单位为米。 |

运行时若输入帧尺寸与标定分辨率不同，SDK 会按比例缩放 `K`。默认 `camera.undistort=false`，即不对整帧做 remap，而是在 PnP 中直接使用畸变参数。

## ROI 与多 Tag

| 配置 | 行为 |
| --- | --- |
| `process_frame(frame, roi=(x,y,w,h))` | 只在指定 ROI 内检测，输出角点仍为原图坐标。 |
| `detection.roi` | 固定 ROI。 |
| `detection.dynamic_roi.enabled=true` | 根据上一帧检测结果生成下一帧 ROI。 |
| `detection.dynamic_roi.full_scan_interval=10` | 每 10 帧执行一次全图检测，用于发现 ROI 外的新 tag。 |
| `detection.dynamic_roi.miss_fallback=3` | 连续丢失后回退到全图或固定 ROI。 |
| `tag.target_ids=null` | 不按 tag ID 过滤。 |
| `selection.max_tags=null` | 输出所有目标 tag。 |
| `selection.sort_by` | 支持 `detected`, `tag_id`, `area`, `distance`。 |

动态 ROI 使用所有已检测 tag bbox 的外扩并集作为下一帧检测区域。

## 返回字段

```python
result.detected
result.error
result.tags
result.camera                     # K, dist_coeffs_used_for_pose, scale_x/scale_y 等
result.metadata["timing_ms"]
result.metadata["roi_source"]     # full / argument / full_scan / dynamic / config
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
pose.effective_distance_m         # 校正后距离（未启用校正时回退 distance_m）
pose.effective_depth_m            # 校正后深度（未启用校正时回退 depth_m）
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

控制侧通常使用 `pose.depth_m` 作为前向距离，使用 `pose.tvec[0]` 作为左右偏移。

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

线性距离校正公式：

```text
corrected = (raw - intercept_m) / slope
```

## 调试绘制

```python
from release import draw_result

debug_frame = draw_result(frame_bgr, result)                      # 默认返回新图 + 信息面板
debug_frame = draw_result(frame_bgr, result, show_axes=True)      # 叠加 tag 坐标轴
debug_frame = draw_result(frame_bgr, result, show_corners=True)   # 标注角点
```

`draw_result(frame, result, copy=True, show_axes=False, show_panel=True, show_corners=False)`：

- `copy=True` 返回新图；`False` 在原图上原地绘制。
- `show_panel=True` 在左上角绘制半透明信息面板，每个 tag 一行：ID、距离、深度、重投影误差。
- `show_axes=True` 用 `camera.K` 和 rvec/tvec 绘制 tag 坐标轴（`cv2.drawFrameAxes`，X 红 / Y 绿 / Z 蓝）。
- `show_corners=True` 按 TL/TR/BR/BL 语义名标注四个角点（与 `tag.corners` 顺序一致）。
- 所有线宽和字号随图像分辨率自适应缩放（1080p 为基准 1.0）。
