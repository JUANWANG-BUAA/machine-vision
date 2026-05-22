# AprilTag 对外集成 SDK

`release/` 是给外部系统使用的轻量级 AprilTag 位姿估计包，适合接入小车、机器人控制程序、ROS 节点或视频流服务。

它和项目里的实验管线是分离的。外部系统应该依赖这里的稳定接口，而不是直接调用 `detect_and_measure.py`、`measure.py` 或实验用的 `pipeline_config.json`。

## 核心接口

外部视频流只需要把 OpenCV 的 BGR 图像帧传进来：

```python
from release import AprilTagEstimator, load_config

config = load_config("release/default_config.json")
estimator = AprilTagEstimator(config)

result = estimator.process_frame(frame_bgr)
```

`frame_bgr` 就是 `cv2.VideoCapture.read()` 返回的图像帧。

## 默认配置

[default_config.json](./default_config.json) 使用已有的 1920x1080 相机标定作为 demo：

- `fx = fy = 1694.2494370992247`
- `cx = 1013.6831190619754`
- `cy = 502.9554053455897`
- 畸变参数来自 `camera_profiles/cam_1920x1080.json`
- 默认不对整帧去畸变，PnP 直接使用畸变系数，实时性更好
- 标签族为 `DICT_APRILTAG_36h11`
- 标签实际边长为 `0.1m`

如果输入帧不是 1920x1080，SDK 会按当前帧宽高自动缩放 K 矩阵。

## 视频流示例

```python
import cv2
from release import AprilTagEstimator, load_config

estimator = AprilTagEstimator(load_config("release/default_config.json"))

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

while True:
    ok, frame = cap.read()
    if not ok:
        continue

    result = estimator.process_frame(frame)
    if not result.detected:
        print("未检测到标签:", result.error)
        continue

    tag = result.tags[0]
    pose = tag.pose

    print("tag id:", tag.tag_id)
    print("欧几里得距离:", pose.distance_m)
    print("前向深度:", pose.depth_m)
    print("平移向量:", pose.tvec)
    print("旋转向量:", pose.rvec)
```

## 小车控制建议字段

对小车来说，通常不要只看 `distance_m`。更推荐使用：

- `pose.depth_m`：相机光轴方向的前向距离，适合做停车距离。
- `pose.tvec[0]`：左右偏移，适合做转向修正。
- `pose.tvec[1]`：上下偏移，一般用于调试或云台控制。
- `pose.distance_m`：相机到标签中心的欧几里得距离。

简单控制逻辑示例：

```python
if not result.detected:
    stop_or_search()
else:
    tag = result.tags[0]
    depth = tag.pose.depth_m
    lateral = tag.pose.tvec[0]

    if depth < 0.35:
        stop()
    else:
        steer = clamp(lateral * 1.5, -1.0, 1.0)
        speed = clamp((depth - 0.35) * 0.5, 0.0, 0.4)
        drive(speed, steer)
```

## 命令行 Demo

打印简短摘要：

```bash
conda run -n cv python -m release.cli --image data/real_distance/d050_001.jpg
```

输出完整 JSON：

```bash
conda run -n cv python -m release.cli \
  --image data/real_distance/d050_001.jpg \
  --json \
  --output /private/tmp/release_d050.json
```

## 返回对象

`process_frame()` 返回 `FrameResult` 对象。

常用字段：

```python
result.detected          # 是否检测到目标标签
result.error             # 未检测到或失败原因
result.tags              # TagResult 列表

tag = result.tags[0]
tag.tag_id               # 标签 ID
tag.corners              # 四个角点，顺序 TL/TR/BR/BL
tag.center_px            # 标签中心像素坐标

pose = tag.pose
pose.ok                  # PnP 是否成功
pose.distance_m          # 欧几里得距离
pose.depth_m             # 前向深度，即 tvec[2]
pose.tvec                # 平移向量 [tx, ty, tz]
pose.rvec                # 旋转向量
pose.reprojection_error_px
```

需要传给其他进程或网络服务时：

```python
payload = result.to_dict()
```

## JSON 输出格式

```json
{
  "schema_version": "apriltag.release.result.v1",
  "detected": true,
  "tags": [
    {
      "tag_id": 0,
      "corners": [[0, 0], [1, 0], [1, 1], [0, 1]],
      "center_px": [0.5, 0.5],
      "pose": {
        "ok": true,
        "distance_m": 0.5,
        "depth_m": 0.5,
        "tvec": [0.0, 0.0, 0.5],
        "rvec": [0.0, 0.0, 0.0],
        "reprojection_error_px": 0.1,
        "pnp_flag": "ITERATIVE",
        "error": null
      }
    }
  ],
  "error": null
}
```

## 配置文件

核心字段：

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
    "target_ids": [0]
  },
  "detection": {
    "preprocess": "none",
    "corner_refine": true
  },
  "pose": {
    "pnp_flag": "ITERATIVE"
  }
}
```

上车部署时，至少要替换：

- `camera.K`
- `camera.dist_coeffs`
- `camera.image_width`
- `camera.image_height`
- `tag.size_m`

`tag.size_m` 必须等于实际打印出来的 AprilTag 外框边长，单位是米。

默认配置里 `camera.undistort=false`。这表示不对整帧做去畸变 remap，而是在 PnP
计算时把 `dist_coeffs` 传给 OpenCV。这样更适合实时小车系统。如果你的摄像头畸变很大，
或者后续算法必须依赖矫正后的图像，再改成 `true`。
