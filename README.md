# AprilTag Monocular Vision

轻量级 AprilTag 单目检测、测距、6DOF 位姿估计工程。新人只需要从 [run.py](./run.py) 开始；根目录不再放一堆并列脚本入口。

## Quick Start

```bash
pip install -r requirements.txt
conda run -n cv python run.py
```

在 `run.py` 顶部手写配置，不需要命令行参数。默认输出目录：`data/results/run/`。

| `TASK` | 作用 | 主要产物 |
| --- | --- | --- |
| `"image"` | 单图检测、测距、位姿 | `image_result.json`, `image_debug.jpg` |
| `"folder"` | 批量图片生成 result、误差统计、matplotlib 对比图、debug 图 | `details.csv`, `summary.json`, `distance_plot.png`, `debug/*.jpg` |
| `"roi_debug"` | 验证动态 ROI、周期全图扫描、多 tag 并集 ROI | `roi_debug.csv`, `roi_debug/frame_*.jpg` |
| `"benchmark"` | 重复检测测运行时间 | `benchmark.json` |
| `"camera"` | 实时摄像头预览 | 控制台位姿输出，可选 OpenCV 窗口 |
| `"synthetic"` | 合成数据实验链路 | `data/dataset/`, `data/results/` |

## 常用配置点

`run.py` 中最常改的字段：

```python
TASK = "folder"
IMAGE_PATTERNS = ["data/real_distance/*.jpg"]
OUTPUT_DIR = "data/results/run"

CONFIG_OVERRIDES = {
    "tag": {"target_ids": None},        # None=不过滤 tag id
    "selection": {"max_tags": None},    # None=输出全部 tag
    "detection": {"dynamic_roi": {
        "enabled": False,
        "full_scan_interval": 10,
    }},
    "pose": {"pnp_flag": "IPPE_SQUARE", "stable": True},
}
```

距离标签从文件名解析：`d050_001.jpg -> 0.50m`，`d1.20m_001.jpg -> 1.20m`。

## 目录职责

| 路径 | 职责 |
| --- | --- |
| `run.py` | 唯一新人入口，手写任务和路径。 |
| `runner/` | 开箱即用流程：`measure.py` 批量测量，`evaluate.py` 统计，`plot.py` 出图，`roi_debug.py` ROI 验证，`benchmark.py` 性能测试。 |
| `release/` | 对外 SDK：稳定配置、检测、PnP、动态 ROI、多 tag 输出、schema、绘制。外部系统优先依赖这里。 |
| `vision/` | 共享视觉底座：相机、检测、几何、PnP、算法注册 `vision/measure.py`。 |
| `experiment/` | 合成实验链路：配置、数据生成、检测、评估、pipeline。 |
| `sim/` | 合成渲染与成像退化。 |
| `calib/` | 相机采集、标定、去畸变、profile 文件。 |
| `tools/` | 可选交互工具，例如平面距离测量。 |
| `camera_profiles/` | 可复用相机标定 JSON，应保留。 |
| `data/` | 本地数据和生成产物，大部分被 git 忽略。 |

## Release SDK

最小集成：

```python
from release import AprilTagEstimator, load_config

estimator = AprilTagEstimator(load_config("release/default_config.json"))
result = estimator.process_frame(frame_bgr)              # frame_bgr: OpenCV BGR
result = estimator.process_frame(frame_bgr, roi=(x, y, w, h))

if result.detected:
    tag = result.tags[0]
    print(tag.tag_id, tag.pose.depth_m, tag.pose.tvec, tag.pose.rvec)
```

默认 release 行为：

| 能力 | 默认/字段 |
| --- | --- |
| 多 tag | `tag.target_ids=null`, `selection.max_tags=null` |
| 位姿 | `pose.pnp_flag="IPPE_SQUARE"`, `pose.stable=true` |
| ROI | 支持外部 ROI、配置 ROI、动态 ROI |
| 防漏检 | 动态 ROI 可配置 `full_scan_interval=10` 周期全图扫描 |
| 多 tag ROI | 下一帧 ROI 使用上一帧所有 tag bbox 的外扩并集 |
| 输出 | `FrameResult.to_dict()` 可直接序列化 |

更多 SDK 字段见 [release/README.md](./release/README.md)。

## 实验模块命令

日常优先用 `run.py`。需要直接调内部模块时：

```bash
python -m vision.measure --image data/images/test_000.png
python -m experiment.dataset --no-degrade
python -m experiment.detect
python -m experiment.evaluate
python -m experiment.pipeline --steps gen detect eval
python -m release.cli --image data/real_distance/d050_001.jpg --compact
```

## 测试与验证

```bash
conda run -n cv python run.py
conda run -n cv python -c "from runner import RunSettings, run; run(RunSettings(task='roi_debug', output_dir='data/results/run_roi_test'))"
conda run -n cv python -m compileall run.py runner release vision experiment sim calib tools
conda run -n cv python -m release.cli --image data/real_distance/d050_001.jpg --compact
```

## 数据策略

不要提交本地采集、标定图片、合成数据、结果图、debug 图。`.gitignore` 已忽略：

`data/calib*/`, `data/dataset/`, `data/debug/`, `data/results/`, `data/results*.json`, `data/real/`, `data/review/`, `data/verify/`, `data/undistort_compare*/`, `*.docx`。
