# AprilTag Monocular Vision

AprilTag 单目检测、距离测量与 6DOF 位姿估计工程。项目包含一个可直接运行的工作流入口、一个对外集成 SDK，以及用于合成实验、标定和调试的内部模块。

## 快速开始

```bash
pip install -r requirements.txt
conda run -n cv python run.py
```

`run.py` 是项目主入口。常用任务、输入路径、输出路径和配置覆盖项都在文件顶部定义。默认输出目录为 `data/results/run/`。

## 工作流任务

| `TASK` | 用途 | 输出 |
| --- | --- | --- |
| `"image"` | 单张图像检测、测距和位姿估计 | `image_result.json`, `image_debug.jpg` |
| `"folder"` | 批量图像检测、误差统计、距离对比图和调试图 | `details.csv`, `summary.json`, `distance_plot.png`, `debug/*.jpg` |
| `"roi_debug"` | 动态 ROI、周期全图扫描和多 tag ROI 合并验证 | `roi_debug.csv`, `roi_debug/frame_*.jpg` |
| `"benchmark"` | 检测链路运行时间统计 | `benchmark.json` |
| `"camera"` | 实时摄像头检测预览 | 控制台位姿输出，可选 OpenCV 窗口 |
| `"synthetic"` | 合成数据生成、检测和评估 | `data/dataset/`, `data/results/` |

## 演示素材

演示图片由 `examples/generate_demo_assets.py` 生成，源数据来自仓库内的仿真样本和真实距离样本。

| 场景 | 预览 |
| --- | --- |
| 仿真图像检测：角点、bbox、PnP 坐标轴、tvec/rvec、重投影误差 | <img src="examples/assets/synthetic_detection.jpg" width="360"> |
| 真实图像检测：实际实验箱图像、距离、深度和姿态信息 | <img src="examples/assets/real_detection.jpg" width="360"> |
| 动态 ROI 与周期全图扫描 | <img src="examples/assets/roi_full_scan_sequence.jpg" width="520"> |
| 多 tag 并集 ROI | <img src="examples/assets/multitag_union_roi.jpg" width="520"> |
| 真实距离测量对比：测量散点和残差曲线 | <img src="examples/assets/distance_comparison.png" width="420"> |
| 全图检测与 ROI 检测耗时对比：延迟、FPS 和 ROI 预览 | <img src="examples/assets/optimization_comparison.png" width="420"> |

## 常用配置

示例：批量处理真实距离图像并生成统计结果。

```python
TASK = "folder"
IMAGE_PATTERNS = ["data/real_distance/*.jpg"]
OUTPUT_DIR = "data/results/run"

CONFIG_OVERRIDES = {
    "tag": {"target_ids": None},
    "selection": {"max_tags": None},
    "detection": {"dynamic_roi": {
        "enabled": False,
        "full_scan_interval": 10,
    }},
    "pose": {"pnp_flag": "IPPE_SQUARE", "stable": True},
}
```

批量评估会从文件名解析真实距离，例如 `d050_001.jpg` 表示 `0.50m`，`d1.20m_001.jpg` 表示 `1.20m`。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `run.py` | 主工作流入口。 |
| `runner/` | 工作流封装：测量、统计、绘图、ROI 调试、性能测试、摄像头和合成实验调度。 |
| `examples/` | 可直接运行的工作流示例。 |
| `tests/` | 基于 `unittest` 的 smoke 和集成测试。 |
| `release/` | 对外集成 SDK：配置、检测、PnP、动态 ROI、多 tag 输出、schema 和绘制接口。 |
| `vision/` | 共享视觉模块：相机、检测、几何、PnP、绘制和测距算法注册。 |
| `experiment/` | 合成数据实验链路：配置、数据生成、检测、评估和 pipeline。 |
| `sim/` | 合成渲染和成像退化。 |
| `calib/` | 相机采集、标定、去畸变和 profile 文件处理。 |
| `tools/` | 可选交互工具，例如标签平面距离测量。 |
| `camera_profiles/` | 可复用相机标定 JSON。 |
| `data/` | 本地数据和生成产物。 |

## Release SDK

外部系统可直接使用 `release/`：

```python
from release import AprilTagEstimator, load_config

estimator = AprilTagEstimator(load_config("release/default_config.json"))
result = estimator.process_frame(frame_bgr)
result = estimator.process_frame(frame_bgr, roi=(x, y, w, h))

if result.detected:
    tag = result.tags[0]
    print(tag.tag_id, tag.pose.depth_m, tag.pose.tvec, tag.pose.rvec)
```

默认 SDK 行为：

| 能力 | 配置 |
| --- | --- |
| 多 tag 输出 | `tag.target_ids=null`, `selection.max_tags=null` |
| 位姿估计 | `pose.pnp_flag="IPPE_SQUARE"`, `pose.stable=true` |
| ROI | 支持外部 ROI、配置 ROI 和动态 ROI |
| 周期全图扫描 | `detection.dynamic_roi.full_scan_interval=10` |
| 多 tag ROI | 使用所有检测 tag bbox 的外扩并集作为下一帧 ROI |
| 序列化 | `FrameResult.to_dict()` |

完整 SDK 字段见 [release/README.md](./release/README.md)。

## 内部模块命令

```bash
python examples/run_single_image.py
python examples/run_folder_report.py
python examples/run_roi_debug.py
python examples/generate_demo_assets.py
python -m vision.measure --image data/images/test_000.png
python -m experiment.dataset --no-degrade
python -m experiment.detect
python -m experiment.evaluate
python -m experiment.pipeline --steps gen detect eval
python -m release.cli --image data/real_distance/d050_001.jpg --compact
```

## 验证

```bash
conda run -n cv python run.py
conda run -n cv python -m unittest discover -s tests
conda run -n cv python -c "from runner import RunSettings, run; run(RunSettings(task='roi_debug', output_dir='data/results/run_roi_test'))"
conda run -n cv python -m compileall run.py runner release vision experiment sim calib tools
conda run -n cv python -m release.cli --image data/real_distance/d050_001.jpg --compact
```

## 数据管理

生成数据、调试图、评估结果和本地采集素材不纳入版本控制。`.gitignore` 已覆盖：

`data/calib*/`, `data/dataset/`, `data/debug/`, `data/results/`, `data/results*.json`, `data/real/`, `data/review/`, `data/verify/`, `data/undistort_compare*/`, `*.docx`。

## License

Project source code is released under the [MIT License](./LICENSE). Third-party dependencies are distributed under their own licenses.
