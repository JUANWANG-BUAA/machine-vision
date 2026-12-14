# AprilTag Monocular Vision

[![CI](https://github.com/JUANWANG-BUAA/machine-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/JUANWANG-BUAA/machine-vision/actions/workflows/ci.yml)
[![Showcase](https://img.shields.io/badge/Showcase-GitHub_Pages-0f766e)](https://juanwang-buaa.github.io/machine-vision/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

AprilTag 单目检测、毫米级测距与 6DOF 位姿估计工程。项目包含可直接运行的工作流入口（`run.py`）、对外集成 SDK（`release/`）、共享视觉几何库（`vision/`）、合成退化实验流水线（`experiment/` + `sim/`）以及基于 GitHub Pages 的交互式展示台。

> **交互式在线展示台**：[https://juanwang-buaa.github.io/machine-vision/](https://juanwang-buaa.github.io/machine-vision/)（源码位于 [`docs/index.html`](./docs/index.html)，包含动态 ROI 沙盒、实测 18 帧误差明细与高清预览画廊）。

## 快速开始

要求 Python 3.9+，依赖见 `requirements.txt`（opencv-python、numpy、matplotlib）。

```bash
pip install -r requirements.txt
conda run -n cv python run.py
```

`run.py` 是项目主入口，顶部只保留 `TASK` 和 `CONFIG_OVERRIDES` 两个变量；输入路径、输出目录、摄像头参数等其余选项通过 `runner.RunSettings` 的关键字参数调整。默认输出目录为 `data/results/run/`。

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

示例：批量处理真实距离图像并生成统计结果。`run.py` 中只定义 `TASK` 与 `CONFIG_OVERRIDES`，其余选项以 `RunSettings` 关键字参数覆盖：

```python
TASK = "folder"

CONFIG_OVERRIDES = {
    "tag": {"target_ids": None},
    "selection": {"max_tags": None},
    "detection": {"dynamic_roi": {
        "enabled": False,
        "full_scan_interval": 10,
    }},
    "pose": {"pnp_flag": "IPPE_SQUARE", "stable": True},
}

def main():
    run(RunSettings(
        task=TASK,
        config_overrides=CONFIG_OVERRIDES,
        # image_patterns=["data/real_distance/*.jpg"],
        # output_dir="data/results/run",
    ))
```

批量评估会从文件名解析真实距离，例如 `d050_001.jpg` 表示 `0.50m`，`d1.20m_001.jpg` 表示 `1.20m`。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `run.py` | 主工作流入口。 |
| `pyproject.toml` | 打包元数据（setuptools）。 |
| `runner/` | 工作流封装：测量、统计、绘图、ROI 调试、性能测试、摄像头和合成实验调度。 |
| `examples/` | 示例入口：`quickstart.py`（SDK 最小用法）和 `generate_demo_assets.py`（演示图生成）。 |
| `tests/` | 基于 `unittest` 的 smoke 和集成测试。 |
| `release/` | 对外集成 SDK：配置、检测、PnP、动态 ROI（`roi.py` 的 `RoiTracker`）、多 tag 输出、schema 和绘制接口。 |
| `vision/` | 共享视觉模块：相机、检测、几何、PnP、绘制和测距算法注册。 |
| `experiment/` | 合成数据实验链路：配置、数据生成、检测、评估和 pipeline。 |
| `sim/` | 合成渲染、成像退化和 marker 图案生成（`markers.py`）。 |
| `calib/` | 相机采集、棋盘格标定（`checkerboard.py`）、去畸变和 profile 文件处理。 |
| `tools/` | 可选交互工具，例如标签平面距离测量。 |
| `camera_profiles/` | 可复用相机标定 JSON。 |
| `data/` | 已入库的示例资产（`images/`、`print/`、`real_distance*/`）与本地生成产物。 |
| `docs/` | 交互式展示界面（[`docs/index.html`](./docs/index.html)）与同步可视化素材（`docs/assets/`）。 |
| `.github/` | GitHub Actions CI（compileall + unittest，Python 3.9/3.11/3.12）与 Pages 部署。 |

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
python examples/quickstart.py
python examples/generate_demo_assets.py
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
conda run -n cv python -m compileall run.py runner release vision experiment sim calib tools examples tests
conda run -n cv python -m release.cli --image data/real_distance/d050_001.jpg --compact
```

## 数据管理

`data/images/`、`data/print/`、`data/real_distance/`、`data/real_distance_1280/` 是已入库的示例资产，测试与 demo 依赖它们，请勿删除。生成产物（标定图、合成数据集、调试图、评估结果等）不纳入版本控制，`.gitignore` 已覆盖：

`data/calib*/`, `data/dataset/`, `data/debug/`, `data/results/`, `data/results*.json`, `data/real/`, `data/review/`, `data/verify/`, `data/undistort_compare*/`, `*.docx`。

## License

Project source code is released under the [MIT License](./LICENSE). Third-party dependencies are distributed under their own licenses.
