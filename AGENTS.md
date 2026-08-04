# AGENTS.md

This file provides guidance for AI coding agents (OpenCode/Claude Code etc.) working with code in this repository.

## 项目概述

AprilTag 单目检测、距离测量与 6DOF 位姿估计工程。包含对外集成 SDK (`release/`)、工作流入口 (`runner/`)、合成数据实验 (`experiment/` + `sim/`) 和共享视觉算法 (`vision/`)。

## 常用命令

```bash
# 本地开发依赖装在 conda 环境 cv 中（base 环境没有 cv2），README 一律用：
conda run -n cv python ...   # 例如 conda run -n cv python run.py

# 安装依赖
pip install -r requirements.txt

# 主入口（编辑 run.py 顶部变量后运行）
conda run -n cv python run.py

# 运行测试
python -m unittest discover -s tests

# 运行单个测试文件
python -m unittest tests/test_release_estimator.py
python -m unittest tests/test_runner_workflows.py

# 语法检查（无 linter，用 compileall 做编译检查，与 CI 一致）
python -m compileall run.py runner release vision experiment sim calib tools examples tests

# Release SDK CLI
python -m release.cli --image data/real_distance/d050_001.jpg --compact

# 最小示例（release SDK 用法）
python examples/quickstart.py

# 合成实验管线
python -m experiment.pipeline --steps gen detect eval
```

## 架构

### 双配置体系

项目存在两套独立的配置系统，不要混用：

| 配置 | 文件 | 加载方式 | 使用者 |
|---|---|---|---|
| **Release SDK** | `release/default_config.json` | `release.config.load_config(path, overrides)` → frozen `VisionConfig` dataclass | `release/`、`runner/` |
| **Experiment** | `pipeline_config.json` | `experiment.config.get_config()` → mutable `Config` class | `experiment/`、`sim/`、`vision/measure.py`、`vision/detector.py` |

`runner/` 的工作流统一使用 Release SDK 配置。`run.py` 中的 `CONFIG_OVERRIDES` 作为 `overrides` 由 `load_config` 深合并到 Release 配置上（深合并实现为 `release.config.merge_dict`）。

### 模块依赖方向

```
run.py → runner/ → release/ → vision/
experiment/ → sim/ → vision/
calib/      → vision/
```

- `vision/` 是共享算法层，不依赖 `release/` 或 `runner/`。
- `release/` 是对外 SDK 边界，外部系统只应依赖 `release/` 的公开接口；`release/config.py` 为独立配置体系，`release/roi.py` 的 `RoiTracker` 承载动态 ROI 状态机。
- `runner/` 封装用户工作流，内部调用 `release.AprilTagEstimator` 处理帧。
- `runner/dispatch.py` 是任务分发中心，通过 `TASKS` 字典映射 task 名到处理函数。
- `sim/` 的退化/渲染参数取自 `experiment.config.get_config()`；`sim/markers.py` 提供合成 marker 图案（`make_marker_frame`）。
- `calib/` 的棋盘格逻辑统一在 `calib/checkerboard.py`（`parse_pattern`/`find_corners`/`make_object_points`，`pattern=(cols, rows)` 均为内角点数量）。

### 注册表模式

项目使用两个插件注册表：

1. **测距算法注册表** (`vision/measure.py`): `register(name, fn, gt="eucl"|"depth")` → `METHODS` 字典。新算法定义 `measure_xxx(corners, K, tag_size)` 后注册即可。
2. **检测器注册表** (`vision/detector.py`): `register_detector(name, create_fn, detect_fn)` → `DETECTORS` 字典。通过 `pipeline_config.json` 的 `detection.type` 字段选择。

### 关键数据流

`AprilTagEstimator.process_frame(frame_bgr, roi=None)`:
1. 去畸变（可选，`camera.undistort`）→ 缩放 K
2. ROI 决策（`release/roi.py` 的 `RoiTracker`：显式参数 > 周期全图扫描 > 动态 ROI > 固定配置 ROI > 全图）
3. 检测（`release/detector.py` 薄适配 → `vision/detector.py` ArUco）
4. 目标选择与排序（`selection.sort_by` / `max_tags`）
5. PnP 位姿解算（IPPE_SQUARE + 稳定候选选择 + 跳变抑制）
6. 距离校正（`distance_correction`）
7. 返回 `FrameResult`（含 `TagResult[]`，每个有 `PoseResult`）

## 开发规则

- **Python 3.9+**，4 空格缩进。
- **根目录保持轻量**；新增流程放进 `runner/` 或已有包内，不要新增根脚本。
- **角点顺序必须保持 TL, TR, BR, BL**，仿真 (`sim/`)、检测 (`vision/detector.py`)、PnP (`vision/pnp.py`)、`vision/geometry.py` 的 `tag_object_points` 必须一致。
- **配置不要散落硬编码**：相机、tag、路径等统一放 `run.py` 启动选项、`release/default_config.json` 或 `pipeline_config.json`。
- **修改 ROI、多 tag、PnP、schema 时**，同时检查 `release/`、`runner/roi_debug.py` 和 `release/README.md`。
- **数据管理**：`data/images/`、`data/print/`、`data/real_distance/`、`data/real_distance_1280/` 是已入库的示例资产（测试与 demo 依赖），不要删除；生成产物（标定图、合成数据、结果、debug 图）不提交，`.gitignore` 已覆盖 `data/` 下的产物目录。可复用标定 JSON 留在 `camera_profiles/`。
- 真实距离评估时，文件名编码距离：`d050_001.jpg` = 0.50m，`d1.20m_001.jpg` = 1.20m，`d750mm_001.jpg` = 0.75m（由 `runner.common.parse_distance_m` 解析）。

## 工作流任务

`run.py` 的 `TASK` 可选值：`image`、`folder`、`benchmark`、`roi_debug`、`camera`、`synthetic`。任务映射在 `runner/dispatch.py` 的 `TASKS` 字典中。
