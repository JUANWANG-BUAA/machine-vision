# AGENTS.md

> 本文件供 AI coding agent 阅读。假设读者对该项目一无所知。

## 项目概述

这是一个 **AprilTag 单目视觉仿真与测距系统**，用于在受控合成数据环境下开发和评估 AprilTag 测距 / 6DOF 位姿估计算法。

核心能力：
- **合成数据生成**：通过针孔相机模型渲染带精确 6DOF 真值的 AprilTag 图像，并施加 5 阶段真实感退化（镜头畸变 → 离焦模糊 → 传感器噪声 → 亮度抖动 → JPEG 压缩）。
- **算法试验台**：内置算法注册表，可快速插入新测距算法，批量运行后自动对比真值评估误差。
- **真实相机支持**：支持棋盘格标定、去畸变、实时测距 / 位姿预览、回归校正、共面交互测量。

项目主要使用**简体中文**编写注释和文档。

---

## 技术栈与依赖

- **语言**：Python 3.8+（环境中实际使用 Python 3.12）
- **核心依赖**：
  - `opencv-python>=4.8.0`（AprilTag/ArUco 检测、PnP、标定、图像处理）
  - `numpy>=1.24.0`
- **无构建系统**：纯脚本项目，无需编译、打包或安装。直接 `python <脚本.py>` 运行。
- **测试框架**：pytest（`pyproject.toml` 中配置），9 个 sanity tests 在 `tests/` 目录。
- **包管理**：`pyproject.toml` 配置 ruff lint + pytest，`requirements.txt` 管理依赖。

安装依赖：
```bash
pip install -r requirements.txt
```

---

## 项目结构

```
project/machine-vision/
├── pipeline_config.json      # 唯一配置文件（所有参数的单一真相源）
├── config.py                 # 类型安全的配置加载器 + 全局缓存单例 get_config()
├── pyproject.toml            # 项目元数据 + ruff/pytest 配置
├── requirements.txt          # 依赖清单
│
├── run_pipeline.py           # 一键 orchestrator：gen → detect → eval → visualize
├── dataset_gen.py            # 数据集生成器（按配置扫描参数批量渲染+退化）
├── detect_and_measure.py     # 批量检测 + 测距（被 eval/visualize 复用核心函数）
├── measure.py                # 算法注册表（METHODS + register()）
├── eval.py                   # 仿真数据评估（误差统计 + Scale Band + 6DOF）
├── visualize.py              # 调试可视化（角点/边长/PnP坐标轴/GT叠加）
├── eval_real_distance.py     # 真实照片距离评估 + 线性回归
├── eval_6dof.py              # 真实照片 6DOF 位姿评估
├── live_pose.py              # 实时 6DOF 位姿预览（摄像头流）
├── live_measure.py           # 实时 PnP 测距（支持回归校正）
├── measure_on_plane.py       # 交互式共面测量（鼠标点击两点 → 3D 距离）
├── camera_profile.py         # CameraProfile 数据类（K + 畸变系数 + 分辨率缩放）
├── _writer.py                # 微型跨平台写文件工具（cat > file 的替代）
│
├── sim/                      # 仿真引擎
│   ├── __init__.py
│   ├── simulator.py          # 核心渲染器：simulate(x,y,z,yaw,pitch,roll) → PNG + JSON
│   └── noise.py              # 5 阶段退化管线
│
├── calib/                    # 相机标定工具
│   ├── __init__.py
│   ├── capture.py            # 交互式棋盘格采集（自动质量检查：模糊/覆盖/亮度/边缘）
│   ├── calibrate.py          # 棋盘格标定 → CameraProfile JSON
│   └── undistort.py          # 去畸变对比 + 重投影误差统计
│
├── vision/                   # 共享视觉算法库（规范源，所有新代码应从此 import）
│   ├── __init__.py
│   ├── detector.py           # 检测器注册表（DETECTORS）、create_detector()→DetectionSession、detect_tag()
│   ├── roi.py                # RoiTracker、MultiRoiTracker、DetectionSession（检测器+tracker 实例绑定）
│   ├── geometry.py           # 标签 3D 角点、四元数运算、dist_coeffs 标准化、rotation_to_euler_deg()
│   ├── pnp.py                # PnP 求解、solve_pose_homography(DLT+Faugeras+回退)、solve_pose_stable(IPPE_SQUARE+temporal hold+held_count 恢复)、PoseSmoother
│   ├── camera.py             # 打开摄像头、UndistortCache（缓存 remap 表）
│   └── drawing.py            # 文字叠加、3D 坐标轴绘制

├── _console.py               # ensure_utf8_stdout() — Windows 中文编码修复（幂等）
│
├── camera_profiles/          # 相机标定 JSON 文件
│   ├── cam_1920x1080.json    # 当前默认标定文件
│   ├── camera1_1280x720.json # 1280×720 标定
│   └── ...                   # 多个带后缀变体（filtered/fixed_aspect/zero_tangent/refined/rational）
│
├── tests/                    # pytest sanity tests
│   ├── test_geometry.py      # euler 往返、quat 往返、归一化
│   └── test_pnp.py           # PnP 完美角点、homography 畸变

├── docs/                     # 设计文档
│   ├── cnn-pose-estimation-design.md
│   └── rpi4-apriltag-optimization-design.md
│
└── data/                     # 数据产物（可重新生成，部分在 .gitignore 中）
    ├── images/               # 5 张仿真器测试图 + JSON 真值
    ├── dataset/              # dataset_gen.py 生成的完整数据集
    ├── results/              # detect_and_measure.py / eval.py 输出
    │   ├── results.json
    │   ├── report_*.json
    │   └── real_distance/    # eval_real_distance.py + eval_6dof.py 输出（CSV、回归 JSON、PNG 图）
    ├── debug/                # visualize.py 输出
    ├── calib/                # 棋盘格标定照片
    ├── undistort_compare/    # 去畸变对比图
    ├── real/                 # live_pose.py 保存帧
    ├── real_distance/        # 真实距离评估照片（文件名编码真值距离）
    └── real_measure/         # live_measure.py 保存帧
```

---

## 核心架构与运行模式

### 双模式运行

所有处理图像的脚本均支持两种模式，通过 `pipeline_config.json` 中的 `camera_profile` 字段切换：

1. **仿真模式**（`camera_profile: null`）：
   - 使用 `camera` 段内嵌的内参（fx, fy, cx, cy）。
   - 从 `sample_list.json` 读取样本列表。
   - 每张图附带同名 `.json` 真值文件。

2. **真实相机模式**（`camera_profile: "camera_profiles/xxx.json"`）：
   - 从标定文件加载 K 矩阵 + 畸变系数。
   - 处理前自动去畸变（`UndistortCache.apply()`）。
   - K 按图像实际分辨率自动缩放（`CameraProfile.get_scaled_K()`）。
   - 无真值文件，图像文件名本身作为 key（或从文件名解析真值）。

### 标准管线的数据流

```
sim/simulator.py  →  dataset_gen.py  →  detect_and_measure.py  →  eval.py  →  visualize.py
   (渲染真值图)      (批量+退化生成)         (检测+所有算法测距)        (误差统计)      (调试图)
```

### 注册表机制

- **算法注册表**：`measure.py` 中的 `METHODS` 字典。新算法定义后调用 `register("name", fn, gt="depth"|"eucl")` 即可被 `detect_and_measure.py` 和 `eval.py` 自动发现。
- **检测器注册表**：`vision/detector.py` 中的 `DETECTORS` 字典。新检测器通过 `register_detector(name, create_fn, detect_fn)` 注册后，修改 `pipeline_config.json` 的 `detection.type` 即可全局切换。

---

## 常用命令

### 一键完整管线
```bash
python run_pipeline.py                              # 生成 → 检测 → 评估 → 可视化
python run_pipeline.py --config my_config.json      # 使用自定义配置
python run_pipeline.py --no-degrade                 # 跳过退化（测理论精度上限）
python run_pipeline.py --steps gen detect           # 只跑指定步骤
```

### 分步命令
```bash
# 生成 5 张测试图（快速冒烟测试）
python -m sim.simulator
python -m sim.simulator --seed 123

# 生成完整数据集
python dataset_gen.py
python dataset_gen.py --no-degrade
python dataset_gen.py --seed 123 --output-dir data/my_set

# 单图快速测试新算法（开发调试核心）
python measure.py --image data/images/test_000.png
python measure.py --image data/images/test_003.png          # 大角度倾斜，考验算法
python measure.py --image photo.jpg --profile camera_profiles/cam_1920x1080.json

# 批量检测 + 测距
python detect_and_measure.py
python detect_and_measure.py --dataset data/dataset --output my_results.json
python detect_and_measure.py --preprocess gaussian --refine   # 覆盖预处理与角点精化
python detect_and_measure.py --demo                           # 跑数据集前先跑单图 demo

# 评估
python eval.py
python eval.py --results data/results/results.json --output reports/my_report.json

# 可视化调试
python visualize.py
python visualize.py --max-images 10

# 标定工具
python -m calib.capture --camera 1 --pattern 9x6 --width 1920 --height 1080
python -m calib.calibrate --images data/calib/*.jpg --pattern 9x6 --square 0.025 --output camera_profiles/my_cam.json
python -m calib.undistort --profile camera_profiles/cam_1920x1080.json --images "data/calib/*.jpg"

# 实时工具
python live_pose.py --camera 1 --profile camera_profiles/cam_1920x1080.json
python live_measure.py --camera 1 --profile camera_profiles/cam_1920x1080.json
python measure_on_plane.py --camera 1 --profile camera_profiles/cam_1920x1080.json

# 真实照片评估
python eval_real_distance.py --profile camera_profiles/cam_1920x1080.json
python eval_6dof.py --profile camera_profiles/cam_1920x1080.json
```

---

## 代码风格与开发约定

- **缩进**：4 个空格。
- **命名**：函数名使用小写+下划线，如 `measure_pixel_ratio`、`solve_pose_stable`。
- **语言**：注释和 docstring 使用**简体中文**。
- **禁止硬编码**：所有相机、标签、检测、退化、算法参数必须来自 `pipeline_config.json`；脚本中通过 `get_config()` 读取。
- **角点顺序**：所有 3D 对象点和 2D 投影点必须严格遵循 **TL → TR → BR → BL**（从左上角顺时针）。更改此顺序会破坏 PnP 和整个管线。
- **坐标系约定**（所有文件必须一致）：
  - 世界坐标系 {W}：原点在标签中心，X 向右，Y 向上，Z 向外（指向相机）。
  - 相机坐标系 {C}：X 向右，Y 向下，Z 向前（光轴）。
  - 图像坐标系：u 向右，v 向下（标准像素坐标）。
  - 零姿态（yaw=pitch=roll=0）：相机位于标签 Z 轴上，正对标签中心。
  - 欧拉角应用顺序：`R = R_roll @ R_pitch @ R_yaw @ R_flip`，其中 `R_flip = diag(1, -1, -1)` 负责将世界系 Y-up 转为相机系 Y-down。
- **新代码应 import `vision/` 包**，不要复制函数。`live_pose.py` 和 `live_measure.py` 已完成向 `vision/` 的迁移，`vision/` 是规范源。
- **配置缓存**：`get_config()` 全局缓存第一次加载的配置。如需强制重新加载，调用 `reload_config(path)`。
- **模块导入习惯**：根目录脚本之间允许直接 import（如 `eval.py` import `measure.py` 的 `METHODS`），但新增共享逻辑必须放进 `vision/`。

---

## 配置系统详解

`pipeline_config.json` 是唯一配置文件。关键字段：

| 配置段 | 作用 |
|--------|------|
| `camera` | 仿真内参（fx/fy/cx/cy/分辨率）。真实相机模式下被 `camera_profile` 覆盖。 |
| `tag` | 标签物理尺寸（米）、家族名（如 `DICT_APRILTAG_36h11`）、标签 ID。 |
| `detection` | 检测器类型（`aruco` 或自定义注册名）、预处理滤波（`bilateral`/`gaussian`/`median`/`none`）、角点精化开关与参数。 |
| `algorithms` | 各算法启停开关、`gt_type`（`depth` 对比 Z 轴深度 / `eucl` 对比欧几里得距离）、PnP flags、自定义 `params`。 |
| `degradation` | 5 阶段退化管线的总开关与各阶段参数范围。 |
| `simulator` | 有效性阈值（正面朝向角、最小边长、最小深度）、背景色、随机种子。 |
| `dataset` | 输出目录、`sweeps` 扫描定义（支持 `face_approach` / `horizontal` / `yaw` / `pitch` / `random`）。 |
| `camera_profile` | `null` 为仿真模式；填标定 JSON 路径则进入真实相机模式。 |
| `pipeline` | 输入/输出/调试目录路径、verbose 开关。 |

所有支持 `--config <path>` 的脚本均可切换配置文件。CLI 约定：
- `--output-dir` 用于目录输出，`--output` 用于文件输出。
- `--profile` 用于相机标定 JSON（所有脚本统一）。
- `--config` 用于自定义管线配置。

---

## 测试与验证指南

```bash
# 单元测试（9 个 sanity tests）
python -m pytest tests/ -v

# 单图快速检查（正面基线 + 倾斜考验）
python measure.py --image data/images/test_000.png
python measure.py --image data/images/test_003.png

# 完整管线验证
python detect_and_measure.py
python eval.py

# 调试图检查
python visualize.py --max-images 10
```

对于新算法：
1. 在 `measure.py` 中定义函数并 `register()`。
2. 在 `pipeline_config.json` 的 `algorithms` 中启用。
3. 先跑单图测试确认输出合理。
4. 跑完整管线，对比 clean 和 degraded 数据集上的误差。
5. 检查 `data/results/` 和 `data/debug/` 输出。

---

## 扩展开发规范

### 添加新算法

在 `measure.py` 中：

```python
def measure_my_algo(corners, K, tag_size, dist_coeffs=None):
    """
    corners: list[np.ndarray], corners[0].shape=(1,4,2)
             四角顺序 TL→TR→BR→BL（不要改）
    K: np.ndarray (3×3) — 相机内参
    tag_size: float — 标签物理边长（米）
    dist_coeffs: list|None — 畸变系数，仿真模式为 None

    Returns:
        dict 必须包含:
          "distance_m": float|None
          "rvec": list[float]|None  — 3 元素旋转向量
          "tvec": list[float]|None  — 3 元素平移向量
        额外键会写入 results.json
    """
    c = corners[0].reshape(4, 2)
    # ... 算法逻辑 ...
    return {"distance_m": Z, "rvec": None, "tvec": None}

register("my_algo", measure_my_algo, gt="depth")  # 或 gt="eucl"
```

在 `pipeline_config.json` 中：
```json
"algorithms": {
    "my_algo": {"enabled": true, "gt_type": "depth"}
}
```

如需参数：
```json
"my_algo": {"enabled": true, "gt_type": "depth", "params": {"threshold": 0.05}}
```
代码中读取：
```python
cfg = get_config()
params = cfg.algorithms.get_params("my_algo")
threshold = params.get("threshold", 0.05)
```

### 添加新检测器

通过 `vision/detector.py` 的 `DETECTORS` 注册表扩展。检测器必须返回 `(corners, ids)`：
- `corners`: `list[np.ndarray]`，每个元素 shape `(1, 4, 2)`，四角 TL→TR→BR→BL。
- `ids`: `np.ndarray (N, 1)` int32，或 `None`。

注册后修改 `pipeline_config.json` 的 `detection.type` 即可切换，无需改其他文件。

### 添加新的数据集扫描类型

1. 在 `dataset_gen.py` 中定义生成函数（参考 `gen_face_approach`）：
```python
def gen_my_sweep(tag_img, out_dir, config, **kwargs):
    # kwargs 来自 pipeline_config.json 中 sweeps 项的参数字典
    ...
    return samples  # list[str]
```

2. 在 `SWEEP_DISPATCH` 中注册：
```python
SWEEP_DISPATCH = {
    ...
    "my_sweep": gen_my_sweep,
}
```

3. 在 `pipeline_config.json` 的 `dataset.sweeps` 中添加配置项。

### 添加新的退化阶段

1. 在 `sim/noise.py` 中定义退化函数：
```python
def apply_my_noise(img, config=None, rng=None):
    # 从 config.degradation.get_params("my_noise") 读参数范围
    # rng 用于可复现随机采样
    return degraded_img
```

2. 在 `degrade()` 函数中添加调用，从 `degrade_cfg` 读取开关。

3. 在 `pipeline_config.json` 的 `degradation` 中添加配置段。

---

## 安全与数据管理注意事项

- **不要提交大型重新生成的数据集**，除非 PR 专门修改生成逻辑。`data/debug/`、`data/undistort_compare_*/`、`data/results/report_*.json`、`data/results/real_distance/*.png` 等已在 `.gitignore` 中。
- **本地实验配置**应单独存放，不要直接修改 `pipeline_config.json` 的默认值，除非有意更新默认行为。
- **标定文件选择**：
  - 1920×1080 → `camera_profiles/cam_1920x1080.json`
  - 1280×720 → `camera_profiles/cam_1920x1080.json`（`get_scaled_K()` 自动缩放）或 `camera1_1280x720.json` 系列
  - 640×480 → 当前无有效标定，需重新采集并标定
- `live_pose.py` 和 `live_measure.py` 默认先去畸变再检测（精度更高）。`--raw-detect` 可跳过去畸变，直接在原始帧检测并将畸变系数传给 PnP（更快，但角点检测精度可能下降）。
- **依赖最小化原则**：不要引入不必要的第三方库。当前只有 OpenCV + numpy 是硬依赖；`matplotlib` 仅用于 `eval_real_distance.py` 和 `eval_6dof.py` 的可选绘图（未在 `requirements.txt` 中列出，缺省时 gracefully skip）。

---

## 关键文件速查

| 文件 | 职责 |
|------|------|
| `config.py` | 全局配置单例。导出 `get_config()`、`reload_config()`，以及向后兼容的 `K`、`IMAGE_W`、`IMAGE_H`、`TAG_SIZE`、`TAG_FAMILY`。 |
| `measure.py` | **算法注册表**。内置 `pixel_ratio`、`baseline_geom_mean`（实验对照组）、`pnp`、`homography`。 |
| `detect_and_measure.py` | 核心 `process_image(image_path)` 函数，被多个评估脚本复用。 |
| `camera_profile.py` | `CameraProfile` 数据类，JSON 序列化/反序列化，支持分辨率缩放。不依赖 cv2。 |
| `sim/simulator.py` | `simulate()` 输出 PNG + JSON 真值。JSON 格式见 README/CLAUDE.md。 |
| `sim/noise.py` | `degrade()` 按 `degradation` 配置施加 5 阶段退化。 |
| `vision/pnp.py` | `solve_tag_pnp()` 标准 PnP；`solve_pose_stable()` 带 IPPE_SQUARE 候选筛选 + temporal hold + `held_count` 恢复路径；`solve_pose_homography()` DLT+Faugeras+回退；`PoseSmoother` 四元数 LERP 平滑。 |
| `vision/roi.py` | `RoiTracker`、`MultiRoiTracker`（自适应 union/per_tag 模式）、`DetectionSession`（检测器 + 实例级 tracker，消除全局状态污染）。 |
| `vision/camera.py` | `UndistortCache.apply()` 缓存 `initUndistortRectifyMap`，避免逐帧重复计算。 |
| `vision/detector.py` | `DETECTORS` 注册表、`create_detector()`→`DetectionSession`、`detect_tag()`（兼容旧 API 自动解包）。 |
| `vision/geometry.py` | `tag_object_points()`（带缓存）、`dist_coeffs_array()`、四元数运算、`rotation_to_euler_deg()`。 |
| `vision/drawing.py` | `draw_text()`、`draw_axes()` — OpenCV 叠加绘制。 |
| `calib/capture.py` | 实时棋盘格采集，含 5 项质量检查（模糊度 Laplacian 方差、覆盖范围、亮度、边缘间距、角点检测）。 |
| `calib/calibrate.py` | `cv2.calibrateCamera()` 封装，支持多种标定 flag。 |
| `calib/undistort.py` | 去畸变前后对比 + 重投影误差统计（CSV + JSON）。 |
| `eval_real_distance.py` | 真实照片距离评估，输出 `summary.csv`、`linear_fit.csv`、`linear_regression.json`。 |
| `eval_6dof.py` | 真实照片 6DOF 位姿评估，输出 JSON + 可选 matplotlib 图。 |
