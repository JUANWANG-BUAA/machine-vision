# AprilTag 单目视觉仿真与测距系统

合成数据驱动的 AprilTag 测距 / 6DOF 位姿估计算法开发试验台。用仿真器生成带精确真值的图像，在可控条件下评估任意算法；也支持真实相机标定后的测距评估。

PnP 测距在真实照片上可达 R²=0.9999、回归校正后 RMSE 1–2mm。树莓派4 1080p 实测 30 FPS（优化后）。

---

## 目录

- [仿真原理](#仿真原理)
- [项目文件地图](#项目文件地图)
- [配置文件详解](#配置文件详解)
- [脚本详解](#脚本详解)
- [工作流](#工作流)
- [二次开发](#二次开发)
- [数据格式](#数据格式)
- [常见问题](#常见问题)

---

## 仿真原理

理解仿真器怎么工作是理解整个项目的前提。

### 针孔相机模型

一张图像本质是一个投影过程：3D 空间中的点通过相机光心投影到 2D 像平面。

```
                    P=(X, Y, Z)
                       │
                       │
     ┌─────image───────│──────────┐
     │                 │          │
     │     p=(u,v)─────│──────────│── 像平面
     │    ╲            │          │
     │     ╲           │          │
     │      ●──────────┴──────────│── 光心 O
     │      焦距 f                │
     └────────────────────────────┘
```

数学上是一个矩阵乘法：

```
    [u]   [fx  0  cx]     [X]
    [v] = [ 0 fy  cy]  @  [Y]
    [1]   [ 0  0   1]     [Z]
         K (内参矩阵)     相机坐标系下坐标
```

`pipeline_config.json` 中 `camera.fx`、`camera.fy` 设定了等效焦距（像素单位）。例如 fx=1600，则一个在相机前方 Z 米处的 0.1m 标签，成像大小约为 `f × S / Z = 1600 × 0.1 / Z` 像素。

### 坐标系与位姿

项目中统一使用三套坐标系来描述"相机怎么看标签"：

```
世界坐标系 {W}        相机坐标系 {C}        图像坐标系
  Y↑                    Y↓                   v↓
  │     Z (指向相机)     │     Z (光轴向前)    │
  │   ╱                  │   ╱                │
  │ ╱                    │ ╱                  │
  └────────→X           └────────→X          └────────→u
  原点=标签中心          原点=相机光心         原点=左上角
```

**位姿** = 位置 (x, y, z) + 姿态 (yaw, pitch, roll)：

- 参数描述的是**相机在世界坐标系中的位置和朝向**
- yaw（绕 Y_W 转）= 水平左右转头
- pitch（绕 X_W 转）= 上下俯仰
- roll（绕 Z_W 转）= 绕光轴歪头
- 合成旋转：`R = R_roll @ R_pitch @ R_yaw @ R_flip`，其中 `R_flip = diag(1, -1, -1)` 负责将世界系的 Y 轴朝上转为相机系的 Y 轴朝下

**零姿态 (yaw=pitch=roll=0)**：相机在标签正前方，光轴穿过标签中心，标签正面朝向相机。

### 投影流程

`simulate(x, y, z, yaw, pitch, roll)` 执行以下步骤：

```
1. 构建旋转矩阵 R = euler_to_R(yaw, pitch, roll)
2. 定义标签四角 3D 坐标（TL, TR, BR, BL，绕 Z=0 平面，圆心在原点）
3. 变换到相机坐标: P_cam = R @ (P_world - t)
4. 针孔投影: uv = K @ P_cam / Z
5. 有效性检查（朝向、出界、边长、深度）
6. 用单应性矩阵将标签图案变形到投影位置 → 产生逼真的透视效果
7. 输出 PNG 图像 + JSON 真值标注
```

第 6 步做的是真实感渲染：把标签纹理贴到正确的位置和透视形状上，而不只是画线框。

### 退化管线

干净合成图像出来后，通过 **5 阶段管线**模拟真实相机成像缺陷。管线严格按成像物理顺序排列：

```
干净图像 → 镜头畸变 → 离焦模糊 → 传感器噪声 → 亮度抖动 → JPEG 压缩
(合成)     (桶形)     (高斯)       (高斯)        (Δ+α)     (质量60-95)
```

| 阶段 | 实现 | 说明 |
|------|------|------|
| 镜头畸变 `lens_distortion` | 对干净图像取反 k1/k2 系数做 `cv2.undistort` | k1<0 产生桶形畸变，\|k1\| 越大越明显 |
| 离焦模糊 `defocus_blur` | 随机核大小的高斯模糊，kernel∈[0,4] | 模拟镜头对焦不准 |
| 传感器噪声 `sensor_noise` | 加性高斯噪声，σ∈[0,8] | 近似读噪声 + 散粒噪声 |
| 亮度抖动 `brightness_jitter` | 对比度 α∈[0.9,1.1] + 亮度偏移 Δ∈[-20,20] | 模拟曝光变化和自动增益 |
| JPEG 压缩 `jpeg_compression` | 以随机质量 q∈[60,95] 编码再解码 | 模拟相机内部有损编码 |

退化是**每张图独立随机采参数**的，但随机种子固定（`simulator.random_seed`），同一配置多次运行结果一致。

---

## 项目文件地图

### 根目录 Python 文件（每个文件都要说清楚）

| 文件 | 用途 | 运行方式 |
|------|------|---------|
| `pipeline_config.json` | **唯一配置文件**。所有参数在此修改：相机内参、标签尺寸、检测方法、退化管线、数据集扫描范围、算法开关等。不碰这个文件就不会改变任何行为。 | 被 `config.py` 读取 |
| `config.py` | 配置管理模块。提供 `Config` 类（类型安全的配置访问）、`get_config()`（全局缓存单例）、`reload_config()`（强制重新加载）。`get_config()` 被几乎所有脚本调用，第一次调用后缓存在内存中。同时导出 `K`、`IMAGE_W`、`IMAGE_H`、`TAG_SIZE`、`TAG_FAMILY` 等旧式全局变量以保持向后兼容。 | `from config import get_config` |
| `camera_profile.py` | `CameraProfile` 数据类。存储标定后的相机内参（K 矩阵 3×3）、畸变系数列表 `dist_coeffs`、标定时的图像分辨率、重投影误差。关键方法 `get_scaled_K(w, h)`：将原始标定分辨率的内参按比例缩放到任意目标分辨率。JSON 格式的 `save()` / `load()`，不依赖 cv2。**这就是标定文件和所有脚本之间的桥梁**。 | `from camera_profile import CameraProfile` |
| `measure.py` | **算法注册表**。定义 `METHODS` 字典、`register(name, fn, gt)` 函数。内置 4 个算法：`pixel_ratio`（Z = f×S/w_avg）、`pixel_ratio_corrected`（几何平均补偿）、`pnp`（solvePnP，支持 IPPE_SQUARE / HOMOGRAPHY）、`homography`（DLT + Faugeras 单应分解，手写纯 NumPy）。当 `__main__` 时是单图测试工具：加载一张图 → 检测 AprilTag → 运行所有注册算法 → 打印结果对比 GT。`--profile` 参数可加载真实相机标定。 | `python measure.py --image <图>` |
| `dataset_gen.py` | 数据集生成器。从 `pipeline_config.json` 的 `dataset.sweeps` 读取扫描参数，循环调用 `sim.simulator.simulate()` 渲染 → `sim.noise.degrade()` 退化 → 保存 PNG + JSON。支持 `--no-degrade`、`--seed`、`--output-dir` 覆盖配置。输出 `sample_list.json`（所有样本名列表）。 | `python dataset_gen.py` |
| `detect_and_measure.py` | 批量检测 + 测距。核心函数 `process_image(image_path)` 被 `eval_real_distance.py`、`eval_6dof.py`、`visualize.py` 复用。双模式：仿真模式从 `sample_list.json` 读样本列表；真实相机模式扫描目录中所有图片文件。CLI 支持 `--demo`（跑数据集前先单图测试）、`--preprocess`、`--refine` 覆盖配置。内部先检查 `camera_profile`：有则加载标定去畸变后检测，无则直接用配置内嵌 K。 | `python detect_and_measure.py` |
| `eval.py` | 仿真数据评估。读取 `results.json` + 数据集 GT JSON → 逐算法计算 mean/max/RMSE 相对误差 → 终端打印 + 自动保存报告 JSON。还做 Scale Band 分层（按标签像素大小分组）和 6DOF 位姿误差评估（旋转角度误差 + 欧拉角分量误差）。报告自动命名 `report_TIMESTAMP.json`。 | `python eval.py` |
| `visualize.py` | 调试可视化。取检测结果，在原图上叠加角点标注、边长数值、PnP 坐标轴（RGB=X/Y/Z）、GT 信息。输出到 `data/debug/` 目录。**当某张图测不准时就看这个**。 | `python visualize.py` |
| `live_pose.py` | 实时 6DOF 位姿预览。打开摄像头 → 检测 AprilTag → IPPE_SQUARE PnP 解算 → 四元数 SLERP 平滑 + temporal hold 抗跳变 → 叠加 3D 坐标轴和位姿信息。默认 1080p，默认使用 `cam_1920x1080.json` 标定文件。按键：`s` 保存帧，`q` 退出。 | `python live_pose.py --camera 1 --profile <标定文件>` |
| `live_measure.py` | 实时 PnP 测距。**双模式**：(1) GUI 模式 — `cv2.imshow` 实时画面 + 叠加文字，`s` 保存帧 / `q` 退出。(2) **Headless 模式** (`--headless`) — 纯终端输出，stdin 单字符命令（数字+回车设距离 / `s` 保存 / `q` 退出），适合树莓派无屏幕/SSH 场景。`--collect 0.50` 进入数据集采集模式，保存文件自动按 `dXXX_NNN.jpg` 命名。自动加载回归校正、ROI 检测、`--raw-detect` 跳过去畸变。 | `python live_measure.py --headless --camera 0 --raw-detect --collect 0.50` |
| `measure_on_plane.py` | 交互式共面测量。检测到 AprilTag 后，用鼠标在画面点击两个点 → 反投影到标签平面（Z=0）→ 计算 3D 欧几里得距离。用于测量标签平面上的任意两点实际距离。 | `python measure_on_plane.py --camera 1 --profile <标定文件>` |
| `eval_real_distance.py` | 真实照片距离评估。从文件名解析真值距离（`d050_001.jpg` = 0.50m），或用 `--labels CSV` 文件指定。运行 `process_image()` → 逐距离档位统计误差 → 对各方法做线性回归（y = slope·x + intercept）→ 输出 `summary.csv`、`linear_fit.csv`、`linear_regression.json`。`--profile` **必需**。 | `python eval_real_distance.py --profile <标定文件>` |
| `eval_6dof.py` | 真实照片 6DOF 位姿评估。对正面朝向照片做 PnP 位姿估计，计算平移向量分量 (tx, ty, tz) 和欧拉角，与"正面朝向"的理论值比较，做线性回归。输出 CSV 到 `data/results/real_distance/`。`--profile` **必需**。 | `python eval_6dof.py --profile <标定文件>` |
| `snap_measure.py` | **一键拍照测距**。打开摄像头 → 预热 N 帧 → 拍一张 → 检测 → PnP 测距 → 终端输出距离/tvec/rvec。`--save shot.jpg` 同时保存照片。适合快速验证标定和算法精度。 | `python snap_measure.py --camera 0 --raw-detect` |
| `multi_tag_pose.py` | **多 Tag 6DOF 位姿终测**。Headless 实时显示所有检测到的 AprilTag 的完整 6DOF：距离、tvec (x,y,z)、欧拉角 (roll/pitch/yaw)、重投影误差。多 tag 时自动降级为全帧搜索。 | `python multi_tag_pose.py --camera 0 --raw-detect` |
| `_writer.py` | 微型工具：从 stdin 读取全部内容写入指定文件。等价于 `cat > file`，但跨平台。用法：`python -c "..." \| python _writer.py output.txt`。 | 不直接使用 |

### Python 包

#### `sim/` — 仿真引擎

| 文件 | 用途 |
|------|------|
| `sim/__init__.py` | 包声明。docstring: `"Simulation pipeline: tag rendering, camera degradation, dataset generation."` |
| `sim/simulator.py` | 核心仿真器。`simulate(x, y, z, yaw, pitch, roll)` 输入 6DOF 位姿 → 输出 PNG 图像 + JSON 真值。内部：`euler_to_R()` 构建旋转矩阵 → `project_corners()` 针孔投影 → `check_valid()` 有效性验证 → `render_tag()` 单应变换渲染。`make_tag_image()` 生成 AprilTag 纹理。当 `__main__` 时生成 5 张硬编码测试图到 `data/images/`。 |
| `sim/noise.py` | 5 阶段退化管线。`degrade(img, K, config)` 是入口函数，按序调用：`apply_lens_distortion()` → `apply_defocus_blur()` → `apply_sensor_noise()` → `apply_brightness_jitter()` → `apply_jpeg_compression()`。每阶段从 `config.degradation` 读取参数范围并随机采样。如果 `degradation.enabled` 为 false 则直接返回原图。 |

#### `calib/` — 相机标定工具

| 文件 | 用途 |
|------|------|
| `calib/__init__.py` | 包声明。docstring: `"Camera calibration: checkerboard capture, calibration, undistortion comparison."` |
| `calib/calibrate.py` | 棋盘格标定。`--images` glob 读取棋盘格照片 → `cv2.calibrateCamera()` → 输出 `CameraProfile` JSON。支持 `--pattern`（内角点数）、`--square`（方格物理尺寸 m）、`--output`。支持多种标定 flag：自由长宽比、零切向畸变、有理模型等。 |
| `calib/capture.py` | 交互式棋盘格采集。实时显示摄像头画面 → 自动检测棋盘格角点 → 4 项质量检查（模糊度 Laplacian 方差、覆盖范围、亮度、棋盘格到边缘距离）→ 全部通过自动保存。也支持手动 `s` 保存。采集过程中覆盖在画面上的文字全部是英文（避免中文乱码）。输出到 `data/calib/`。 |
| `calib/undistort.py` | 去畸变对比。输入标定文件和图片 glob → 每张图生成并排对比图（原始 vs 去畸变）+ 角点偏移矢量图 → 计算去畸变前后重投影误差 → 输出 `metrics.csv`（每图数据）+ `summary.json`（汇总统计）。用于验证标定质量。 |

#### `vision/` — 共享视觉算法库

这是从各个脚本中提取出来的公共模块，避免代码重复。所有新代码应该 import 这个包而不是复制函数。

| 文件 | 主要导出 | 说明 |
|------|---------|------|
| `vision/__init__.py` | — | 包声明。docstring: `"Shared helpers for the AprilTag monocular vision scripts."` |
| `vision/detector.py` | `register_detector(name, create_fn, detect_fn)` | 注册新检测器到 `DETECTORS` 注册表。所有检测器必须返回 `(corners, ids)`，格式与 ArUco 输出一致。 |
| | `create_detector(config)` | 根据 `config.detection.type` 创建并返回检测器实例。支持 `"aruco"`（OpenCV）和 `"apriltag"`（AprilRobotics 纯 C 实现）。 |
| | `detect_tag(image, detector, config)` | 预处理 → 灰度转换 → 调用已注册检测器。内部集成 **ROI 追踪**：检测成功后追踪标签中心，下一帧只裁 500×500 子图搜索（detection.roi.enabled）。ROI 失败自动回退全帧。 |
| | `preprocess_image(image, method)` | 图像预处理滤波。`"bilateral"`（保边去噪，RPi4 不推荐）、`"gaussian"`（快速模糊）、`"median"`（去椒盐）、`"none"`（不滤波，**RPi4 推荐**）。 |
| `vision/geometry.py` | `tag_object_points(tag_size)` | 返回标签四角 3D 坐标（TL→TR→BR→BL），带缓存。 |
| | `dist_coeffs_array(dist_coeffs)` | 将 `None` 或列表标准化为 numpy array（或 `None`），方便传给 OpenCV。 |
| | `quat_normalize(q)` | 四元数归一化。范数 < 1e-12 时返回单位四元数。 |
| | `quat_align(q, reference)` | 如果 q 和 reference 点积为负则翻转 q（保证走短弧）。 |
| | `quat_angle_deg(q1, q2)` | 两个四元数之间的旋转角度（度）。 |
| | `quat_lerp(q_prev, q_new, alpha)` | 四元数线性插值（先 align 再 lerp 再 normalize）。 |
| `vision/pnp.py` | `PNP_FLAGS` | 字符串 → OpenCV PnP flag 常量字典。额外支持 `"HOMOGRAPHY"` 标志，走手写单应分解路径。 |
| | `solve_tag_pnp(corners, K, tag_size, dist_coeffs, flags)` | 标准 PnP 求解，返回项目标准格式 dict。 |
| | `solve_pose_homography(corners, K, tag_size, dist_coeffs)` | **DLT + Faugeras 单应分解**。针对平面正方形 AprilTag 的闭式解（4 点 → 单应 H → 解析提取 R,t）。RPi4 耗时 < 0.5ms，比 IPPE_SQUARE 快 2–6×。纯 NumPy，零 OpenCV PnP 调用。 |
| | `solve_pose_stable(corners, K, tag_size, dist_coeffs, previous_pose, flag, max_rot_jump, max_trans_jump)` | 统一位姿求解入口。`flag="HOMOGRAPHY"` → 手写分解；`flag="IPPE_SQUARE"` → OpenCV IPPE + 候选筛选 + temporal hold；其他 → 回退 ITERATIVE。 |
| | `compute_reprojection_error(corners, rvec, tvec, K, tag_size, dist_coeffs)` | 计算重投影误差（像素）。 |
| | `rvec_to_quat(rvec)` / `quat_to_rvec(q)` / `quat_to_euler_deg(q)` | 旋转向量 ↔ 四元数 ↔ 欧拉角的完整转换链。 |
| `vision/camera.py` | `open_camera(index, width, height)` | 打开摄像头。先尝试 `cv2.CAP_DSHOW`（Windows DirectShow），失败则回退默认后端。 |
| | `UndistortCache` | 去畸变缓存类。`apply(frame, raw_K, dist_coeffs)` → 去畸变图像 + 新 K。内部缓存 `initUndistortRectifyMap` 结果，分辨率/参数不变时直接 `remap`，避免重复计算。 |
| `vision/drawing.py` | `draw_text(img, lines, ok)` | 在图像左上角叠加多行文字。绿色=正常，蓝色=异常。 |
| | `draw_axes(img, rvec, tvec, K, dist_coeffs, tag_size)` | 在检测到的标签上绘制 RGB 3D 坐标轴（X=红, Y=绿, Z=蓝）。轴长为标签尺寸的 60%。 |

> **注意**：`live_pose.py` 在 `vision/` 包创建前就已存在，因此它内部有大量函数的本地副本（`detect_tag`、`solve_pose_stable`、`PoseSmoother`、`draw_text`、`draw_axes`、`rvec_to_quat`、`quat_to_euler_deg`、`quat_to_rvec`、`quat_normalize`、`quat_align`、`quat_angle_deg`、`quat_lerp`、`get_tag_object_points`、`reprojection_error`、`open_camera`）。这些与 `vision/` 中的版本功能相同。**`vision/` 是规范源**，新代码应从 `vision/` import。`live_measure.py` 已经完成了向 `vision/` 的迁移。

### 数据目录

#### `data/images/` — 仿真器输出（5 张测试图）

`python -m sim.simulator` 生成。每张图配一个同名 JSON 真值文件。

| 文件 | 位姿 | 用途 |
|------|------|------|
| `test_000.png` + `.json` | 正面 z=1.0m, yaw/pitch/roll=0 | 正面标签基线 |
| `test_001.png` + `.json` | x=0.3, z=1.2m, yaw=15° | 小偏移+偏航 |
| `test_002.png` + `.json` | y=0.2, z=0.8m, pitch=-10°, roll=5° | 俯仰+滚转 |
| `test_003.png` + `.json` | x=1.0, z=1.0m, yaw=-45° | 大角度偏航（考验算法） |
| `test_004.png` + `.json` | x=1.0, z=1.0m, yaw=-45°, pitch=15° | 复合姿态（最难的正面测试） |

#### `data/dataset/` — 数据集（`dataset_gen.py` 生成）

根据 `pipeline_config.json` 中 `dataset.sweeps` 定义生成。每个样本两个文件：`<name>.png` + `<name>.json`。根目录有 `sample_list.json`（所有样本名的 JSON 数组）。

文件命名规则编码了采样参数：
- `face_z0.50` — 正面接近，Z=0.50m
- `sweep_x0.30_z0.7` — 水平偏移，X=0.30m, Z=0.7m
- `yaw15_z0.7` — 偏航 15°, Z=0.7m
- `pitch-10_z0.7` — 俯仰 -10°, Z=0.7m
- `rand_0042` — 第 42 个随机样本

#### `data/results/` — 检测与评估结果

| 文件/子目录 | 来源 | 内容 |
|-----------|------|------|
| `results.json` | `detect_and_measure.py` | 每样本的检测结果 + 所有算法的距离/位姿输出 |
| `report_YYYYMMDD_HHMMSS.json` | `eval.py` | 评估报告（总览统计 + 逐算法误差 + Scale Band + 6DOF） |
| `real_distance/` | `eval_real_distance.py` | `summary.csv`（逐距离误差）、`linear_fit.csv`（各方法线性拟合）、`linear_regression.json`（PnP 回归系数） |
| `real_distance_1280_tmp/` | `eval_real_distance.py` | 1280 分辨率下的临时结果 |
| `real_distance_tmp/` | `eval_real_distance.py` | 临时结果 |

#### `data/debug/` — 可视化调试输出

`visualize.py` 生成。每张数据集的图对应一张标注后的 PNG，叠加了角点、边长、PnP 坐标轴、GT 信息。`intermediates.json` 是中间量汇总。

#### `data/calib/` — 棋盘格标定照片

`calib/capture.py` 采集。编号 `calib_000.jpg` ~ `calib_059.jpg`。其中 000–029 是早期 640×480 分辨率采集，030–059 是 1920×1080 分辨率采集。

#### `data/undistort_compare/` — 去畸变对比

`calib/undistort.py` 生成。每个输入照片产生两张输出：
- `<name>_compare.jpg`：原始 vs 去畸变并排对比
- `<name>_corner_shift.jpg`：角点偏移矢量图（显示畸变矫正前后角点位置变化）
- `metrics.csv`：每张图的去畸变前后重投影误差
- `summary.json`：汇总统计

#### `data/real/` — live_pose 保存帧

`live_pose.py` 按 `s` 键保存的帧，命名 `tag_live_000.jpg`, `tag_live_001.jpg`... 分辨率取决于摄像头设置。

#### `data/real_distance/` — 真实距离评估照片

用于 `eval_real_distance.py` 评估。文件名编码真值距离：`d050_001.jpg` = 0.50m 第 1 张，`d120_003.jpg` = 1.20m 第 3 张。当前数据覆盖 0.30m–1.50m，每个距离 3 张。

#### `data/real_measure/` — live_measure 保存帧

`live_measure.py` 按 `s` 键保存的帧，命名 `measure_000_raw0.500m.jpg`（包含当时的测量距离）。

### `camera_profiles/` — 相机标定文件

每个 JSON 文件是一个 `CameraProfile` 实例的序列化。内部结构：`name`、`image_width`、`image_height`、`K`（3×3 矩阵）、`dist_coeffs`（畸变系数列表）、`reprojection_error_px`（标定重投影误差）、`calibration_target`（标定目标参数）。

| 文件 | 分辨率 | 说明 |
|------|--------|------|
| `cam_1920x1080.json` | 1920×1080 | **当前默认标定文件**。所有实时工具（`live_pose.py`、`live_measure.py`、`measure_on_plane.py`）的 `--profile` 默认值。 |
| `calib_000.json` | 640×480 | 早期标定（自由长宽比）。用于 `calib.undistort` 对比旧标定图片集。 |
| `calib_000_free_aspect.json` | 640×480 | 与 `calib_000` 同一组照片，但标定时启用了自由长宽比 flag。 |
| `calib_test_free_tangent.json` | 1920×1080 | 测试标定：自由长宽比 + 零切向畸变约束（CALIB_ZERO_TANGENT_DIST）。 |
| `calib_test_rational.json` | 1920×1080 | 测试标定：有理模型（CALIB_RATIONAL_MODEL，k3 + k4, k5, k6）。 |
| `camera1_1280x720.json` | 1280×720 | 1280×720 分辨率下摄像头 1 的标定。 |
| `camera1_1280x720_filtered.json` | 1280×720 | 同上，但标定前对照片做了质量过滤（剔除模糊/低质量帧）。 |
| `camera1_1280x720_filtered_fixed_aspect_zero_tangent.json` | 1280×720 | 过滤后 + 固定长宽比（fx=fy）+ 零切向畸变。 |
| `camera1_1280x720_filtered_zero_tangent.json` | 1280×720 | 过滤后 + 零切向畸变。 |
| `camera1_1280x720_refined.json` | 1280×720 | 过滤后的标定，用重投影误差优化了角点。 |
| `camera1_1280x720_refined_rational.json` | 1280×720 | 过滤后 + 角点优化 + 有理模型。 |

**如何选择标定文件**：
- 如果摄像头跑 1920×1080 → 用 `cam_1920x1080.json`
- 如果摄像头跑 1280×720 → 用 `camera1_1280x720.json` 或 `camera1_1280x720_filtered.json`
- 如果摄像头跑 640×480 → 需要重新标定（当前 640×480 标定是旧摄像头）
- `CameraProfile.get_scaled_K()` 会自动按实际分辨率缩放，所以用 1920×1080 标定的相机在 1280×720 下也能工作（但精度可能略降）

---

## 配置文件详解

`pipeline_config.json` 是**唯一配置文件**。每个配置段的每个字段说明如下。

### `camera` — 相机内参

```json
"camera": {
    "fx": 1600.0,          // 等效焦距 X（像素）。决定投影缩放比例
    "fy": 1600.0,          // 等效焦距 Y（像素）。通常与 fx 相同（方形像素）
    "cx": 960.0,           // 主点（光心）X 坐标（像素），通常 = image_width/2
    "cy": 540.0,           // 主点 Y 坐标，通常 = image_height/2
    "image_width": 1920,   // 仿真图像宽度（像素）
    "image_height": 1080   // 仿真图像高度（像素）
}
```

**只在仿真模式下使用**（`camera_profile` 为 `null` 时）。真实相机模式会从标定文件加载 K，此段忽略。

### `tag` — 标签参数

```json
"tag": {
    "size": 0.1,                        // 标签物理边长（米）。决定了 3D 角点坐标
    "family": "DICT_APRILTAG_36h11",    // AprilTag 家族名，必须是 OpenCV 支持的 ArUco 字典名
    "tag_id": 0                         // 仿真时使用的标签 ID。真实照片中检测到的 ID 可能不同
}
```

支持的 `family` 值（定义在 `config.py` 的 `TagConfig.TAG_FAMILIES` 中）：`DICT_APRILTAG_16h5`、`DICT_APRILTAG_25h9`、`DICT_APRILTAG_36h10`、`DICT_APRILTAG_36h11`、`DICT_ARUCO_ORIGINAL`、`DICT_4X4_50` ~ `DICT_4X4_1000`、`DICT_5X5_50` ~ `DICT_5X5_1000`、`DICT_6X6_50` ~ `DICT_6X6_1000`、`DICT_7X7_50` ~ `DICT_7X7_1000`。

### `detection` — 检测参数

```json
"detection": {
    "type": "aruco",                 // 检测器类型。可选 "aruco" / "apriltag"（纯C，更快）
    "preprocess": "none",            // 预处理滤波。RPi4 推荐 "none"（ArUco 自适应阈值本身抗噪）
    "roi": {
        "enabled": true,             // 是否启用 ROI 追踪（大幅提帧率）
        "size": 500                  // ROI 窗口边长（像素）。500=500×500 子图
    },
    "refine_corners": false,         // 是否用重投影迭代优化角点
    "max_refine_iterations": 3,      // 角点优化最大迭代次数
    "refine_threshold": 0.5          // 收敛阈值（像素）。均值重投影误差 < 此值则停止
}
```

**type 选项**：
- `"aruco"`：默认，基于 OpenCV ArUco 检测器
- `"apriltag"`：基于 AprilRobotics 纯 C 库（`pip install apriltag`），角点顺序自动转换
- 自定义检测器名（见[添加新检测器](#添加新检测器)）

**roi 选项**（RPi4 核心优化）：
- `enabled`：开启后，首帧全帧搜索，后续帧只裁 `size×size` 窗口。跟丢自动回退全帧。
- `size`：窗口大小。500 适合 0.1m 标签 @ 0.3–1.5m 范围。标签移动快可调大到 600–700。

**preprocess 选项**：
- `"bilateral"`：双边滤波（保边去噪，1080p 耗时 ~60ms，RPi4 不要用）
- `"gaussian"`：高斯滤波，更快但会模糊角点边缘
- `"median"`：中值滤波，去椒盐噪声，但对平滑噪声效果不如 bilateral
- `"none"`：**不滤波（RPi4 / 树莓派推荐）**。ArUco 内部自适应阈值已有抗噪能力
- `"none"`：不滤波，在干净合成图上可能效果最好

**refine_corners 工作方式**：先用 PnP 求出位姿 → 重投影 3D 角点到图像 → 取检测角点和投影角点的加权平均（α=0.5）作为新角点 → 迭代直到收敛。可以提升大角度下的角点精度，但增加计算量。

### `algorithms` — 算法开关与参数

```json
"algorithms": {
    "pixel_ratio": {
        "enabled": true,       // 是否在 detect_and_measure.py 中运行
        "gt_type": "depth"     // 评估时对比的真值类型
    },
    "pixel_ratio_corrected": {
        "enabled": true,
        "gt_type": "depth"
    },
    "pnp": {
        "enabled": true,
        "gt_type": "eucl",
        "flags": "ITERATIVE"   // PnP 求解方法（仅 PnP 类算法）
    }
}
```

- **enabled**：`true`/`false`，控制是否在批量和评估中运行。`measure.py --image` 单图测试会运行所有已注册算法，不受此开关影响
- **gt_type**：
  - `"depth"`：算法测量的是 Z 轴深度，评估时对比 `distance_depth_m`。像素比率法属于此类
  - `"eucl"`：算法测量的是直线距离（欧几里得距离），对比 `distance_euclidean_m`。PnP 属于此类
- **flags**（PnP 特有）：`"ITERATIVE"`（通用鲁棒）、`"P3P"` / `"AP3P"`（3 点求解，对噪声敏感）、`"IPPE"` / `"IPPE_SQUARE"`（正方形平面专用，返回多候选）、`"SQPNP"`（鲁棒迭代）
- **params**（可选）：算法自定义参数字典，见[算法参数](#算法参数)

内置算法原理：

| 算法 | 公式 | GT 类型 | 适用场景 |
|------|------|---------|---------|
| `pixel_ratio` | Z = f × S / w_avg | depth | 正面标签。f=(fx+fy)/2, w_avg=四条边均值 |
| `pixel_ratio_corrected` | Z = f × S / √(h_edges × v_edges) | depth | 倾斜标签。对上下边和左右边分别取均值再做几何平均 |
| `pnp` | cv2.solvePnP → ‖tvec‖ | eucl | 任意姿态。完整恢复 6DOF 后取平移向量模长 |

### `degradation` — 退化管线

```json
"degradation": {
    "enabled": true,              // 总开关。false 则所有退化阶段跳过，输出干净的合成图

    "lens_distortion": {
        "enabled": true,
        "k1_range": [-0.15, -0.05],   // k1 径向畸变系数范围。负值 = 桶形畸变
        "k2_range": [0.01, 0.06],     // k2 径向畸变系数范围。正值 = 枕形畸变
        "p1_range": [-0.005, 0.005],  // p1 切向畸变（镜头装配偏心）
        "p2_range": [-0.005, 0.005]   // p2 切向畸变
    },

    "defocus_blur": {
        "enabled": true,
        "kernel_range": [0, 4]        // 高斯核半宽。0=无模糊，4=9×9 核明显模糊
    },

    "sensor_noise": {
        "enabled": true,
        "sigma_range": [0, 8]         // 噪声标准差（灰度值）。0=无噪声，8=明显颗粒
    },

    "brightness_jitter": {
        "enabled": true,
        "delta_range": [-20, 20],     // 亮度偏移。正=变亮，负=变暗
        "contrast_range": [0.9, 1.1]  // 对比度因子。<1=发灰，>1=增强对比
    },

    "jpeg_compression": {
        "enabled": true,
        "quality_range": [60, 95]     // JPEG 质量。100=无损，60=明显块效应
    }
}
```

每个阶段的 `enabled` 可独立控制。参数从范围中均匀随机采样，每张图不同。退化是通过 `dataset_gen.py` 调用 `sim/noise.py` 的 `degrade()` 实现的，仿真器本身只输出干净图像。

### `simulator` — 仿真器参数

```json
"simulator": {
    "validity": {
        "front_facing_threshold_deg": 70,   // 标签正面朝向阈值（度）
        "min_edge_px": 20,                  // 最小边长（像素）
        "min_depth": 0.01                   // 最小深度（米）
    },
    "background_color": [128, 128, 128],    // 背景色（B, G, R）。[128,128,128]=中灰
    "random_seed": 42                       // 随机种子，固定后可复现所有退化结果
}
```

**有效性检查**（`sim/simulator.py` 的 `check_valid()`）：只有当以下条件**全部满足**时，才输出图像和 JSON：
1. 标签法向量与相机光轴夹角 < `front_facing_threshold_deg`（正面朝向）
2. 四个角点全部在图像边界内
3. 四边中最短边 ≥ `min_edge_px`（标签不能太小/太远）
4. 标签深度 > `min_depth`（不能贴到镜头上）

不满足的样本被丢弃，不进入数据集。

### `dataset` — 数据集生成参数

```json
"dataset": {
    "output_dir": "data/dataset",     // 输出目录

    "sweeps": [                       // 扫描列表，可包含多个不同类型的扫描
        {
            "type": "face_approach",  // 正面接近：固定 (0,0)，Z 从 0.15 到 2.0，步长 0.05
            "z_range": [0.15, 2.0],
            "z_step": 0.05
        },
        {
            "type": "horizontal",     // 水平偏移：固定 Z=0.7，X 从 -1.2 到 1.2
            "x_range": [-1.2, 1.2],
            "x_step": 0.05,
            "z": 0.7
        },
        {
            "type": "yaw",            // 偏航扫描：固定 Z=0.7，yaw 从 -70° 到 70°
            "yaw_range": [-70, 70],
            "yaw_step": 2,
            "z": 0.7
        },
        {
            "type": "pitch",          // 俯仰扫描：固定 Z=0.7，pitch 从 -45° 到 45°
            "pitch_range": [-45, 45],
            "pitch_step": 2,
            "z": 0.7
        },
        {
            "type": "random",         // 随机 6DOF 采样：3000 个样本
            "n": 3000,
            "seed": 42,
            "x": [-0.8, 0.8],
            "y": [-0.5, 0.5],
            "z": [0.15, 2.0],
            "yaw": [-70, 70],
            "pitch": [-45, 45],
            "roll": [-15, 15]
        }
    ]
}
```

5 种扫描类型由 `dataset_gen.py` 的 `SWEEP_DISPATCH` 字典分发：
- `face_approach` → `gen_face_approach()`
- `horizontal` → `gen_horizontal_sweep()`
- `yaw` → `gen_yaw_sweep()`
- `pitch` → `gen_pitch_sweep()`
- `random` → `gen_random()`

每种类型的参数直接作为 kwargs 传给对应的生成函数。可自由增删扫描项。

### `camera_profile` — 真实相机标定文件

```json
"camera_profile": null
```

- `null`：仿真模式。使用 `camera` 段的内嵌内参，从 `sample_list.json` 读取样本，加载 GT JSON
- `"camera_profiles/cam_1920x1080.json"`：真实相机模式。从指定文件加载 K + 畸变系数，处理前自动去畸变，不加载 GT（真实照片没有仿真真值）

在真实相机模式下，`detect_and_measure.py` 的 `process_image()` 会：
1. 加载 `CameraProfile`
2. 对图像去畸变（`UndistortCache.apply()`）
3. 用缩放后的 K（`CameraProfile.get_scaled_K()`）进行后续计算

### `pipeline` — 管线路径

```json
"pipeline": {
    "input_dir": "data/dataset",      // detect_and_measure 默认输入目录
    "output_dir": "data/results",     // detect_and_measure 和 eval 默认输出目录
    "debug_dir": "data/debug",        // visualize 默认输出目录
    "verbose": true                   // 是否打印详细日志
}
```

这些路径都可被各脚本的 CLI 参数覆盖（`--dataset`、`--output` 等）。

---

## 脚本详解

### 核心管线脚本

#### `python -m sim.simulator` — 仿真器

**作用**：生成 5 张硬编码的测试图像到 `data/images/`。用于快速验证代码能否跑通。

```bash
python -m sim.simulator                    # 默认 seed=42
python -m sim.simulator --seed 123         # 覆盖随机种子
```

内部 5 个测试用例：
1. `test_000`：正面 z=1.0m，零姿态 — 基线
2. `test_001`：x=0.3, z=1.2m, yaw=15° — 小偏移
3. `test_002`：y=0.2, z=0.8m, pitch=-10°, roll=5° — 俯仰+滚转
4. `test_003`：x=1.0, z=1.0m, yaw=-45° — 大角度偏航
5. `test_004`：x=1.0, z=1.0m, yaw=-45°, pitch=15° — 复合姿态

#### `python measure.py` — 单图算法测试

**作用**：加载一张图 → 检测 AprilTag → 运行所有注册算法 → 打印结果。是开发新算法时的核心调试工具。

```bash
python measure.py --image data/images/test_000.png                         # 仿真图片
python measure.py --image data/images/test_003.png                         # 倾斜标签（考验算法）
python measure.py --image photo.jpg --profile cam_1920x1080.json   # 真实照片
```

输出示例：
```
============================================================
  measure.py — 单图测试
  Image: data/images/test_003.png
  K    : fx=1600 fy=1600 cx=960 cy=540
  Tag  : DICT_APRILTAG_36h11, size=0.100m
============================================================
  Tag ID  : 0
  GT      : 欧几=1.414m  深度=1.000m
  Corners : TL=(542,404)  TR=(821,402)  BR=(822,685)  BL=(543,684)
  Avg edge: 283.5px

  [                 pixel_ratio] 1.6406m  err=16.00%
  [       pixel_ratio_corrected] 1.6645m  err=17.70%
  [                         pnp] 1.4043m  err=0.70%
```

倾斜时像素比率法误差飙升（~16–18%），PnP 仍然准确（~0.7%）。

`--profile` 模式下：
- 加载标定文件获取 K + 畸变系数
- 不加载 GT JSON（真实照片无仿真真值）
- K 会按图像实际分辨率缩放

#### `python dataset_gen.py` — 数据集生成器

**作用**：批量生成仿真数据集。从 `pipeline_config.json` 的 `dataset.sweeps` 读取扫描定义 → 循环调用 `simulate()` → `degrade()` → 保存。

```bash
python dataset_gen.py                           # 默认配置，含退化
python dataset_gen.py --config my_config.json   # 自定义配置
python dataset_gen.py --no-degrade              # 关闭所有退化（测算法理论精度上限）
python dataset_gen.py --seed 123                # 覆盖随机种子
python dataset_gen.py --output-dir data/my_set  # 自定义输出目录
```

输出：`data/dataset/` 下每个样本一个 PNG + 一个 JSON + 一个 `sample_list.json`。

#### `python detect_and_measure.py` — 批量检测+测距

**作用**：处理整个数据集，对每张图做 AprilTag 检测 + 运行所有注册算法 → `results.json`。

```bash
python detect_and_measure.py                                    # 默认配置
python detect_and_measure.py --dataset data/dataset             # 指定输入
python detect_and_measure.py --output my_results.json           # 指定输出
python detect_and_measure.py --preprocess gaussian --refine     # 覆盖预处理和角点精化
python detect_and_measure.py --demo                             # 跑数据集前先跑 test_000.png demo
python detect_and_measure.py --dataset path/to/photos/          # 真实相机模式（需在配置中设 camera_profile）
```

两种运行模式根据 `config.camera_profile` 自动切换：
- **仿真模式**（`null`）：从 `sample_list.json` 读样本列表
- **真实相机模式**（有路径）：扫描目录中所有 `*.png`/`*.jpg`/`*.jpeg`/`*.bmp`/`*.tiff`

#### `python eval.py` — 评估

**作用**：对比 `results.json` 与数据集 GT JSON → 逐算法误差统计 → 终端打印 + 自动保存报告。

```bash
python eval.py                                                    # 默认路径
python eval.py --results data/results/results.json                # 指定结果文件
python eval.py --dataset data/dataset                             # 指定数据集
python eval.py --output reports/my_report.json                    # 指定报告路径
```

输出内容：
1. **总览**：总样本数、检测成功/失败数、成功率
2. **逐算法统计**：Mean/Max/RMSE 相对误差、最差样本
3. **Scale Band 分层**：按标签像素大小分 4 组（Band1: 300–1000px, Band2: 100–300px, Band3: 40–100px, Band4/5: <40px）统计误差
4. **6DOF 位姿误差**（仅 PnP 类算法）：旋转角度误差、欧拉角分量误差
5. 自动保存为 `data/results/report_YYYYMMDD_HHMMSS.json`

#### `python visualize.py` — 可视化

**作用**：在图像上标注检测中间量，用于调试为什么某张图测不准。

```bash
python visualize.py
python visualize.py --max-images 10          # 只处理前 10 张
python visualize.py --dataset data/dataset
python visualize.py --output-dir data/debug
```

### 实时工具

#### `python live_pose.py` — 实时 6DOF 位姿预览

打开摄像头 → 检测 AprilTag → PnP 位姿解算 → 叠加 3D 坐标轴和位姿文本。默认使用 `camera_profiles/cam_1920x1080.json`。

```bash
python live_pose.py --camera 1
python live_pose.py --camera 1 --profile calib.json
python live_pose.py --camera 1 --raw-detect --pnp-flag IPPE_SQUARE
python live_pose.py --camera 1 --smooth-alpha 0.3
python live_pose.py --camera 1 --max-rot-jump 35 --max-trans-jump 0.15
```

参数：
- `--camera`：摄像头索引（0 或 1）
- `--profile`：标定文件，默认 `cam_1920x1080.json`
- `--pnp-flag`：默认 `IPPE_SQUARE`
- `--raw-detect`：在原始畸变图像上检测，dist_coeffs 传给 PnP（默认先去畸变再检测）
- `--smooth-alpha`：平滑因子 0–1，1=不平滑，默认 0.25
- `--max-rot-jump`：旋转跳变阈值（度），默认 35°
- `--max-trans-jump`：平移跳变阈值（米），默认 0.15m
- `--width` / `--height`：分辨率，默认 1920×1080

抗跳变系统（`live_pose.py` 特有）：
1. **PoseSmoother**：四元数 SLERP 指数平滑 + 平移向量线性平滑
2. **Temporal hold**：IPPE_SQUARE 返回最多 4 个候选，逐个检查旋转/平移跳变是否超阈值，超过则 hold 上一帧

#### `python live_measure.py` — 实时测距

打开摄像头 → 去畸变 → 检测 → PnP 求距离 → 可选回归校正。默认自动加载 `data/results/real_distance/linear_regression.json` 做校正。

```bash
python live_measure.py --camera 1
python live_measure.py --camera 1 --regression none              # 不用校正
python live_measure.py --camera 1 --raw-detect                   # 原始畸变检测
python live_measure.py --camera 1 --regression my_coefs.json     # 指定回归文件
```

回归校正：`corrected = (measured - intercept) / slope`。与 `live_pose.py` 不同，此脚本没有抗跳变系统（使用基本的 `solve_tag_pnp`）。

#### `python measure_on_plane.py` — 共面测量

交互式工具：检测到 AprilTag 后，鼠标点击画面上两个点 → 反投影到标签平面 → 计算 3D 距离。

```bash
python measure_on_plane.py --camera 1 --profile cam_1920x1080.json
```

工作流程：PnP 求出标签平面位姿 → 两个 2D 点击点与光心连线 → 与标签平面（Z=0）求交点 → 两个 3D 交点的欧几里得距离。

### 真实照片评估

#### `python eval_real_distance.py` — 真实距离评估 + 回归

拍照 → 文件名编码真值（`d050_001.jpg` = 0.50m）→ 运行此脚本得到误差和回归系数。

```bash
python eval_real_distance.py --profile camera_profiles/cam_1920x1080.json
python eval_real_distance.py --images "data/real_distance/*.jpg" --profile cam_1920x1080.json
python eval_real_distance.py --images "photos/*.jpg" --profile cam.json --labels labels.csv
```

`--labels CSV` 格式（当文件名不含距离时使用）：
```csv
filename,distance_m
photo_001.jpg,0.50
photo_002.jpg,0.50
photo_003.jpg,0.60
```

输出：
- `data/results/real_distance/summary.csv`：每个距离档位的 mean/std/rmse
- `data/results/real_distance/linear_fit.csv`：各方法的 slope, intercept, R²
- `data/results/real_distance/linear_regression.json`：PnP 回归系数，供 `live_measure.py` 加载

#### `python eval_6dof.py` — 真实 6DOF 位姿评估

对正面朝向照片做 PnP 位姿估计，统计平移分量和欧拉角的分布。

```bash
python eval_6dof.py --profile camera_profiles/cam_1920x1080.json
python eval_6dof.py --images "data/real_distance/*.jpg" --profile cam_1920x1080.json
```

输出 CSV + 线性回归图到 `data/results/real_distance/`。

### 标定工具

#### `python -m calib.capture` — 采集棋盘格

```bash
python -m calib.capture --camera 1 --pattern 9x6              # 9×6 内角点棋盘格
python -m calib.capture --camera 1 --width 1920 --height 1080  # 指定分辨率
```

实时画面叠加信息（英文）：帧计数、保存计数、当前帧质量指标（blur score, coverage %, brightness, corner count）。自动保存触发条件：模糊度 Laplacian 方差 ≥ 阈值、棋盘格覆盖画面 ≥ 阈值、亮度在合理范围、棋盘格到画面边缘有足够间距。

#### `python -m calib.calibrate` — 标定

```bash
python -m calib.calibrate --images data/calib/*.jpg --pattern 9x6 --square 0.025 --output camera_profiles/my_cam.json
```

参数：
- `--images`：棋盘格照片 glob
- `--pattern`：内角点数（如 9×6）
- `--square`：方格物理边长（米）
- `--output`：输出的 CameraProfile JSON 路径

#### `python -m calib.undistort` — 去畸变对比

```bash
python -m calib.undistort --profile camera_profiles/cam_1920x1080.json --images "data/calib/*.jpg"
```

每张输入图输出两张：`<name>_compare.jpg`（原始 vs 去畸变并排）、`<name>_corner_shift.jpg`（角点偏移矢量）。

---

## 工作流

### 1. 开发新算法 → 仿真评估

```bash
# Step 1: 在 measure.py 中写算法 + register()
# Step 2: 单图快速测试
python measure.py --image data/images/test_000.png    # 正面
python measure.py --image data/images/test_003.png    # 倾斜（区分算法质量）

# Step 3: 确认后跑全量
python dataset_gen.py                    # 生成含退化的完整数据集
python detect_and_measure.py             # 批量检测 → results.json
python eval.py                           # 评估 → 终端 + 报告
```

### 2. 真实照片评估 → 回归系数

```bash
# 照片放在 data/real_distance/，文件名如 d050_001.jpg

python eval_real_distance.py --profile camera_profiles/cam_1920x1080.json

# 输出回归系数 → live_measure.py 可用
```

### 3. 实时测距

```bash
# 自动加载回归系数
python live_measure.py --camera 1 --profile camera_profiles/cam_1920x1080.json

# 无校正
python live_measure.py --camera 1 --profile cam_1920x1080.json --regression none
```

---

## 树莓派 Headless 部署与 FPS 优化

树莓派 4 无屏幕/SSH 场景下，推荐配置和操作流程。

### 一键启动

```bash
# 纯测距
python live_measure.py --headless --camera 0 --raw-detect --profile camera_profiles/cam_1920x1080.json

# 数据集采集
python live_measure.py --headless --camera 0 --raw-detect --collect 0.50 --save-dir data/real_distance

# 一键拍照
python snap_measure.py --camera 0 --raw-detect --profile camera_profiles/cam_1920x1080.json
```

Headless 模式命令（直接键入，无需回车确认）：

| 按键 | 作用 |
|------|------|
| `s` / 回车 | 保存当前帧 |
| 数字 `.` + 回车 | 更新标签真值距离 |
| `q` | 退出 |

### FPS 优化实录

起点 4.7 FPS（bilateral + 全图 remap + 全帧 ArUco + ITERATIVE PnP）→ 终点 30 FPS（6.4× 提升），全部通过 `pipeline_config.json` 配置，不用改源码。

| 序号 | 优化项 | 配置 | 效果 |
|------|--------|------|------|
| 1 | 关双边滤波 | `detection.preprocess = "none"` | 4.7 → 12 FPS |
| 2 | ROI 裁剪检测 | `detection.roi.enabled = true, size = 500` | 12 → 15 FPS |
| 3 | 跳过去畸变 remap | CLI `--raw-detect` | 15 → 30 FPS |
| 4 | PnP 换 IPPE_SQUARE | `algorithms.pnp.flags = "IPPE_SQUARE"` | 精度不变，PnP 从 10ms → 2ms |
| 5 | 手写单应分解 | `algorithms.pnp.flags = "HOMOGRAPHY"` | PnP < 0.5ms（瓶颈已在检测） |
| 6 | 换 apriltag 检测器 | `detection.type = "apriltag"` | 纯 C 实现（实测未超 ArUco） |

详细原理见 `docs/fps-optimization-log.md`。

### 多 Tag 6DOF

```bash
python multi_tag_pose.py --camera 0 --raw-detect --profile camera_profiles/cam_1920x1080.json
```

终端实时显示每个 Tag 的距离、tvec (x,y,z)、欧拉角 (roll/pitch/yaw)、重投影误差。多 tag 时自动禁用 ROI。

---

## 二次开发

### 添加新算法

**在 `measure.py` 中定义并注册**：

```python
def measure_my_method(corners, K, tag_size, dist_coeffs=None):
    """
    Args:
        corners: list[np.ndarray] — 检测器输出，corners[0].shape=(1,4,2)
                 四角顺序 TL→TR→BR→BL（千万不要改顺序）
        K: np.ndarray (3×3) — 相机内参
        tag_size: float — 标签物理边长（米）
        dist_coeffs: list|None — 畸变系数，仿真模式为 None

    Returns:
        dict 必须包含:
          "distance_m": float|None
          "rvec": list[float]|None  — 3 元素旋转向量
          "tvec": list[float]|None  — 3 元素平移向量
        额外键（如 "edge_lens", "avg_edge_px" 等）会写入 results.json
    """
    c = corners[0].reshape(4, 2)
    # ... 你的算法逻辑 ...
    return {"distance_m": Z, "rvec": None, "tvec": None}

register("my_method", measure_my_method, gt="depth")  # gt="depth" 或 "eucl"
```

**在 `pipeline_config.json` 中启用**：

```json
"algorithms": {
    "my_method": {"enabled": true, "gt_type": "depth"}
}
```

**验证**：

```bash
python measure.py --image data/images/test_000.png
python dataset_gen.py && python detect_and_measure.py && python eval.py
```

无需修改其他任何文件 — `detect_and_measure.py` 和 `eval.py` 通过 `METHODS` 字典自动发现。

### 添加新检测器

检测器通过 `vision/detector.py` 的 `DETECTORS` 注册表扩展，与 `measure.py` 的算法注册模式完全一致。所有检测器必须输出相同格式的 `(corners, ids)`：

- `corners`: `list[np.ndarray]`，每个元素 shape `(1, 4, 2)` — 四角 TL→TR→BR→BL 像素坐标
- `ids`: `np.ndarray (N, 1)` int32，或 `None`

**示例：注册 SIFT 检测器**

```python
# sift_detector.py — 放在项目根目录或 import 即可
import cv2
import numpy as np
from vision.detector import register_detector


def _create_sift(config):
    """创建 SIFT 特征检测器（返回值无实际用途，detect 函数内自行创建）"""
    return cv2.SIFT_create(nfeatures=1000)


def _detect_sift(image, detector, config):
    """
    用 SIFT 特征点 + 暴力匹配检测 AprilTag。
    注意：这不是通用检测器，只是一个演示注册模式的示例。
    实际使用 AprilTag 还是推荐 ArUco。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=1000)

    # 加载 AprilTag 模板并提取特征
    tag_img = cv2.imread("tag_template.png", cv2.IMREAD_GRAYSCALE)
    if tag_img is None:
        return [], None
    kp1, des1 = sift.detectAndCompute(tag_img, None)
    kp2, des2 = sift.detectAndCompute(gray, None)
    if des1 is None or des2 is None or len(kp2) < 4:
        return [], None

    # BF 匹配 + Lowe's ratio test
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.7 * n.distance]

    if len(good) < 4:
        return [], None

    # 从匹配点中提取角点
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        return [], None

    h, w = tag_img.shape
    corners_src = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    corners_dst = cv2.perspectiveTransform(corners_src, H)

    return [corners_dst.astype(np.float32)], np.array([[0]], dtype=np.int32)


register_detector("sift", _create_sift, _detect_sift)
```

**在 `pipeline_config.json` 中切换检测器**：

```json
"detection": {
    "type": "sift",
    ...
}
```

**验证**：

```bash
# 导入注册
python -c "import sift_detector; from vision.detector import DETECTORS; print(list(DETECTORS.keys()))"

# 单图测试
python measure.py --image data/images/test_000.png

# 批量管线
python detect_and_measure.py && python eval.py
```

`detect_and_measure.py` 和所有 live 工具通过 `create_detector()` / `detect_tag()` 统一调用，切换检测器后无需改其他文件。

### 算法参数

在 `pipeline_config.json` 中声明：

```json
"my_method": {
    "enabled": true,
    "gt_type": "depth",
    "params": {"threshold": 0.05, "max_iter": 10}
}
```

算法中读取：

```python
cfg = get_config()
params = cfg.algorithms.get_params("my_method")
threshold = params.get("threshold", 0.05)
```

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

## 数据格式

### 仿真真值 JSON（每图一个）

```json
{
  "pose_world": {
    "position_m": {"x": 0.0, "y": 0.0, "z": 0.5},
    "orientation_deg": {"yaw": 0, "pitch": 0, "roll": 0},
    "distance_euclidean_m": 0.5,
    "distance_depth_m": 0.5
  },
  "rotation_cam": {"rvec": [0.0, 0.0, 0.0]},
  "projection": {
    "corners_2d": [[795, 376], [1131, 377], [1129, 713], [795, 713]],
    "avg_edge_px": 335.8
  },
  "validity": {
    "depth": true,
    "in_frame": true,
    "min_edge_px": 335.8,
    "avg_edge_px": 335.8,
    "scale_ok": true,
    "front_facing": true
  },
  "valid": true
}
```

- `distance_euclidean_m` = √(x²+y²+z²)，用于 `gt="eucl"` 算法
- `distance_depth_m` = Z 分量，用于 `gt="depth"` 算法
- `corners_2d` 顺序：TL → TR → BR → BL
- `rotation_cam.rvec`：世界→相机的 Rodrigues 旋转向量

### 检测结果 JSON（`results.json`）

```json
{
  "face_z0.50": {
    "detected": true,
    "tag_id": 0,
    "corners": [[787,369],[1124,369],[1124,708],[786,707]],
    "distance_pixel_ratio": 0.4734,
    "distance_pixel_ratio_corrected": 0.4782,
    "distance_pnp": 0.4733,
    "rvec_pnp": [0.001, 0.002, 0.000],
    "tvec_pnp": [0.001, 0.002, 0.473]
  }
}
```

键名规则：`distance_<算法名>`、`rvec_<算法名>`、`tvec_<算法名>`。`eval.py` 通过前缀自动发现。

### 评估报告 JSON（`report_*.json`）

```json
{
  "summary": {"total_samples": 200, "detected": 195, "detection_rate_pct": 97.5},
  "algorithms": {
    "pnp": {"gt_type": "eucl", "mean_err_pct": 1.87, "max_err_pct": 12.3, "rmse_pct": 2.94}
  },
  "scale_bands": {
    "Band1 (300-1000px)": {"n": 50, "pixel_ratio": 2.1, "pnp": 0.9}
  },
  "pose_6dof": {
    "pnp": {"mean_angle_error_deg": 1.5, "euler_errors": {"yaw_mean": 1.2, "pitch_mean": 0.8, "roll_mean": 0.5}}
  }
}
```

---

## 常见问题

**Q: 像素比率法为什么对比 Z 轴深度而不是欧几里得距离？**

`Z = f × S / w_avg` 测量的是光轴方向的分量，不是斜距。如果标签不在正前方，两者不等。PnP 返回的是 `‖tvec‖`（欧几里得距离），所以注册时用 `gt="eucl"`。

**Q: 怎么关闭退化，测试算法理论精度？**

```bash
python dataset_gen.py --no-degrade
```

或在配置中将 `degradation.enabled` 设为 `false`。

**Q: 怎么单独关闭某个退化阶段？**

将对应阶段的 `enabled` 设为 `false`，例如只关 JPEG：`"jpeg_compression": {"enabled": false, ...}`。

**Q: 怎么快速测试大角度下的算法表现？**

```bash
python measure.py --image data/images/test_003.png   # yaw=-45°
python measure.py --image data/images/test_004.png   # yaw=-45°, pitch=15°
```

**Q: 为什么我的算法返回 None？**

检查：角点 reshape 是否正确（`corners[0].reshape(4,2)`）、是否有除以零、PnP 是否有解。在算法中用 `if w_avg < 1e-6: return {"distance_m": None, ...}` 做保护。

**Q: 标定文件怎么选？**

- 1080p 摄像头 → `camera_profiles/cam_1920x1080.json`（默认）
- 720p 摄像头 → `camera_profiles/camera1_1280x720.json`
- 其他分辨率 → 用 `calib.calibrate` 重新标定
- `get_scaled_K()` 会自动按实际分辨率缩放，不同分辨率的标定也可混用

**Q: 命令行参数和配置文件谁优先？**

配置文件是默认值，CLI 参数覆盖。例如 `--no-degrade` → `degradation.enabled = false`，`--preprocess gaussian` → `detection.preprocess = "gaussian"`。
