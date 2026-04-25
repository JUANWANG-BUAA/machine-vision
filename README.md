# AprilTag 单目视觉仿真与测距平台

合成数据驱动的 AprilTag 测距 / 位姿估计算法开发试验台。用仿真器生成带精确真值的图像，在可控条件下评估任意算法。

---

## 目录

- [仿真原理](#仿真原理)
- [快速上手](#快速上手)
- [项目架构](#项目架构)
- [添加新算法](#添加新算法)
- [配置文件参考](#配置文件参考)
- [数据格式](#数据格式)
- [常见问题](#常见问题)

---

## 仿真原理

理解仿真器怎么工作，是理解整个项目的前提。

### 针孔相机模型

一张图像本质上是一个投影过程：3D 空间中的点通过相机光心投影到 2D 像平面。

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

数学上写成一个矩阵乘法：

```
    [u]   [fx  0  cx]     [X]
    [v] = [ 0 fy  cy]  @  [Y]
    [1]   [ 0  0   1]     [Z]
         K (内参矩阵)     相机坐标系下坐标
```

你的 `pipeline_config.json` 里配的就是 K 矩阵参数：

```json
"camera": {"fx": 1600, "fy": 1600, "cx": 960, "cy": 540}
```

这意味着仿真器模拟一台**分辨率 1920×1080、等效焦距约 1600 像素**的相机。投影时，一个在相机前方 Z 米处的 0.1m 标签，成像大小约为 `f × S / Z = 1600 × 0.1 / Z` 像素。

### 坐标系与位姿

项目用三个坐标系描述"相机怎么看标签"：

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

- 你在 `simulate(0.3, 0, 0.8, 15, 0, 0)` 里传入的是**相机在世界系中的位置和朝向**
- yaw（绕 Yw 转）= 左右转头，pitch（绕 Xw 转）= 上下点头，roll（绕 Zw 转）= 歪头
- 合成旋转：`R = R_roll @ R_pitch @ R_yaw @ R_flip`，其中 `R_flip = diag(1, -1, -1)` 负责将世界系的 Y-up 转成相机系的 Y-down

### 投影流程

```
simulate(x, y, z, yaw, pitch, roll)
  │
  ├─ 1. 构建旋转矩阵 R = euler_to_R(yaw, pitch, roll)
  ├─ 2. 标签四角 3D 坐标 (已知，固定)
  │       TL=(-S/2,  S/2, 0)  TR=( S/2,  S/2, 0)
  │       BL=(-S/2, -S/2, 0)  BR=( S/2, -S/2, 0)
  ├─ 3. 变换到相机坐标: P_cam = R @ (P_world - t)
  ├─ 4. 针孔投影: uv = K @ P_cam / Z
  ├─ 5. 用单应性矩阵将标签图案变形到投影位置
  ├─ 6. 有效性检查(朝向/出界/大小/深度)
  └─ 7. 输出 PNG + JSON 真值标注
```

第 5 步是为什么你得到的是"标签贴在背景上"的真实感图像，而不是简单的线框。

### 退化管线

干净合成图像出来后，通过 5 阶段管线模拟真实相机成像缺陷：

```
干净图像 → 镜头畸变 → 离焦模糊 → 传感器噪声 → 亮度抖动 → JPEG 压缩
(合成)     (桶形)     (高斯)       (高斯)        (Δ+α)     (质量60-95)
```

退化是每张图独立随机采参数的。但随机种子固定为 `simulator.random_seed: 42`，所以同一配置多次运行结果一致。

---

## 快速上手

### 环境

Python 3.8+，两个依赖：`opencv-python>=4.8.0`、`numpy>=1.24.0`

推荐 conda 环境：
```bash
conda create -n cv python=3.9
conda activate cv
pip install opencv-python numpy
```

### 跑通全流程

```bash
# 1. 生成 5 张测试图像 (无退化)
python simulator.py

# 2. 从配置生成完整数据集 (含退化)
python dataset_gen.py

# 3. 快速测试所有算法在单张图上的表现 (开发时用)
python measure.py --image data/images/test_003.png

# 4. 检测 + 运行所有测距算法 (处理全数据集)
python detect_and_measure.py

# 5. 评估所有算法的误差 (终端 + 报告文件)
python eval.py

# 6. (可选) 可视化检测结果
python visualize.py
```

### 典型输出

```bash
$ python measure.py --image data/dataset/face_z0.50.png

============================================================
  measure.py — 单图测试
  Image: data/dataset/face_z0.50.png
  K    : fx=1600 fy=1600 cx=960 cy=540
  Tag  : DICT_APRILTAG_36h11, size=0.100m
============================================================

  Tag ID  : 0
  GT      : 欧几=0.500m  深度=0.500m
  Corners : TL=(795,376)  TR=(1131,377)  BR=(1129,713)  BL=(795,713)
  Avg edge: 335.8px

  [                 pixel_ratio] 0.4765m  err=4.69%
  [       pixel_ratio_corrected] 0.4765m  err=4.69%
  [                         pnp] 0.4764m  err=4.72%
```

可以看到：正面标签时三种算法误差相近 (~4.7%)，误差来自退化管线对角点检测的干扰。

对比倾斜标签：

```bash
$ python measure.py --image data/images/test_003.png

  ...
  [                 pixel_ratio] 1.6406m  err=16.00%
  [       pixel_ratio_corrected] 1.6645m  err=17.70%
  [                         pnp] 1.4043m  err=0.70%
```

倾斜时像素比率法误差飙升 (~16%)，PnP 仍然准确 (0.7%)。校正版甚至比原始版更差——说明几何平均的补偿方法有局限性。

---

## 项目架构

```
                 pipeline_config.json
                          │
            ┌─────────────┼──────────────┐
            ▼             ▼              ▼
  simulator.py  dataset_gen.py    detect_and_measure.py ──► eval.py
   (渲染+真值)   (批量+退化)         (检测+测距)           (评估)
                           │              │
                           ▼              ▼
                      data/dataset/   data/results/results.json
                       100~400 样本        + reports/
```

### 文件职责

| 文件 | 做什么 |
|------|--------|
| `pipeline_config.json` | **唯一配置文件**。所有参数在此修改 |
| `config.py` | 从 JSON 加载配置，提供类型安全的 Python 接口 |
| `simulator.py` | 核心仿真器。输入位姿 → 输出 PNG + JSON 真值 |
| `image_noise.py` | 相机退化管线。5 阶段模拟真实成像缺陷 |
| `dataset_gen.py` | 批量生成数据集。从配置读扫描参数，调 simulator + degrade |
| `detect_and_measure.py` | AprilTag 检测 + 调用所有注册算法 |
| `measure.py` | **算法注册表**。添加新算法只需在此文件中定义 + 注册 |
| `eval.py` | 评估。自动发现所有算法，对比真值，输出报告 |
| `visualize.py` | 可视化。在图上标注角点、坐标轴、误差 |

---

## 添加新算法

添加一个算法的标准流程，以"只取 3 个角点测距"为例：

### 第一步：定义算法函数

在 `measure.py` 中写：

```python
def measure_three_corners(corners, K, tag_size):
    """只用前3个角点估算距离"""
    c = corners[0].reshape(4, 2)
    # 只用 TL, TR, BR 三点
    w = np.linalg.norm(c[0] - c[1])   # 上边
    h = np.linalg.norm(c[1] - c[2])   # 右边
    w_avg = (w + h) / 2
    if w_avg < 1e-6:
        return {"distance_m": None, "rvec": None, "tvec": None}
    f = (K[0, 0] + K[1, 1]) / 2
    Z = float(f * tag_size / w_avg)
    return {"distance_m": Z, "rvec": None, "tvec": None}
```

### 第二步：注册

在文件底部（已有 `register()` 调用的地方）添加：

```python
register("three_corners", measure_three_corners, gt="depth")
```

`gt="depth"` 告诉评估器对比 Z 轴深度真值。如果算法返回欧几里得距离，用 `gt="eucl"`。

### 第三步：在配置中启用

在 `pipeline_config.json` 的 `algorithms` 里添加：

```json
"three_corners": {"enabled": true, "gt_type": "depth"}
```

### 第四步：快速测试

```bash
python measure.py --image data/images/test_000.png
```

输出中会多出 `three_corners` 的结果。

### 第五步：运行全量评估

```bash
python detect_and_measure.py && python eval.py
```

`eval.py` 自动发现 `distance_three_corners` 字段并给出统计报告。

### 算法接口规范

```python
def measure_xxx(corners, K, tag_size):
    """
    Args:
        corners: list[np.ndarray] — OpenCV 检测器原始输出
                 corners[0].shape = (1, 4, 2)
        K: np.ndarray (3×3) — 相机内参矩阵
        tag_size: float — 标签物理边长 (米)
    Returns:
        dict 必须包含:
        - "distance_m": float | None  — 估计的距离
        - "rvec": list[float] | None  — 旋转向量 (可选)
        - "tvec": list[float] | None  — 平移向量 (可选)
        可附加任意额外键，会写入 results.json。
    """
```

### 算法参数

算法可以声明可调参数，在 `pipeline_config.json` 中修改而不改代码：

```json
"three_corners": {
    "enabled": true,
    "gt_type": "depth",
    "params": {"use_corners": 3, "fallback_ratio": 0.5}
}
```

在算法函数中读取：

```python
cfg = get_config()
params = cfg.algorithms.get_params("three_corners")
use_n = params.get("use_corners", 3)
```

---

## 配置文件参考

| 配置段 | 控制内容 |
|--------|---------|
| `camera` | 内参 fx, fy, cx, cy，图像分辨率 |
| `tag` | 标签物理尺寸，AprilTag 家族，ID |
| `detection` | 预处理方法，角点精化开关/参数 |
| `algorithms` | 每项算法的启用/关闭、GT 类型、参数 |
| `degradation` | 每级退化的启用开关 + 随机参数范围 |
| `simulator` | 有效性阈值、背景色、随机种子 |
| `dataset` | 输出目录、扫描定义 |
| `pipeline` | 输入/输出/调试目录 |

全部参数都从 `pipeline_config.json` 读取。改配置 = 改参数，不需要动 Python 代码。

---

## 数据格式

### 真值标注 JSON（每图一个）

```json
{
  "pose_world": {
    "position_m": {"x": 0.3, "y": 0.1, "z": 0.8},
    "orientation_deg": {"yaw": 15, "pitch": -5, "roll": 0},
    "distance_euclidean_m": 0.860,
    "distance_depth_m": 0.832
  },
  "rotation_cam": {"rvec": [0.05, -0.12, 0.03]},
  "projection": {"corners_2d": [[542,404],[821,402],[822,685],[543,684]], "avg_edge_px": 283.5},
  "validity": {"depth": true, "in_frame": true, "front_facing": true, ...},
  "valid": true
}
```

- `distance_euclidean_m`：直线距离 `sqrt(x² + y² + z²)`
- `distance_depth_m`：Z 轴深度，即光轴方向的分量
- `corners_2d`：四角点像素坐标，TL→TR→BR→BL 顺序

### 结果 JSON

```json
{
  "face_z0.50": {
    "detected": true,
    "corners": [[787,369],[1124,369],[1124,708],[786,707]],
    "distance_pixel_ratio": 0.4734,
    "distance_pnp": 0.4733
  }
}
```

每张图的每个算法生成一个 `distance_{算法名}` 键。

---

## 常见问题

**Q: 像素比率法为什么对比 Z 深度而不是欧几里得距离？**

`Z = f × S / w_avg` 测量的是光轴方向的深度分量，不是斜距。有倾角时两者不等，如果用错 GT 会引入系统性偏差。

**Q: 怎么关掉退化、测算法理论精度？**

改 `pipeline_config.json`，将顶层 `degradation.enabled` 设为 `false`，然后重新生成数据集。得到的合成图像没有任何噪声，可以验证算法本身的数学正确性。

**Q: 怎么改相机参数或标签尺寸？**

`pipeline_config.json` 的 `camera` 和 `tag` 段。改完后重新生成数据集。

**Q: 评估报告的 Scale Band 是什么意思？**

按标签在图像中的像素边长（`avg_edge_px`）分组，反映不同距离下的精度：
- **Band1** 300-1000px：近距，角点检测精确
- **Band2** 100-300px：中距，典型工作距离
- **Band3** 40-100px：远距，退化明显
- **Band4/5** <40px：接近检测极限

**Q: 怎么用命令行传参覆盖配置文件？**

```bash
python dataset_gen.py --no-degrade                              # 关掉所有退化
python detect_and_measure.py --preprocess gaussian              # 切换预处理方式
python detect_and_measure.py --refine                           # 开启角点精化
python eval.py --output reports/my_test.json                    # 指定报告输出路径
```
