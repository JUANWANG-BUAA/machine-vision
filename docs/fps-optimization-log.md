# 树莓派 FPS 优化实录

**设备**: 树莓派4 (ARM Cortex-A72)  
**分辨率**: 1920×1080  
**起点**: 4.7 FPS → **终点**: 30 FPS（6.4× 提升）

## 总览

| 序号 | 优化项 | 改动 | FPS 变化 | 关键原理 |
|------|--------|------|----------|----------|
| 0 | 基线 | — | 4.7 | bilateral + 全图 remap + 全帧 ArUco + ITERATIVE |
| 1 | 关双边滤波 | `pipeline_config.json` 改一行 | 4.7 → 12 | ArUco 内部有自适应阈值，无需外部降噪 |
| 2 | ROI 裁剪检测 | `vision/detector.py` +50行 | 12 → 15 | 500×500 子图，搜索面积缩小 13× |
| 3 | 跳过去畸变 remap | CLI `--raw-detect` | 15 → 30 | dist_coeffs 直接传 PnP，跳过全帧重采样 |
| 4 | PnP 换闭式解 | `vision/pnp.py` +57行 | 30 → 30 | 检测已成瓶颈，PnP 从 2ms→0.3ms 无可见收益 |

## 各优化详解

### 1. 关双边滤波（`preprocess: "none"`）

双边滤波是 O(W·H·k²) 的非线性操作，在 1080p 上耗时 60–100ms。

AprilTag ArUco 检测器内部流程：自适应阈值 → 轮廓提取 → 四边形拟合 → 汉明解码。第一步自适应阈值本身对轻度噪声鲁棒，外部预滤波是冗余的。

```json
// pipeline_config.json
"detection": { "preprocess": "none" }
```

### 2. ROI 裁剪检测

利用上一帧标签中心位置，只裁 500×500 子图送入检测器。搜索像素从 1920×1080 ≈ 2M 降到 500×500 = 250K，缩小 8×，检测耗时 ~80ms → ~15ms。

首帧全帧搜索，后续帧 ROI 搜索。ROI 跟丢时自动回退全帧重捕获。

```json
// pipeline_config.json
"detection": { "roi": { "enabled": true, "size": 500 } }
```

实现位置：`vision/detector.py` 的 `_detect_aruco()`，模块级 `_roi_state` 追踪上一帧标签中心。所有下游脚本（`live_measure.py`、`snap_measure.py`、`live_pose.py`）零改动。

### 3. 去畸变优化（`--raw-detect`）

默认模式：`cv2.remap()` 对 1080p 整图重采样 → 搬运 ~8MB 像素 → 检测 → PnP(无畸变)。

raw-detect 模式：在原始畸变帧上检测 → 畸变系数传入 PnP → 数学等价，精度不变。

```bash
python live_measure.py --headless --raw-detect ...
```

### 4. PnP 闭式解（单应分解）

用 DLT + Faugeras 分解替代迭代 PnP。原理：4 个共面点 → DLT 求单应矩阵 H → 解析分解得 R, t。纯矩阵乘法 + 两次微型 SVD。

| 方法 | RPi4 耗时 |
|------|----------|
| ITERATIVE | 5–15 ms |
| IPPE_SQUARE | 1–3 ms |
| HOMOGRAPHY (手写) | < 0.5 ms |

```json
// pipeline_config.json
"algorithms": { "pnp": { "flags": "HOMOGRAPHY" } }
```

实现位置：`vision/pnp.py` 的 `solve_pose_homography()`。已注册为 `measure.py` 算法 `homography`，`live_measure.py` 通过 `solve_pose_stable()` 自动调用。

## 瓶颈分析（30 FPS 时）

每帧 ~33ms 的构成：

| 阶段 | 耗时 | 占比 |
|------|------|------|
| MJPEG 解码 | ~8 ms | 24% |
| ROI ArUco 检测 | ~15 ms | 45% |
| 单应分解 | <0.5 ms | <2% |
| 其他（读帧/拷贝） | ~10 ms | 30% |

检测是剩余瓶颈。再往上走只有两条路：

1. **LK 光流跟踪** — 中间帧只跟踪 4 个角点（<1ms），每 3-5 帧回 ArUco 兜底。理论可达 50+ FPS，但增加状态机复杂度。
2. **降分辨率** — 640×480 可直接省去解码和检测的主要成本，但会损失精度。

## 使用建议

日常采集，一行命令：

```bash
python live_measure.py --headless --camera 0 --raw-detect \
  --profile camera_profiles/cam_1920x1080.json --collect 0.50 \
  2>/dev/null
```

所有性能参数集中在 `pipeline_config.json`，无须改源码。
