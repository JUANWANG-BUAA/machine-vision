# 开源化重构设计：结构精简、pipeline 优化、绘制统一

日期：2026-08-02。基于 6 个并行代码审查代理的报告（覆盖 release/、vision/、runner/、experiment/+sim/、calib/+tools/+examples/+tests/、跨模块对照）。

## 核心问题（审查结论）

1. **分层倒置**：`vision/` 反向依赖 `experiment.config` 全局单例（`vision/detector.py:14`、`vision/measure.py:21`），导致 `release/detector.py` 被迫整套复制检测代码（`preprocess_image` 逐字重复）。
2. **巨型函数**：`release/estimator.py:process_frame` 约 230 行、6 类职责、3 条返回路径各自重复装配 metadata/camera；`experiment/evaluate.py:evaluate` 约 320 行，统计算两遍。
3. **绘制碎片化**：描边文字模式 5 份拷贝；tag 绘制 3 套（release/vision/examples）；坐标轴两套画法；`draw_result` 无信息面板、无分辨率自适应，demo 脚本比 SDK 画得好。
4. **配置加载重复**：「读 JSON + merge_dict + from_dict」4 份拷贝（runner/common、runner/roi_debug、examples、tests），根因是 `release.config.load_config` 不支持 overrides。
5. **死代码**：`quat_to_euler_deg`、`refine_subpix` 死参数、`estimate_frame` 无调用方、experiment/config legacy 导出与 `reload_config`、`_translation_component_errors`、`gt_type` 双真值来源等。
6. **experiment/dataset.py 五个 sweep 函数逐行雷同**；pipeline 三层 subprocess 套娃。
7. **calib/ 三份 pattern 解析、三份角点查找、`open_camera` 双份**；类型标注违反自声明的 Python 3.8+。
8. **examples/run_*.py 四份重复启动器**，且演示内部 runner API 而非对外 release SDK。
9. **测试仅 4 例**，且 `test_runner_workflows` 依赖不入库的 `data/real_distance/`，全新 clone 必挂；无 CI。

## 设计决策

### 分层与依赖方向（修复后严格单向）

```
run.py → runner/ → release/ → vision/
examples/ → release/（SDK 示例）+ runner/（素材生成）
experiment/ → vision/    sim/ → vision/
calib/ → vision/         tools/ → vision/
```

`vision/` 不再 import 任何上层包。检测/PnP/几何/绘制原语全部显式参数化。

### vision/ 新契约（wave 1 落地，wave 2 全部依赖此契约）

- `vision/detector.py`：
  - `TAG_FAMILIES`（动态 getattr 构建）、`resolve_family(name_or_const)`
  - `create_aruco_detector(family, corner_refine=True)` — 唯一 ArUco 构造入口
  - `detect_tags(image, detector, preprocess="none")` — 唯一检测入口
  - `preprocess_image(image, method)` — 保留（release 改为从这里导入）
  - 注册表保留但简化（单一 `_resolve` 校验），注册项改为显式参数风格，删除 `get_config` 依赖、`refine_subpix` 死参数、隐式重建分支
- `vision/measure.py`：删 `_configured_pnp`（"pnp" 直接注册 `measure_pnp`，flags 显式传）、删 95 行 `__main__` CLI、`register` 校验 `gt in ("eucl","depth")`、删 `edge_lens/avg_edge_px` 死字段
- `vision/pnp.py`：删 `quat_to_euler_deg`；候选元组改 NamedTuple；非法 PnP flag 抛错；失败路径统一带 `error` 键
- `vision/geometry.py`：新增 `euler_to_R(yaw,pitch,roll)`（含 R_flip 约定，自 sim 迁入）、`rotation_to_euler_deg(R)`（自 experiment/evaluate 迁入）、`ray_plane_intersection(uv,K,rvec,tvec)`（自 tools 迁入）
- `vision/drawing.py`：新增 `COLORS` 调色板、`put_text_outlined()`（收敛 5 份描边文字）、`info_panel()`（半透明信息面板，自 examples 下沉）；`draw_axes` 改用 `cv2.drawFrameAxes`；统一原地绘制返回图像
- `vision/camera.py`：`open_camera` 后端按平台选择（CAP_DSHOW 仅 Windows）

### release/（wave 2）

- 新文件 `release/roi.py`：`RoiTracker` 收编动态 ROI 状态机（normalize/expand/miss/fallback/full_scan）
- `estimator.py`：`process_frame` 拆为 prepare → ROI 决策 → detect → 逐 tag PnP → 校正 → 选择 → 装配；`_build_camera_info()`/`_build_metadata()` 三条返回路径共用；metadata 键集合三条路径一致
- `release/detector.py`：收缩为「VisionConfig → vision.detector」的薄适配（不再重复 preprocess/构造逻辑）
- `config.py`：`load_config(path=None, overrides=None)`（深合并内置，`merge_dict` 移入）；`TAG_FAMILIES` 改为引用 vision；加载时校验 `schema_version`
- `schemas.py`：`PoseResult` 增加 `effective_distance_m`/`effective_depth_m` 属性（`is not None` 语义）；字段补真实类型标注；`FrameResult.camera/metadata` 键集合写进 docstring
- `drawing.py`：`draw_result` 升级为信息面板 + 调色板 + 分辨率自适应缩放 + 可选坐标轴（`cv2.drawFrameAxes`）+ TL/TR/BR/BL 角点语义；复用 vision.drawing 原语
- 删 `estimate_frame`（无调用方）或加测试钉住——决策：删除
- `cli.py`：退出码 2=输入错误、1=未检测到；help 统一中文

### experiment/ + sim/（wave 2）

- `dataset.py`：五个 sweep 合并为参数化扫描 + `_emit_sample()`，JSON sweeps schema 不变
- `evaluate.py`：拆 `build_records`/`compute_method_stats`/`print_report`/`build_json_report`；删 `_translation_component_errors` 与 `t_err_*`；band 定义提为常量
- `pipeline.py`：去 subprocess，进程内直调 `generate/process_dataset/evaluate`；保留文件契约与 CLI
- `config.py`：删 legacy 导出/`reload_config`/`AlgorithmConfig.get_gt_type/get_params`；`TAG_FAMILIES` 引用 vision
- `pipeline_config.json`：删 `gt_type` 字段（真值来源唯一化为 `vision.measure.METHODS`）、删僵尸 `verbose/debug_dir`
- `sim/simulator.py`：复用 `vision.geometry.tag_object_points` / `euler_to_R`
- 新文件 `sim/markers.py`：收编 `make_marker_frame` + 槽位常量（自 runner/roi_debug 迁入，tests/examples 共用）
- `noise.py`：抽 `_stage_params()` 消五处样板

### runner/ + run.py + examples/（wave 2）

- `runner/common.py`：删 `load_release_config`（改用 `load_config(path, overrides)`）；`pose_distance/pose_depth` 改为委托 `effective_distance_m`；抽 `iter_frame_results()` 帧迭代器；`write_rows_csv` 字段参数化；修 `print_result` 的 None 格式化
- `runner/evaluate.py`+`plot.py`：抽 `valid_rows()`；`save_distance_plot(path, rows)` 不感知 settings
- `runner/measure.py`：`run_image` 尊重 `save_debug_images`
- `runner/camera.py`：改用 `vision.camera.open_camera`；连续读帧失败退出
- `runner/benchmark.py`：抽 `time_frames()` 纯函数（examples 复用）
- `runner/synthetic.py`：进程内调 `experiment.pipeline`，不再 subprocess
- `runner/roi_debug.py`：`make_marker_frame` 移出后改为导入；复用 `load_config(overrides=)`
- `examples/`：删 `run_single_image/run_folder_report/run_roi_debug/run_benchmark` 四份重复启动器，新增 `quickstart.py` 演示 release SDK 最小用法；`generate_demo_assets.py` 改为复用 runner/release 能力（删 `load_config`/`benchmark_mode`/`expanded_union_roi`/重复的绘制实现）

### calib/ + tools/（wave 2）

- 新文件 `calib/checkerboard.py`：统一 `parse_pattern`、`find_corners`（采用 capture 的 SB+回退实现）、`make_object_points`；calibrate/capture/undistort 三处改调用
- `calib/capture.py`：删 `open_camera` 改从 vision 导入
- `calib/profile.py`：`load` 抛标准异常替代 `SystemExit`
- 类型标注统一到 Python 3.9 兼容（项目要求升级为 3.9+，修掉 3.10-only 语法；AGENTS.md 同步）
- `tools/plane_measure.py`：PnP 改用 `vision.pnp.solve_tag_pnp`；`ray_plane_intersection` 改从 vision.geometry 导入；切断 tools→experiment.config 依赖（tag_size 等显式参数化）

### tests/ + 工程化（wave 3）

- 修复 `test_runner_workflows` 对 `data/real_distance/` 的依赖（改用 sim/markers 现场生成）
- 新增单测：vision.geometry（角点顺序 TL/TR/BR/BL 契约、四元数）、vision.pnp（合成位姿往返）、release.config（scaled_K/overrides/非法值）、release.schemas（to_dict 往返）、release.drawing smoke、calib.profile 往返、ray_plane_intersection
- `tests/` 的 `load_test_config` 复用 `load_config(overrides=)`
- 新增 `.github/workflows/ci.yml`（unittest + compileall，py3.9–3.12）
- 新增最小 `pyproject.toml`（包元数据）
- README.md / release/README.md / examples/README.md / AGENTS.md 同步（命令变更：`python -m vision.measure` 删除、examples 变更、任务产物结构、Python 3.9+）

## 不做的事（YAGNI）

- 不翻译既有中文 docstring/README（保留项目语言约定，新代码用英文）
- 不改变任何算法行为（PnP 候选选择、距离校正公式、退化链参数）
- 不动 `camera_profiles/` 数据文件；default_config.json 内嵌内参保留但在 release/README 注明为 demo 快照
- 不引入新第三方依赖；不使用 linter/formatter 重排全库
- `RunSettings` 保持扁平（仅删重复默认值），不拆子 dataclass

## 验证

- `python -m compileall run.py runner release vision experiment sim calib tools examples tests`
- `python -m unittest discover -s tests`（全新环境可跑，不依赖未入库数据）
- `python -m release.cli --image <已入库样本> --compact` 冒烟
- `python -m experiment.pipeline --steps gen detect eval` 小规模冒烟
