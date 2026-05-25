# Repository Guidelines

## 项目结构

根目录保持轻量，只放 `run.py` 这个新人入口和少量项目级配置。

| 路径 | 职责 |
| --- | --- |
| `run.py` | 手写路径和选项的统一启动文件。 |
| `runner/` | 用户流程封装：测量、评估、出图、ROI debug、benchmark、camera、synthetic。 |
| `release/` | 对外 SDK，外部系统优先依赖这里。 |
| `vision/` | 共享视觉算法；新增测距/位姿算法放 `vision/measure.py` 并注册。 |
| `experiment/` | 合成数据实验链路。 |
| `sim/` | 合成渲染和成像退化。 |
| `calib/` | 相机标定、采集、去畸变、profile。 |
| `tools/` | 可选交互工具。 |
| `data/` | 本地数据和生成结果，默认不提交。 |

## 常用命令

```bash
pip install -r requirements.txt
python run.py
python -m release.cli --image data/real_distance/d050_001.jpg --compact
python -m vision.measure --image data/images/test_000.png
python -m experiment.pipeline --steps gen detect eval
```

## 验证命令

```bash
python run.py
python -c "from runner import RunSettings, run; run(RunSettings(task='roi_debug', output_dir='data/results/run_roi_test'))"
python -m compileall run.py runner release vision experiment sim calib tools
python -m release.cli --image data/real_distance/d050_001.jpg --compact
```

## 开发规则

- Python 3.8+，4 空格缩进。
- 保持根目录清爽；新增流程优先放进包内，而不是新增根脚本。
- 配置优先放 `run.py` 的启动选项、`release/default_config.json` 或 `pipeline_config.json`，不要把相机、tag、路径散落硬编码。
- 保持 TL, TR, BR, BL 角点顺序，仿真、检测、PnP 必须一致。
- 算法注册格式：

```python
register("my_algo", measure_my_algo, gt="depth")
```

- 修改 ROI、多 tag、PnP、schema 时，同时检查 `release/`、`runner/roi_debug.py` 和 `release/README.md`。
- 不提交本地采集、标定图片、合成数据、结果、debug 图；可复用标定 JSON 留在 `camera_profiles/`。
