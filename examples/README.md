# Examples

这些示例与根目录 `run.py` 使用同一套 `RunSettings`。运行前可直接编辑文件顶部的路径和选项。

```bash
python examples/run_single_image.py
python examples/run_folder_report.py
python examples/run_roi_debug.py
python examples/run_benchmark.py
```

输出默认写入 `data/results/examples/`，该目录受 `.gitignore` 保护。

## Demo Assets

生成 README 和课程展示用图片：

```bash
python examples/generate_demo_assets.py
```

| 文件 | 内容 |
| --- | --- |
| `assets/synthetic_detection.jpg` | 仿真样本检测结果。 |
| `assets/real_detection.jpg` | 真实距离样本检测结果。 |
| `assets/roi_full_scan_sequence.jpg` | 动态 ROI、漏检恢复、周期全图扫描、多 tag ROI 合并过程。 |
| `assets/multitag_union_roi.jpg` | 多 tag bbox 合并、外扩并生成下一帧 ROI。 |
| `assets/distance_comparison.png` | 真实距离测量值与真值对比。 |
| `assets/optimization_comparison.png` | 全图检测与 ROI 检测耗时对比。 |

<img src="assets/synthetic_detection.jpg" width="360">
<img src="assets/real_detection.jpg" width="360">
<img src="assets/roi_full_scan_sequence.jpg" width="520">
<img src="assets/multitag_union_roi.jpg" width="520">
<img src="assets/distance_comparison.png" width="420">
<img src="assets/optimization_comparison.png" width="420">
