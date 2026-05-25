"""Settings model for the root run.py launcher."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class RunSettings:
    task: str = "folder"
    config_path: str = "release/default_config.json"
    output_dir: str = "data/results/run"
    image_path: str = "data/real_distance/d050_001.jpg"
    image_patterns: Sequence[str] = field(default_factory=lambda: ["data/real_distance/*.jpg"])
    roi: Optional[Tuple[int, int, int, int]] = None
    save_debug_images: bool = True
    make_plot: bool = True
    benchmark_frames: int = 300
    benchmark_warmup: int = 10
    camera_index: int = 0
    camera_width: int = 1920
    camera_height: int = 1080
    show_camera_window: bool = True
    synthetic_config: Optional[str] = None
    synthetic_no_degrade: bool = False
    synthetic_steps: List[str] = field(default_factory=lambda: ["gen", "detect", "eval"])
    config_overrides: Dict[str, Any] = field(default_factory=dict)
