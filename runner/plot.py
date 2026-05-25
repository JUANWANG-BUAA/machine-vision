"""Plotting helpers for runner outputs."""

from __future__ import annotations

import os


def save_distance_plot(path, rows, settings):
    valid = [
        row for row in rows
        if row.get("detected") and row.get("true_m") is not None and row.get("distance_m") is not None
    ]
    if len(valid) < 2 or not settings.make_plot:
        return
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(settings.output_dir, ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [row["true_m"] for row in valid]
    ys = [row["distance_m"] for row in valid]
    lo, hi = min(xs + ys), max(xs + ys)
    plt.figure(figsize=(6, 5))
    plt.scatter(xs, ys, s=42, label="measured")
    plt.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="ideal")
    plt.xlabel("True distance (m)")
    plt.ylabel("Measured distance (m)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved: {path}")
