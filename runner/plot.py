"""Plotting helpers for runner outputs."""

from __future__ import annotations

import os
import tempfile

from .evaluate import valid_rows


def import_pyplot():
    """Return matplotlib.pyplot in Agg mode with a writable MPLCONFIGDIR.

    Centralizes the MPLCONFIGDIR workaround so no other module needs its
    own copy.
    """
    os.environ.setdefault("MPLCONFIGDIR",
                          os.path.join(tempfile.gettempdir(), "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_distance_plot(path, rows):
    valid = valid_rows(rows)
    if len(valid) < 2:
        return
    plt = import_pyplot()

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
