"""Plotting helpers for runner outputs."""

from __future__ import annotations

import os
import tempfile

import numpy as np

from .evaluate import summary_for_rows, valid_rows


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


def style_axes(ax):
    """Apply clean editorial scientific styling to a matplotlib Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)


def save_distance_plot(path, rows, title="Real Dataset Distance Evaluation", dpi=180):
    valid = valid_rows(rows)
    if len(valid) < 2:
        return
    plt = import_pyplot()
    summary = summary_for_rows(rows)

    xs = np.asarray([row["true_m"] for row in valid], dtype=np.float64)
    ys = np.asarray([row["distance_m"] for row in valid], dtype=np.float64)
    errors = (ys - xs) * 1000.0
    mean_abs = summary.get("mean_abs_error_mm", float(np.mean(np.abs(errors))))
    rmse = summary.get("rmse_mm", float(np.sqrt(np.mean(errors ** 2))))

    unique_x = np.unique(np.round(xs, 6))
    mean_err = np.asarray([np.mean(errors[np.isclose(xs, ux)]) for ux in unique_x])
    min_err = np.asarray([np.min(errors[np.isclose(xs, ux)]) for ux in unique_x])
    max_err = np.asarray([np.max(errors[np.isclose(xs, ux)]) for ux in unique_x])

    lo, hi = float(min(xs.min(), ys.min())), float(max(xs.max(), ys.max()))
    pad = max(0.03, (hi - lo) * 0.05)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), facecolor="#FFFFFF")

    ax = axes[0]
    style_axes(ax)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--",
            color="#64748B", linewidth=1.2, label="Ideal y = x", zorder=1)
    ax.scatter(xs, ys, s=54, color="#0F766E", edgecolors="#FFFFFF",
               linewidth=0.9, alpha=0.92, label="Measured", zorder=3)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Ground-truth distance (m)", fontsize=10, color="#1E293B")
    ax.set_ylabel("Measured distance (m)", fontsize=10, color="#1E293B")
    ax.set_title("Measured vs Ground Truth", fontsize=11.5, fontweight="bold",
                 color="#0F172A", pad=10)
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=9,
              loc="lower right")
    ax.text(
        0.04, 0.95,
        f"n = {len(xs)}   MAE = {mean_abs:.1f} mm   RMSE = {rmse:.1f} mm",
        transform=ax.transAxes, va="top", fontsize=9.5, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC",
              "edgecolor": "#CBD5E1", "linewidth": 0.9},
    )

    ax = axes[1]
    style_axes(ax)
    ax.axhline(0.0, color="#334155", linewidth=1.0, zorder=1)
    ax.fill_between(unique_x, min_err, max_err, color="#B45309", alpha=0.14,
                    label="Min-Max band", zorder=2)
    ax.plot(unique_x, mean_err, "-", color="#B45309", linewidth=2.0,
            label="Mean residual", zorder=3)
    ax.scatter(xs, errors, s=36, color="#D97706", edgecolors="#FFFFFF",
               linewidth=0.7, alpha=0.85, label="Samples", zorder=4)
    ax.set_xlabel("Ground-truth distance (m)", fontsize=10, color="#1E293B")
    ax.set_ylabel("Signed error (mm)", fontsize=10, color="#1E293B")
    ax.set_title("Residual Error by Distance", fontsize=11.5, fontweight="bold",
                 color="#0F172A", pad=10)
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=9,
              loc="lower left")

    fig.suptitle(title, y=0.98, fontsize=13, fontweight="bold", color="#0F172A")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_dir = os.path.dirname(str(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"saved: {path}")
