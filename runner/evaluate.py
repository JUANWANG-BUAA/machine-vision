"""Evaluation summaries for runner outputs."""

from __future__ import annotations

import math
import statistics


def valid_rows(rows):
    """Rows with a detection, a ground-truth label, and a measured distance."""
    return [
        row for row in rows
        if row.get("detected") and row.get("true_m") is not None and row.get("distance_m") is not None
    ]


def summary_for_rows(rows):
    detected = sum(1 for row in rows if row.get("detected"))
    valid = valid_rows(rows)
    summary = {"images": len(rows), "detected": detected, "valid_labels": len(valid)}
    if valid:
        errors_mm = [(row["distance_m"] - row["true_m"]) * 1000.0 for row in valid]
        abs_errors = [abs(e) for e in errors_mm]
        summary.update({
            "mean_abs_error_mm": statistics.mean(abs_errors),
            "rmse_mm": math.sqrt(statistics.mean(e * e for e in errors_mm)),
            "max_abs_error_mm": max(abs_errors),
        })
    return summary
