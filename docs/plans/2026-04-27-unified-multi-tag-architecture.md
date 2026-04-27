# Unified Multi-Tag Architecture Design

Date: 2026-04-27

## Summary

Unify the codebase so that "multi-tag" is the default mode and single-tag is simply the n=1 degenerate case. All consumers of detection results work with a `tags[]` array.

## Data Format

**Detection result** (`process_image()` return, stored in `results.json`):

```python
# Single tag (n=1 degenerate case)
{"tags": [
    {"tag_id": 0, "corners": [...], "distance_pnp": 0.50, "rvec_pnp": [...], "tvec_pnp": [...]}
]}

# Multi-tag
{"tags": [
    {"tag_id": 0, "distance_pnp": 0.50, ...},
    {"tag_id": 1, "distance_pnp": 0.87, ...},
    {"tag_id": 2, "distance_pnp": 1.23, ...},
]}

# No tag detected
{"tags": []}
```

**Rules**:
- No top-level `"detected"` key — `len(tags)==0` means no detection
- All per-tag data (`distance_*`, `rvec_*`, `tvec_*`, `corners`, extra keys) lives inside `tags[i]`
- Algorithm return dicts flow into their respective `tags[i]` entry

**GT backward compat**: Single-tag GT JSON (`pose_world` at top level) auto-wraps to `{0: gt_dict}` on load.

## File-by-file Changes

### 1. `detect_and_measure.py` — `process_image()`

Replace hardcoded `corners[0]` with `for i in range(len(ids))` loop. Each iteration wraps single tag corners as `[corners[i]]` and calls all registered algorithms unchanged.

### 2. `eval.py`

Loop over `results[name]["tags"]` instead of single result. Match GT by `tag_id`. Report unchanged (mean/max/RMSE per method), just more data points (N → N × tags_per_image).

### 3. `eval_real_distance.py`

- `summary.csv`: add `tag_id` column
- `linear_fit.csv`: add `tag_id` column
- Scatter plots: color-code by `tag_id`

### 4. `eval_6dof.py`

Same pattern as `eval_real_distance.py`.

### 5. `visualize.py`

Loop `result["tags"]`, draw all tag corners + IDs + axes on the same image.

### 6. Live scripts (`live_pose.py`, `live_measure.py`, `measure_on_plane.py`, `snap_measure.py`)

**Tag selection** (no CLI `--tag-id`):

| Mode | Trigger | Behavior |
|------|---------|----------|
| Auto (default) | — | Select closest tag by PnP depth |
| Locked | `0`–`9` key | Lock to specific tag ID |
| All | `a` key | Show full pose info for all tags |
| Back to auto | Backspace / `d` | Return to closest-tag mode |

**GUI overlay**:
- Selected tag: full axes + pose text
- Other tags: corner outline + ID label only
- 'a' mode: all tags get axes + pose text

**Headless** (`live_measure.py`): same logic, all tags listed in 'a' mode.

**`snap_measure.py`** (one-shot, no interaction): closest tag by default, `--tag-id` CLI override.

### 7. `multi_tag_pose.py`

Simplify — reuse `process_image()` format. May merge into `live_pose.py --show-all` later.

### 8. `measure.py` `__main__`

Display all detected tags. Stay single `--tag-id` CLI for focused debug.

## Unchanged Files

| File | Reason |
|------|--------|
| `vision/detector.py` | Already returns `(corners, ids)` for N tags |
| `vision/pnp.py` | Interface unchanged |
| `vision/geometry.py` | Pure math |
| `measure.py` algorithms | Input `[corners[i]]` — same interface |
| `sim/simulator.py` | `simulate_multi()` already exists |

## Live Script Tag Selection Pseudocode

```python
selected_tag_id = None  # None = auto-select closest

# In main loop:
if ids is not None and len(ids) > 0:
    # Quick distance estimates for all tags (HOMOGRAPHY, ~0.5ms each)
    dists = []
    for i in range(len(ids)):
        res = solve_pose_stable([corners[i]], K, tag_size, dist_coeffs, flag="HOMOGRAPHY")
        dists.append(res.get("distance_m", float("inf")))

    # Resolve selection
    if selected_tag_id is not None and selected_tag_id in ids_flat:
        idx = ids_flat.index(selected_tag_id)
    else:
        idx = np.argmin(dists)
    selected_tag_id = int(ids[idx][0])

    # Full solve for selected tag only
    res = solve_pose_stable([corners[idx]], K, tag_size, dist_coeffs,
                            previous_pose=smoother.previous_pose, flag=pnp_flag, ...)
```

## Key Design Decisions

1. **Algorithms unchanged** — iterate in `process_image()`, not inside algorithms
2. **No `--tag-id` CLI** for live tools — runtime key toggle is more flexible
3. **Default to closest tag** — practical for measurement scenarios
4. **All-tag display via `a` key** — rare use case, keyboard toggle sufficient
