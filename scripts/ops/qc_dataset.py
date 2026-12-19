#!/usr/bin/env python3
"""CPU-only QC for a LeRobot v3 Cup Stacking dataset (no simulator, no video decode).

Reads meta/info.json, meta/tasks.parquet and data/**/*.parquet. For each
episode it checks:
  - frame count is non-empty and frame_index is contiguous 0..N-1
  - the last frame satisfies the public eval success condition:
    blue_cup - pink_cup offset has |dx| <= 0.02 m, |dy| <= 0.02 m and
    0.08 m <= dz <= 0.10 m (object_position is env-local; the offset cancels
    the env origin)
  - lighting.rect_light exists, is finite, and is readable at first and last frame
  - task text exists for the episode's task_index in meta/tasks.parquet
  - required columns exist and no tabular column has null/NaN/inf values

Reports per-episode pass/fail (first 20 failures in text/Markdown), frame
length statistics, task form statistics (name/color), initial lighting and
object-position min/max and 4x4 coverage summaries. Use --json-out for full
per-episode results.

Usage:
  python scripts/ops/qc_dataset.py <dataset_dir> [--json-out report.json] \
      [--format text|markdown]

Exit codes: 0 all episodes pass; 1 failures or metadata errors; 2 fatal
(missing info/data or unreadable parquet).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

EVAL_XY_TOLERANCE = 0.02
EVAL_Z_RANGE = (0.08, 0.10)

INTENSITY_RANGE = (2500.0, 8000.0)
TEMP_RANGE = (3000.0, 6500.0)
LIGHT_BINS = (4, 4)

CUP_NAME_PHRASES = ("blue cup", "pink cup")
CUP_COLOR_PHRASES = ("blue object", "pink object")

POSITION_BOXES = {
    "blue_cup": {"x": (8.80, 9.00), "y": (6.38, 6.58)},
    "pink_cup": {"x": (9.00, 9.20), "y": (6.38, 6.58)},
}
POSITION_BINS = (4, 4)

REQUIRED_COLUMNS = [
    "episode_index",
    "frame_index",
    "task_index",
    "object_position.blue_cup",
    "object_position.pink_cup",
    "lighting.rect_light",
    "object_color.blue_cup",
    "object_color.pink_cup",
]

MAX_FAILURES_SHOWN = 20


def _decimal(value: float) -> Decimal:
    """Match store coverage: Decimal(str(value)), free of binary float noise."""
    return Decimal(str(float(value)))


def _cell_edge_dec(lo: Decimal, hi: Decimal, n: int, i: int) -> Decimal:
    return hi if i == n else lo + i * (hi - lo) / n


def make_bins(lo: float, hi: float, n: int) -> list[list[float]]:
    dlo, dhi = _decimal(lo), _decimal(hi)
    edges = [float(_cell_edge_dec(dlo, dhi, n, i)) for i in range(n)] + [float(dhi)]
    return [[edges[i], edges[i + 1]] for i in range(n)]


def _lattice_index(v: Decimal, lo: Decimal, hi: Decimal, n: int) -> int:
    """Same rule as data_verification.grid.lattice_index (Decimal)."""
    if v == hi:
        return n - 1
    i = math.floor((v - lo) * n / (hi - lo))
    while v < _cell_edge_dec(lo, hi, n, i):
        i -= 1
    while v >= _cell_edge_dec(lo, hi, n, i + 1):
        i += 1
    return i


def bin_index(v: float, lo: float, hi: float, n: int) -> int | None:
    """Cell index matching data_verification.grid: [lo, hi], hi belongs to last bin."""
    if not math.isfinite(v):
        return None
    dlo, dhi, dv = _decimal(lo), _decimal(hi), _decimal(v)
    if dv < dlo or dv > dhi:
        return None
    return max(0, min(n - 1, _lattice_index(dv, dlo, dhi, n)))


def _safe_isna_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, np.ndarray)):
        return False
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _vector_or_error(value: Any, expected_len: int) -> tuple[np.ndarray | None, str | None]:
    if _safe_isna_scalar(value):
        return None, "missing"
    try:
        arr = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return None, "invalid"
    if arr.size != expected_len:
        return None, "wrong_length"
    if not np.all(np.isfinite(arr)):
        return None, "non_finite"
    return arr, None


def _column_issues(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Null / non-finite counts for every column in an episode slice."""
    issues: dict[str, dict[str, int]] = {}
    for col in df.columns:
        if col == "__shard__":
            continue
        series = df[col]
        n_nulls = 0
        non_finite = 0
        if pd.api.types.is_numeric_dtype(series.dtype):
            n_nulls = int(series.isna().sum())
            if pd.api.types.is_float_dtype(series.dtype) and len(series):
                values = series.astype(float).to_numpy()
                # NaN is already counted as null; report only +/-inf as non-finite here.
                non_finite = int((np.isinf(values)).sum())
        else:
            mask = np.fromiter(
                (_safe_isna_scalar(v) for v in series.to_numpy()),
                dtype=bool,
                count=len(series),
            )
            n_nulls = int(mask.sum())
            if n_nulls < len(series):
                non_null_values = series.to_numpy()[~mask]
                try:
                    if any(isinstance(v, (list, tuple, np.ndarray)) for v in non_null_values):
                        arr = np.asarray(
                            [np.asarray(v, dtype=float) for v in non_null_values],
                            dtype=float,
                        )
                    else:
                        arr = np.asarray(non_null_values, dtype=float)
                    if np.issubdtype(arr.dtype, np.floating):
                        non_finite = int((~np.isfinite(arr)).sum())
                except (TypeError, ValueError):
                    pass
        if n_nulls or non_finite:
            issues[col] = {"nulls": n_nulls, "non_finite": non_finite}
    return issues


def _load_tasks(tasks_path: Path) -> tuple[dict[int, str], str | None]:
    if not tasks_path.is_file():
        return {}, "meta/tasks.parquet is missing"
    try:
        table = pq.read_table(tasks_path).to_pydict()
    except Exception as exc:  # noqa: BLE001 - report any parquet read failure clearly
        return {}, f"cannot read meta/tasks.parquet: {exc}"
    texts = None
    if "task" in table and table["task"] is not None:
        texts = table["task"]
    elif "__index_level_0__" in table and table["__index_level_0__"] is not None:
        texts = table["__index_level_0__"]
    if texts is None:
        return {}, "meta/tasks.parquet has no task text column/__index_level_0__"
    indices = table.get("task_index")
    if indices is None:
        indices = list(range(len(texts)))
    mapping: dict[int, str] = {}
    for idx, text in zip(indices, texts):
        if idx is None or _safe_isna_scalar(idx):
            continue
        try:
            numeric = float(idx)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric) or numeric != int(numeric):
            continue
        mapping[int(numeric)] = "" if text is None else str(text)
    return mapping, None


def _contains_phrase(text: str, phrase: str) -> bool:
    """Whole-word, case-insensitive phrase match (same rule as store coverage)."""
    words = r"\s+".join(re.escape(w) for w in phrase.split())
    return bool(words) and re.search(
        rf"(?<![A-Za-z0-9]){words}(?![A-Za-z0-9])", text, flags=re.IGNORECASE
    ) is not None


def classify_task_form(text: str | None) -> str:
    if text is None or not text.strip():
        return "missing"
    name_hits = sum(_contains_phrase(text, phrase) for phrase in CUP_NAME_PHRASES)
    color_hits = sum(_contains_phrase(text, phrase) for phrase in CUP_COLOR_PHRASES)
    has_full_name = name_hits == len(CUP_NAME_PHRASES)
    has_full_color = color_hits == len(CUP_COLOR_PHRASES)
    if has_full_name and name_hits and color_hits == 0:
        return "name"
    if has_full_color and color_hits and name_hits == 0:
        return "color"
    if name_hits and color_hits:
        return "mixed"
    return "other"


def _as_int(value: Any) -> int | None:
    if value is None or _safe_isna_scalar(value):
        return None
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric != int(numeric):
        return None
    return int(numeric)


def _init_grid(rows: int, cols: int) -> list[list[int]]:
    return [[0 for _ in range(cols)] for _ in range(rows)]


def run_qc(dataset: Path) -> tuple[dict[str, Any] | None, int]:
    info_path = dataset / "meta" / "info.json"
    if not info_path.is_file():
        print(f"ERROR: not a LeRobot dataset: {info_path} does not exist", file=sys.stderr)
        return None, 2
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read {info_path}: {exc}", file=sys.stderr)
        return None, 2
    if not isinstance(info, dict):
        print(f"ERROR: {info_path} does not contain a JSON object", file=sys.stderr)
        return None, 2

    features = info.get("features")
    if not isinstance(features, dict):
        features = {}

    dataset_errors: list[str] = []
    dataset_warnings: list[str] = []

    missing_features = [col for col in REQUIRED_COLUMNS if col not in features]
    if missing_features:
        dataset_errors.append(
            "meta/info.json missing required feature(s): " + ", ".join(missing_features)
        )
    shape_errors = []
    for col, expected in (
        ("object_position.blue_cup", [3]),
        ("object_position.pink_cup", [3]),
        ("lighting.rect_light", [2]),
        ("object_color.blue_cup", [3]),
        ("object_color.pink_cup", [3]),
    ):
        feat = features.get(col)
        if isinstance(feat, dict):
            shape = list(feat.get("shape") or [])
            if shape and shape != expected:
                shape_errors.append(f"{col} shape {shape} != {expected}")
    dataset_errors.extend(shape_errors)

    shards = sorted((dataset / "data").glob("**/*.parquet"))
    if not shards:
        print(f"ERROR: no parquet shards under {dataset / 'data'}", file=sys.stderr)
        return None, 2

    frames: list[pd.DataFrame] = []
    shard_reports: list[dict[str, Any]] = []
    for shard in shards:
        rel = str(shard.relative_to(dataset))
        try:
            schema = pq.read_schema(shard)
        except Exception as exc:  # noqa: BLE001
            dataset_errors.append(f"{rel}: cannot read parquet schema: {exc}")
            continue
        names = list(schema.names)
        missing = [col for col in REQUIRED_COLUMNS if col not in names]
        if missing:
            dataset_errors.append(f"{rel}: missing required column(s): {', '.join(missing)}")
        try:
            table = pq.read_table(shard)
        except Exception as exc:  # noqa: BLE001
            dataset_errors.append(f"{rel}: cannot read parquet: {exc}")
            continue
        df = table.to_pandas()
        if "__shard__" in df.columns:
            df = df.drop(columns="__shard__")
        df["__shard__"] = rel
        frames.append(df)
        shard_reports.append(
            {
                "file": rel,
                "rows": int(len(df)),
                "missing_required_columns": missing,
            }
        )

    if not frames:
        print("ERROR: no readable parquet shards", file=sys.stderr)
        return None, 2

    data = pd.concat(frames, ignore_index=True, sort=False)
    if "episode_index" not in data.columns:
        print("ERROR: episode_index column is missing from data parquet", file=sys.stderr)
        return None, 2

    ep_numeric = pd.to_numeric(data["episode_index"], errors="coerce")
    ep_array = ep_numeric.astype(float).to_numpy()
    valid_ep_mask = np.isfinite(ep_array) & (ep_array == np.floor(ep_array))
    invalid_episode_rows = int((~valid_ep_mask).sum())
    if invalid_episode_rows:
        dataset_errors.append(
            f"{invalid_episode_rows} row(s) have missing/non-integer episode_index"
        )
    data = data.loc[valid_ep_mask].copy()
    data["episode_index"] = ep_numeric.loc[valid_ep_mask].astype("int64")

    missing_required_global = [col for col in REQUIRED_COLUMNS if col not in data.columns]

    tasks_map, tasks_error = _load_tasks(dataset / "meta" / "tasks.parquet")
    if tasks_error:
        dataset_errors.append(tasks_error)

    has_frame_index = "frame_index" in data.columns
    has_task_index = "task_index" in data.columns
    has_lighting = "lighting.rect_light" in data.columns

    episode_results: list[dict[str, Any]] = []
    first_positions = {"blue_cup": [], "pink_cup": []}
    first_lighting: list[tuple[float, float]] = []

    episode_indices = sorted(int(v) for v in data["episode_index"].unique())
    for ep, group in data.groupby("episode_index", sort=True):
        ep = int(ep)
        failures: list[str] = []
        warnings: list[str] = []

        for col in missing_required_global:
            failures.append(f"missing_column:{col}")

        n_frames = int(len(group))

        # Sort by frame_index when possible; check continuity 0..N-1.
        frame_values: np.ndarray | None = None
        frame_values_valid = False
        frame_contiguous: bool | None = None
        if has_frame_index:
            raw_fi = group["frame_index"].to_numpy()
            parsed_fi: list[int] = []
            fi_ok = True
            for value in raw_fi:
                parsed = _as_int(value)
                if parsed is None:
                    fi_ok = False
                    break
                parsed_fi.append(parsed)
            if not fi_ok:
                failures.append("invalid_frame_index")
            else:
                frame_values = np.asarray(parsed_fi, dtype=np.int64)
                frame_values_valid = True
                expected = np.arange(n_frames, dtype=np.int64)
                frame_contiguous = bool(np.array_equal(np.sort(frame_values), expected))
                if not frame_contiguous:
                    failures.append("frame_index_not_contiguous")
                order = np.argsort(frame_values, kind="stable")
                group = group.iloc[order]

        first_row = group.iloc[0]
        last_row = group.iloc[-1]
        first_frame_index = (
            int(frame_values.min()) if frame_values_valid and len(frame_values) else None
        )
        last_frame_index = (
            int(frame_values.max()) if frame_values_valid and len(frame_values) else None
        )

        # NaN / null scan across all tabular columns.
        issues = _column_issues(group)
        for col, counts in sorted(issues.items()):
            if counts["nulls"]:
                failures.append(f"null_values:{col}")
            if counts["non_finite"]:
                failures.append(f"non_finite_values:{col}")

        # Task text lookup and Cup Stacking form validation.
        task_text: str | None = None
        task_index: int | None = None
        if has_task_index:
            parsed_task_indices = [_as_int(value) for value in group["task_index"].to_numpy()]
            first_task_index = parsed_task_indices[0] if parsed_task_indices else None
            if first_task_index is None:
                failures.append("missing_task_index")
            else:
                task_index = first_task_index
                if any(value is None for value in parsed_task_indices):
                    failures.append("invalid_task_index")
                elif any(value != task_index for value in parsed_task_indices):
                    failures.append("task_index_varies_within_episode")
                text = tasks_map.get(task_index)
                if text is None or not text.strip():
                    failures.append("missing_task_text")
                else:
                    task_text = text
        task_form = classify_task_form(task_text)
        if task_form not in ("name", "color"):
            failures.append(f"invalid_task_form:{task_form}")

        # Lighting at first and last frame.
        light_start: list[float] | None = None
        light_end: list[float] | None = None
        if has_lighting:
            v_start, err_start = _vector_or_error(first_row["lighting.rect_light"], 2)
            if err_start:
                failures.append(f"lighting_start_{err_start}")
            else:
                light_start = [float(v_start[0]), float(v_start[1])]
                first_lighting.append((light_start[0], light_start[1]))
                if not (
                    INTENSITY_RANGE[0] <= light_start[0] <= INTENSITY_RANGE[1]
                    and TEMP_RANGE[0] <= light_start[1] <= TEMP_RANGE[1]
                ):
                    warnings.append("lighting_start_outside_eval_range")
            v_end, err_end = _vector_or_error(last_row["lighting.rect_light"], 2)
            if err_end:
                failures.append(f"lighting_end_{err_end}")
            else:
                light_end = [float(v_end[0]), float(v_end[1])]
            if light_start is not None and light_end is not None:
                if not (
                    math.isclose(light_start[0], light_end[0], rel_tol=1e-6, abs_tol=1e-3)
                    and math.isclose(light_start[1], light_end[1], rel_tol=1e-6, abs_tol=1e-3)
                ):
                    warnings.append("lighting_varies_within_episode")

        # Initial object positions (for coverage summary).
        first_objects: dict[str, np.ndarray | None] = {"blue_cup": None, "pink_cup": None}
        for obj in ("blue_cup", "pink_cup"):
            col = f"object_position.{obj}"
            if col in group.columns:
                vec, err = _vector_or_error(first_row[col], 3)
                if err:
                    failures.append(f"first_position_{obj}_{err}")
                else:
                    first_objects[obj] = vec
                    first_positions[obj].append(vec.copy())

        # Last-frame eval condition: blue_cup - pink_cup offset.
        last_objects: dict[str, np.ndarray | None] = {"blue_cup": None, "pink_cup": None}
        for obj in ("blue_cup", "pink_cup"):
            col = f"object_position.{obj}"
            if col in group.columns:
                vec, err = _vector_or_error(last_row[col], 3)
                if err:
                    failures.append(f"last_position_{obj}_{err}")
                else:
                    last_objects[obj] = vec

        last_offset: dict[str, float] | None = None
        eval_condition: bool | None = None
        if last_objects["blue_cup"] is not None and last_objects["pink_cup"] is not None:
            offset = last_objects["blue_cup"] - last_objects["pink_cup"]
            dx, dy, dz = (float(offset[0]), float(offset[1]), float(offset[2]))
            last_offset = {"dx": dx, "dy": dy, "dz": dz}
            ok_xy = abs(dx) <= EVAL_XY_TOLERANCE and abs(dy) <= EVAL_XY_TOLERANCE
            ok_z = EVAL_Z_RANGE[0] <= dz <= EVAL_Z_RANGE[1]
            eval_condition = bool(ok_xy and ok_z)
            if not eval_condition:
                failures.append("last_frame_eval_condition_not_met")

        episode_results.append(
            {
                "episode_index": ep,
                "frames": n_frames,
                "first_frame_index": first_frame_index,
                "last_frame_index": last_frame_index,
                "frame_index_contiguous": frame_contiguous,
                "pass": len(failures) == 0,
                "failures": failures,
                "warnings": warnings,
                "task_index": task_index,
                "task_text": task_text,
                "task_form": task_form,
                "lighting_start": light_start,
                "lighting_end": light_end,
                "first_object_position": {
                    obj: (None if vec is None else [float(v) for v in vec])
                    for obj, vec in first_objects.items()
                },
                "last_object_position": {
                    obj: (None if vec is None else [float(v) for v in vec])
                    for obj, vec in last_objects.items()
                },
                "last_offset": last_offset,
                "eval_success_condition": eval_condition,
            }
        )

    # Metadata consistency (not an episode-level fail).
    observed_episodes = len(episode_results)
    observed_frames = int(sum(r["frames"] for r in episode_results))
    if observed_episodes == 0:
        dataset_errors.append("Dataset contains no episodes (observed episodes = 0)")
    if info.get("total_episodes") is not None and int(info["total_episodes"]) != observed_episodes:
        dataset_warnings.append(
            f"info.json total_episodes={info['total_episodes']} != observed {observed_episodes}"
        )
    if info.get("total_frames") is not None and int(info["total_frames"]) != observed_frames:
        dataset_warnings.append(
            f"info.json total_frames={info['total_frames']} != observed {observed_frames}"
        )
    if episode_indices and episode_indices != list(range(episode_indices[0], episode_indices[-1] + 1)):
        dataset_warnings.append(
            f"episode_index has gaps: observed {len(episode_indices)} episode(s) "
            f"from {episode_indices[0]} to {episode_indices[-1]}"
        )

    passed = sum(1 for r in episode_results if r["pass"])
    failed = observed_episodes - passed
    failure_reason_counts = Counter(
        reason for r in episode_results for reason in r["failures"]
    )
    warning_reason_counts = Counter(
        warning for r in episode_results for warning in r["warnings"]
    )

    # Frame length stats.
    lengths = [r["frames"] for r in episode_results]
    frame_lengths = {
        "count": len(lengths),
        "total_frames": sum(lengths),
        "min": min(lengths) if lengths else None,
        "max": max(lengths) if lengths else None,
        "mean": (sum(lengths) / len(lengths)) if lengths else None,
        "median": (float(np.median(lengths)) if lengths else None),
        "length_distribution": dict(sorted(Counter(str(v) for v in lengths).items())),
    }

    task_forms = Counter(r["task_form"] for r in episode_results)
    task_form_stats = {
        key: int(task_forms.get(key, 0)) for key in ("name", "color", "mixed", "other", "missing")
    }
    task_texts = Counter(r["task_text"] for r in episode_results if r["task_text"] is not None)

    # Lighting summary over initial (first-frame) lighting.
    ni, nt = LIGHT_BINS
    light_grid = _init_grid(ni, nt)
    i_vals: list[float] = []
    t_vals: list[float] = []
    light_in_range = 0
    light_out_of_range = 0
    for intensity, temp in first_lighting:
        i_vals.append(intensity)
        t_vals.append(temp)
        bi = bin_index(intensity, INTENSITY_RANGE[0], INTENSITY_RANGE[1], ni) if (
            INTENSITY_RANGE[0] <= intensity <= INTENSITY_RANGE[1]
        ) else None
        bj = bin_index(temp, TEMP_RANGE[0], TEMP_RANGE[1], nt) if (
            TEMP_RANGE[0] <= temp <= TEMP_RANGE[1]
        ) else None
        if bi is None or bj is None:
            light_out_of_range += 1
            continue
        light_in_range += 1
        light_grid[bi][bj] += 1

    lighting_summary = {
        "range": {"intensity": list(INTENSITY_RANGE), "color_temperature": list(TEMP_RANGE)},
        "bins": {"intensity": ni, "color_temperature": nt},
        "intensity_bins": make_bins(INTENSITY_RANGE[0], INTENSITY_RANGE[1], ni),
        "color_temperature_bins": make_bins(TEMP_RANGE[0], TEMP_RANGE[1], nt),
        "counts": light_grid,
        "episodes_with_lighting": len(first_lighting),
        "episodes_missing_or_invalid_lighting": observed_episodes - len(first_lighting),
        "intensity_min": min(i_vals) if i_vals else None,
        "intensity_max": max(i_vals) if i_vals else None,
        "color_temperature_min": min(t_vals) if t_vals else None,
        "color_temperature_max": max(t_vals) if t_vals else None,
        "in_eval_range": light_in_range,
        "out_of_eval_range": light_out_of_range,
    }

    # Position summary per object over initial (first-frame) positions.
    nx, ny = POSITION_BINS
    positions_summary: dict[str, Any] = {}
    for obj, box in POSITION_BOXES.items():
        x_lo, x_hi = box["x"]
        y_lo, y_hi = box["y"]
        grid = _init_grid(nx, ny)
        vecs = first_positions[obj]
        in_box = 0
        out_box = 0
        for vec in vecs:
            x, y = float(vec[0]), float(vec[1])
            if not (x_lo <= x <= x_hi and y_lo <= y <= y_hi):
                out_box += 1
                continue
            bi = bin_index(x, x_lo, x_hi, nx)
            bj = bin_index(y, y_lo, y_hi, ny)
            in_box += 1
            if bi is not None and bj is not None:
                grid[bi][bj] += 1
        xs = [float(v[0]) for v in vecs]
        ys = [float(v[1]) for v in vecs]
        zs = [float(v[2]) for v in vecs]
        positions_summary[obj] = {
            "eval_box": {"x": [x_lo, x_hi], "y": [y_lo, y_hi]},
            "bins": {"x": nx, "y": ny},
            "x_bins": make_bins(x_lo, x_hi, nx),
            "y_bins": make_bins(y_lo, y_hi, ny),
            "counts": grid,
            "episodes_with_position": len(vecs),
            "episodes_missing_or_invalid_position": observed_episodes - len(vecs),
            "in_eval_box": in_box,
            "out_of_eval_box": out_box,
            "x_min": min(xs) if xs else None,
            "x_max": max(xs) if xs else None,
            "y_min": min(ys) if ys else None,
            "y_max": max(ys) if ys else None,
            "z_min": min(zs) if zs else None,
            "z_max": max(zs) if zs else None,
        }

    summary_ok = bool(observed_episodes > 0 and failed == 0 and not dataset_errors)
    report = {
        "dataset": {
            "path": str(dataset.resolve()),
            "info": {
                "codebase_version": info.get("codebase_version"),
                "robot_type": info.get("robot_type"),
                "fps": info.get("fps"),
                "total_episodes": info.get("total_episodes"),
                "total_frames": info.get("total_frames"),
            },
            "observed": {
                "episodes": observed_episodes,
                "frames": observed_frames,
                "shards": shard_reports,
                "invalid_episode_index_rows": invalid_episode_rows,
                "missing_required_columns": missing_required_global,
                "missing_info_features": missing_features,
            },
            "errors": dataset_errors,
            "warnings": dataset_warnings,
        },
        "summary": {
            "ok": summary_ok,
            "episodes": observed_episodes,
            "passed": passed,
            "failed": failed,
            "pass_rate": (passed / observed_episodes) if observed_episodes else None,
            "failure_reason_counts": dict(sorted(failure_reason_counts.items())),
            "warning_reason_counts": dict(sorted(warning_reason_counts.items())),
            "frame_lengths": frame_lengths,
            "task_forms": task_form_stats,
            "task_texts": dict(task_texts),
            "lighting": lighting_summary,
            "object_positions": positions_summary,
        },
        "failures": [
            {
                "episode_index": r["episode_index"],
                "frames": r["frames"],
                "failures": r["failures"],
                "warnings": r["warnings"],
                "last_offset": r["last_offset"],
                "lighting_start": r["lighting_start"],
                "lighting_end": r["lighting_end"],
                "task_index": r["task_index"],
                "task_text": r["task_text"],
            }
            for r in episode_results
            if not r["pass"]
        ],
        "episodes": episode_results,
    }

    exit_code = 0 if summary_ok else 1
    return report, exit_code


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _grid_md(
    counts: list[list[int]],
    row_bins: list[list[float]],
    row_label: str,
    col_bins: list[list[float]],
    col_label: str,
) -> list[str]:
    header = f"| {row_label} \\ {col_label} | " + " | ".join(
        f"{b[0]:g}-{b[1]:g}" for b in col_bins
    ) + " |"
    sep = "|---|" + "|".join("---:" for _ in col_bins) + "|"
    lines = [header, sep]
    for i, rb in enumerate(row_bins):
        lines.append(f"| {rb[0]:g}-{rb[1]:g} | " + " | ".join(str(v) for v in counts[i]) + " |")
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    ds = report["dataset"]
    sm = report["summary"]
    lines: list[str] = ["# Dataset QC Report", ""]
    lines.append(f"- Dataset: `{ds['path']}`")
    info = ds["info"]
    lines.append(
        f"- Info: fps={info['fps']}, total_episodes={info['total_episodes']}, "
        f"total_frames={info['total_frames']}, robot_type={info['robot_type']}"
    )
    obs = ds["observed"]
    lines.append(
        f"- Observed: episodes={obs['episodes']}, frames={obs['frames']}, shards={len(obs['shards'])}"
    )
    lines.append(
        f"- Episodes passed/failed: {sm['passed']} / {sm['failed']}"
        f" (pass rate {_fmt(sm['pass_rate'], 4)}); status: {'PASS' if sm.get('ok') else 'FAIL'}"
    )
    lines.append("")

    lines += ["## Dataset-level errors / warnings", ""]
    if ds["errors"]:
        lines += [f"- ERROR: {e}" for e in ds["errors"]]
    else:
        lines.append("- Errors: none")
    if ds["warnings"]:
        lines += [f"- WARNING: {w}" for w in ds["warnings"]]
    else:
        lines.append("- Warnings: none")
    if obs["missing_info_features"]:
        lines.append(
            "- Missing info.json features: " + ", ".join(obs["missing_info_features"])
        )
    if obs["missing_required_columns"]:
        lines.append(
            "- Missing required parquet columns: " + ", ".join(obs["missing_required_columns"])
        )
    lines.append("")

    fl = sm["frame_lengths"]
    lines += ["## Frame length statistics", ""]
    lines.append(f"- Episodes: {fl['count']} (total frames {fl['total_frames']})")
    lines.append(
        f"- Min / max / mean / median: {fl['min']} / {fl['max']} / "
        f"{_fmt(fl['mean'], 2)} / {_fmt(fl['median'], 1)}"
    )
    lines.append(
        "- Length distribution: "
        + (", ".join(f"{k}: {v}" for k, v in fl["length_distribution"].items()) or "(none)")
    )
    lines.append("")

    lines += ["## Task text forms", ""]
    lines.append("| Form | Episodes |")
    lines.append("|---|---:|")
    for key, value in sm["task_forms"].items():
        lines.append(f"| {key} | {value} |")
    lines.append("")
    if sm["task_texts"]:
        lines.append("Task texts:")
        for text, count in sm["task_texts"].items():
            lines.append(f"- {count}x `{text}`")
        lines.append("")

    li = sm["lighting"]
    lines += ["## Lighting (initial frame)", ""]
    lines.append(
        f"- Eval range: intensity {li['range']['intensity'][0]}-{li['range']['intensity'][1]}, "
        f"color temperature {li['range']['color_temperature'][0]}-{li['range']['color_temperature'][1]} K"
    )
    lines.append(
        f"- Min/max: intensity {_fmt(li['intensity_min'], 2)}-{_fmt(li['intensity_max'], 2)}, "
        f"color temperature {_fmt(li['color_temperature_min'], 2)}-{_fmt(li['color_temperature_max'], 2)} K"
    )
    lines.append(
        f"- In eval range: {li['in_eval_range']}; out of range: {li['out_of_eval_range']}; "
        f"missing/invalid: {li['episodes_missing_or_invalid_lighting']}"
    )
    lines.append("")
    lines += _grid_md(
        li["counts"],
        li["intensity_bins"],
        "Intensity",
        li["color_temperature_bins"],
        "Temp (K)",
    )
    lines.append("")

    lines += ["## Object positions (initial frame)", ""]
    for obj, st in sm["object_positions"].items():
        lines.append(f"### {obj}")
        lines.append("")
        lines.append(
            f"- Eval box: x {st['eval_box']['x'][0]}-{st['eval_box']['x'][1]}, "
            f"y {st['eval_box']['y'][0]}-{st['eval_box']['y'][1]}"
        )
        lines.append(
            f"- Min/max: x {_fmt(st['x_min'], 4)}..{_fmt(st['x_max'], 4)}, "
            f"y {_fmt(st['y_min'], 4)}..{_fmt(st['y_max'], 4)}, "
            f"z {_fmt(st['z_min'], 4)}..{_fmt(st['z_max'], 4)}"
        )
        lines.append(
            f"- In eval box: {st['in_eval_box']}; out: {st['out_of_eval_box']}; "
            f"missing/invalid: {st['episodes_missing_or_invalid_position']}"
        )
        lines.append("")
        lines += _grid_md(st["counts"], st["x_bins"], "x", st["y_bins"], "y")
        lines.append("")

    lines += ["## Episode warnings", ""]
    if sm.get("warning_reason_counts"):
        for reason, count in sm["warning_reason_counts"].items():
            lines.append(f"- {reason}: {count}")
    else:
        lines.append("- None")
    lines.append("")

    lines += ["## Failures", ""]
    if not report["failures"]:
        lines.append("- None")
    else:
        lines.append("| Episode | Frames | Failures | Warnings |")
        lines.append("|---:|---:|---|---|")
        for item in report["failures"][:MAX_FAILURES_SHOWN]:
            lines.append(
                f"| {item['episode_index']} | {item['frames']} | "
                f"{', '.join(item['failures'])} | {', '.join(item.get('warnings', [])) or '-'} |"
            )
        if len(report["failures"]) > MAX_FAILURES_SHOWN:
            lines.append("")
            lines.append(
                f"_Showing first {MAX_FAILURES_SHOWN} of {len(report['failures'])} failed episodes._"
            )
    lines.append("")
    if sm["failure_reason_counts"]:
        lines.append("Failure reason counts: " + ", ".join(
            f"{k}={v}" for k, v in sm["failure_reason_counts"].items()
        ))
        lines.append("")
    return "\n".join(lines)


def render_text(report: dict[str, Any]) -> str:
    ds = report["dataset"]
    sm = report["summary"]
    lines: list[str] = ["Dataset QC Report"]
    lines.append(f"  Dataset : {ds['path']}")
    info = ds["info"]
    lines.append(
        f"  Info    : fps={info['fps']} total_episodes={info['total_episodes']} "
        f"total_frames={info['total_frames']} robot_type={info['robot_type']}"
    )
    obs = ds["observed"]
    lines.append(
        f"  Observed: episodes={obs['episodes']} frames={obs['frames']} shards={len(obs['shards'])}"
    )
    lines.append(
        f"  Result  : {'PASS' if sm.get('ok') else 'FAIL'}; "
        f"{sm['passed']} passed / {sm['failed']} failed "
        f"(pass rate {_fmt(sm['pass_rate'], 4)})"
    )
    lines.append("")
    if ds["errors"]:
        lines.append("Dataset errors:")
        for e in ds["errors"]:
            lines.append(f"  ERROR {e}")
    if ds["warnings"]:
        lines.append("Dataset warnings:")
        for w in ds["warnings"]:
            lines.append(f"  WARNING {w}")
    if obs["missing_info_features"]:
        lines.append("Missing info.json features: " + ", ".join(obs["missing_info_features"]))
    if obs["missing_required_columns"]:
        lines.append(
            "Missing required parquet columns: " + ", ".join(obs["missing_required_columns"])
        )
    lines.append("")

    fl = sm["frame_lengths"]
    lines.append("Frame lengths")
    lines.append(f"  Episodes: {fl['count']}; total frames: {fl['total_frames']}")
    lines.append(
        f"  min={fl['min']} max={fl['max']} mean={_fmt(fl['mean'], 2)} median={_fmt(fl['median'], 1)}"
    )
    lines.append("  distribution: " + (
        ", ".join(f"{k}: {v}" for k, v in fl["length_distribution"].items()) or "(none)"
    ))
    lines.append("")

    lines.append("Task forms")
    lines.append("  " + ", ".join(f"{k}={v}" for k, v in sm["task_forms"].items()))
    for text, count in sm["task_texts"].items():
        lines.append(f"  {count}x {text}")
    if sm.get("warning_reason_counts"):
        lines.append("Episode warnings")
        for reason, count in sm["warning_reason_counts"].items():
            lines.append(f"  {reason}: {count}")
    lines.append("")

    li = sm["lighting"]
    lines.append("Lighting (first frame)")
    lines.append(
        f"  eval range I {li['range']['intensity'][0]}-{li['range']['intensity'][1]} "
        f"T {li['range']['color_temperature'][0]}-{li['range']['color_temperature'][1]} K"
    )
    lines.append(
        f"  I min/max {_fmt(li['intensity_min'], 2)}..{_fmt(li['intensity_max'], 2)}; "
        f"T min/max {_fmt(li['color_temperature_min'], 2)}..{_fmt(li['color_temperature_max'], 2)}"
    )
    lines.append(
        f"  in_range={li['in_eval_range']} out_of_range={li['out_of_eval_range']} "
        f"missing_invalid={li['episodes_missing_or_invalid_lighting']}"
    )
    for i, rb in enumerate(li["intensity_bins"]):
        lines.append(
            f"  I {rb[0]:g}-{rb[1]:g}: " + " ".join(f"{v:4d}" for v in li["counts"][i])
        )
    lines.append("")

    lines.append("Object positions (first frame)")
    for obj, st in sm["object_positions"].items():
        lines.append(
            f"  {obj}: box x {st['eval_box']['x'][0]}-{st['eval_box']['x'][1]} "
            f"y {st['eval_box']['y'][0]}-{st['eval_box']['y'][1]}"
        )
        lines.append(
            f"    min/max x {_fmt(st['x_min'], 4)}..{_fmt(st['x_max'], 4)} "
            f"y {_fmt(st['y_min'], 4)}..{_fmt(st['y_max'], 4)} "
            f"z {_fmt(st['z_min'], 4)}..{_fmt(st['z_max'], 4)}"
        )
        lines.append(
            f"    in_box={st['in_eval_box']} out={st['out_of_eval_box']} "
            f"missing_invalid={st['episodes_missing_or_invalid_position']}"
        )
        for i, xb in enumerate(st["x_bins"]):
            lines.append(
                f"    x {xb[0]:g}-{xb[1]:g}: " + " ".join(f"{v:4d}" for v in st["counts"][i])
            )
    lines.append("")

    lines.append("Failures")
    if not report["failures"]:
        lines.append("  none")
    else:
        for item in report["failures"][:MAX_FAILURES_SHOWN]:
            warnings_text = (
                f" [warnings: {', '.join(item['warnings'])}]" if item.get("warnings") else ""
            )
            lines.append(
                f"  episode {item['episode_index']} (frames={item['frames']}): "
                + ", ".join(item["failures"])
                + warnings_text
            )
        if len(report["failures"]) > MAX_FAILURES_SHOWN:
            lines.append(
                f"  ... showing first {MAX_FAILURES_SHOWN} of {len(report['failures'])} failed episodes"
            )
    if sm["failure_reason_counts"]:
        lines.append("Failure reason counts:")
        for reason, count in sm["failure_reason_counts"].items():
            lines.append(f"  {reason}: {count}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", type=Path, help="LeRobot v3 dataset directory.")
    parser.add_argument("--json-out", type=Path, help="Write full JSON report to this path.")
    parser.add_argument(
        "--format",
        choices=("text", "markdown"),
        default="text",
        help="Stdout report format (default: text).",
    )
    args = parser.parse_args()

    report, exit_code = run_qc(args.dataset)
    if report is None:
        return exit_code

    json_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text, encoding="utf-8")

    if args.format == "markdown":
        print(render_markdown(report))
    else:
        print(render_text(report))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
