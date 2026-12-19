#!/usr/bin/env python3
"""Summarize ``scripts/rollout.py`` JSONL logs with Wilson CIs and McNemar tests.

Input format (see ``docs/rollout.md`` and
``packages/simulator/src/simulator/utils/rollout_log.py``):

* first non-empty line: ``{"type": "header", "version": 1, "seed": ..., ...}``
* then one episode per line:
  ``{"type": "episode", "episode": 0, "status": "succeeded" | "failed" | "aborted",
     "factors": {"object_position": {"blue_cup": [x, y, z], ...},
                 "lighting": {"rect_light": [intensity, color_temperature]}},
     "instruction": "..."}``

Only ``succeeded`` and ``failed`` episodes are counted (``aborted`` episodes are
reported separately and excluded from success rates, bins, and pairing).

Usage::

    python3 scripts/ops/eval_stats.py outputs/rollout/<run>.jsonl
    python3 scripts/ops/eval_stats.py log_a.jsonl log_b.jsonl --out-dir /tmp/stats
    python3 scripts/ops/eval_stats.py log.jsonl --json stats.json --markdown stats.md

The paired comparison requires two logs with the same header ``seed``,
``task``, ``eval_file``, and ``eval_sha256``; it aligns episodes by the logged
global episode index, requires matching factors for every paired episode, and
runs an exact two-sided binomial McNemar test on the discordant pairs.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROLLOUT_LOG_VERSION = 1
STATUSES = ("succeeded", "failed", "aborted")
REQUIRED_OBJECTS = ("blue_cup", "pink_cup")
Z_95 = 1.959963984540054

# Bin edges cover the public eval lighting range; values outside get an
# explicit "outside" bucket instead of being dropped.
# Each entry: (label, low, high, low_inclusive, high_inclusive)
INTENSITY_BINS: tuple[tuple[str, float, float, bool, bool], ...] = (
    ("[2500,3500)", 2500.0, 3500.0, True, False),
    ("[3500,4500)", 3500.0, 4500.0, True, False),
    ("[4500,5500)", 4500.0, 5500.0, True, False),
    ("[5500,6500)", 5500.0, 6500.0, True, False),
    ("[6500,8000]", 6500.0, 8000.0, True, True),
)
COLOR_TEMPERATURE_BINS: tuple[tuple[str, float, float, bool, bool], ...] = (
    ("[3000,4000)", 3000.0, 4000.0, True, False),
    ("[4000,5500)", 4000.0, 5500.0, True, False),
    ("[5500,6500]", 5500.0, 6500.0, True, True),
)
OUTSIDE_LABEL = "outside"

# Public-eval position boxes; used as the 4x4 grid extent for position bins.
# blue base (8.90, 6.48) +/-0.10, pink base (9.10, 6.48) +/-0.10.
POSITION_BOXES: dict[str, dict[str, tuple[float, float]]] = {
    "blue_cup": {"x": (8.80, 9.00), "y": (6.38, 6.58)},
    "pink_cup": {"x": (9.00, 9.20), "y": (6.38, 6.58)},
}


class StatsError(ValueError):
    """The rollout log or comparison request is invalid."""


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _vector(value: Any, width: int, where: str) -> list[float]:
    if not isinstance(value, list) or len(value) != width:
        raise StatsError(f"{where}: expected a list of {width} numbers, got {value!r}")
    if not all(_is_number(x) for x in value):
        raise StatsError(f"{where}: expected {width} finite numbers, got {value!r}")
    return [float(x) for x in value]


def _bin_entry(
    label: str,
    low: float | None,
    high: float | None,
    low_inclusive: bool,
    high_inclusive: bool,
    counts: dict[str, list[int]],
) -> dict[str, Any]:
    succeeded, count = counts.get(label, [0, 0])
    entry: dict[str, Any] = {
        "label": label,
        "low": low,
        "high": high,
        "low_inclusive": low_inclusive,
        "high_inclusive": high_inclusive,
    }
    entry.update(_success_summary(succeeded, count))
    return entry


def _classify(value: float, bins: tuple[tuple[str, float, float, bool, bool], ...]) -> str:
    for label, low, high, low_inclusive, high_inclusive in bins:
        above_low = value >= low if low_inclusive else value > low
        below_high = value <= high if high_inclusive else value < high
        if above_low and below_high:
            return label
    return OUTSIDE_LABEL


def wilson_ci(successes: int, n: int, z: float = Z_95) -> dict[str, float] | None:
    """95% Wilson score interval for ``successes / n``; ``None`` when ``n == 0``."""
    if n <= 0:
        return None
    if successes < 0 or successes > n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return {"low": max(0.0, center - half), "high": min(1.0, center + half)}


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (binomial test, p=0.5) for b and c discordant pairs."""
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be >= 0, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, (2 * tail) / (2**n))


def _success_summary(succeeded: int, count: int) -> dict[str, Any]:
    return {
        "count": count,
        "succeeded": succeeded,
        "failed": count - succeeded,
        "success_rate": (succeeded / count) if count else None,
        "ci95": wilson_ci(succeeded, count),
    }


def load_rollout_log(path: str | Path) -> dict[str, Any]:
    """Parse and validate a rollout JSONL log, returning header and normalized runs."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise StatsError(f"{path}: file not found") from None
    except OSError as exc:
        raise StatsError(f"{path}: cannot read file: {exc}") from None

    parsed: list[tuple[int, dict[str, Any]]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise StatsError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from None
        if not isinstance(record, dict):
            raise StatsError(f"{path}:{line_no}: expected a JSON object")
        parsed.append((line_no, record))

    if not parsed:
        raise StatsError(f"{path}: empty log (missing rollout header)")

    header_line, header = parsed[0]
    if header.get("type") != "header":
        raise StatsError(
            f"{path}:{header_line}: first non-empty line must be the rollout header (type='header')"
        )
    if header.get("version") != ROLLOUT_LOG_VERSION:
        raise StatsError(
            f"{path}:{header_line}: header version {header.get('version')!r}, "
            f"expected {ROLLOUT_LOG_VERSION}"
        )
    if "seed" not in header:
        raise StatsError(f"{path}:{header_line}: header is missing required field 'seed'")
    if not _is_int(header["seed"]):
        raise StatsError(
            f"{path}:{header_line}: header 'seed' must be an integer, got {header['seed']!r}"
        )

    runs: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    expected_positions: set[str] | None = None
    expected_lights: set[str] | None = None

    for line_no, record in parsed[1:]:
        where = f"{path}:{line_no}"
        if record.get("type") != "episode":
            raise StatsError(f"{where}: expected record type 'episode', got {record.get('type')!r}")

        index = record.get("episode")
        if not _is_int(index):
            raise StatsError(f"{where}: episode index must be an integer, got {index!r}")
        if index in seen_indices:
            raise StatsError(f"{where}: duplicate episode index {index}")
        seen_indices.add(index)

        status = record.get("status")
        if status not in STATUSES:
            raise StatsError(
                f"{where}: episode {index} has invalid status {status!r}; "
                f"expected one of {', '.join(STATUSES)}"
            )

        factors = record.get("factors")
        if not isinstance(factors, dict):
            raise StatsError(f"{where}: episode {index} is missing object field 'factors'")

        positions_raw = factors.get("object_position")
        if not isinstance(positions_raw, dict):
            raise StatsError(
                f"{where}: episode {index} is missing 'factors.object_position' mapping"
            )
        for name in REQUIRED_OBJECTS:
            if name not in positions_raw:
                raise StatsError(
                    f"{where}: episode {index} is missing 'factors.object_position.{name}'"
                )
        positions: dict[str, list[float]] = {}
        for name, value in positions_raw.items():
            positions[str(name)] = _vector(
                value, 3, f"{where}: episode {index} factors.object_position.{name}"
            )
        pos_names = set(positions)
        if expected_positions is None:
            expected_positions = pos_names
        elif pos_names != expected_positions:
            raise StatsError(
                f"{where}: episode {index} object_position keys {sorted(pos_names)} "
                f"differ from episode {runs[0]['episode']} keys {sorted(expected_positions)}"
            )

        lighting_raw = factors.get("lighting")
        if not isinstance(lighting_raw, dict):
            raise StatsError(f"{where}: episode {index} is missing 'factors.lighting' mapping")
        if not lighting_raw:
            raise StatsError(f"{where}: episode {index} has an empty 'factors.lighting' mapping")
        lighting: dict[str, list[float]] = {}
        for name, value in lighting_raw.items():
            lighting[str(name)] = _vector(
                value, 2, f"{where}: episode {index} factors.lighting.{name}"
            )
        light_names = set(lighting)
        if expected_lights is None:
            expected_lights = light_names
        elif light_names != expected_lights:
            raise StatsError(
                f"{where}: episode {index} lighting keys {sorted(light_names)} "
                f"differ from episode {runs[0]['episode']} keys {sorted(expected_lights)}"
            )

        instruction = record.get("instruction")
        if instruction is not None and not isinstance(instruction, str):
            raise StatsError(
                f"{where}: episode {index} 'instruction' must be a string, got {instruction!r}"
            )

        runs.append(
            {
                "episode": index,
                "line": line_no,
                "status": status,
                "finished": status != "aborted",
                "succeeded": status == "succeeded",
                "factors": factors,
                "object_position": positions,
                "lighting": lighting,
                "instruction": instruction,
            }
        )

    return {"path": str(path), "header": header, "runs": runs}


def _bin_lighting_dimension(
    finished: list[dict[str, Any]],
    light_name: str,
    component: int,
    bins: tuple[tuple[str, float, float, bool, bool], ...],
) -> list[dict[str, Any]]:
    counts: dict[str, list[int]] = {label: [0, 0] for label, *_ in bins}
    counts[OUTSIDE_LABEL] = [0, 0]
    for run in finished:
        value = run["lighting"][light_name][component]
        label = _classify(value, bins)
        counts[label][0] += int(run["succeeded"])
        counts[label][1] += 1
    entries = [
        _bin_entry(label, low, high, low_inc, high_inc, counts)
        for label, low, high, low_inc, high_inc in bins
    ]
    entries.append(_bin_entry(OUTSIDE_LABEL, None, None, False, False, counts))
    return entries


def _joint_lighting_bins(
    finished: list[dict[str, Any]], light_name: str
) -> list[dict[str, Any]]:
    intensity_order = [label for label, *_ in INTENSITY_BINS] + [OUTSIDE_LABEL]
    temperature_order = [label for label, *_ in COLOR_TEMPERATURE_BINS] + [OUTSIDE_LABEL]
    counts: dict[tuple[str, str], list[int]] = {}
    for run in finished:
        intensity, temperature = run["lighting"][light_name]
        i_label = _classify(intensity, INTENSITY_BINS)
        t_label = _classify(temperature, COLOR_TEMPERATURE_BINS)
        bucket = counts.setdefault((i_label, t_label), [0, 0])
        bucket[0] += int(run["succeeded"])
        bucket[1] += 1
    result = []
    for i_label in intensity_order:
        for t_label in temperature_order:
            if (i_label, t_label) not in counts:
                continue
            succeeded, count = counts[(i_label, t_label)]
            entry: dict[str, Any] = {
                "intensity_bin": i_label,
                "color_temperature_bin": t_label,
            }
            entry.update(_success_summary(succeeded, count))
            result.append(entry)
    return result


def analyze_lighting(
    finished: list[dict[str, Any]], light_names: list[str]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for light_name in light_names:
        result[light_name] = {
            "intensity": _bin_lighting_dimension(
                finished, light_name, 0, INTENSITY_BINS
            ),
            "color_temperature": _bin_lighting_dimension(
                finished, light_name, 1, COLOR_TEMPERATURE_BINS
            ),
            "joint": _joint_lighting_bins(finished, light_name),
        }
    return result


def _edges(low: float, high: float, grid: int) -> list[float]:
    return [low + (high - low) * i / grid for i in range(grid + 1)]


def _interval_label(low: float, high: float, high_inclusive: bool) -> str:
    close = "]" if high_inclusive else ")"
    return f"[{low:.3f},{high:.3f}{close}"


def _numbers_close(a: int | float, b: int | float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def _first_factor_difference(a: Any, b: Any, path: str) -> str | None:
    """Return a readable description of the first factor mismatch, or ``None``."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return (
                f"{path}: keys differ (A={sorted(a)}, B={sorted(b)})"
            )
        for key in sorted(a):
            diff = _first_factor_difference(a[key], b[key], f"{path}.{key}")
            if diff is not None:
                return diff
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: lengths differ (A={len(a)}, B={len(b)})"
        for index, (left, right) in enumerate(zip(a, b)):
            diff = _first_factor_difference(left, right, f"{path}[{index}]")
            if diff is not None:
                return diff
        return None
    if (
        isinstance(a, (int, float))
        and not isinstance(a, bool)
        and isinstance(b, (int, float))
        and not isinstance(b, bool)
    ):
        if not _numbers_close(a, b):
            return f"{path}: A={a!r} != B={b!r}"
        return None
    if a != b:
        return f"{path}: A={a!r} != B={b!r}"
    return None


def _axis_cell_index(value: float, low: float, high: float, grid: int) -> int:
    if value == high:
        return grid - 1
    scaled = (value - low) / (high - low) * grid
    nearest = round(scaled)
    if abs(scaled - nearest) <= 1e-9:
        index = int(nearest)
    else:
        index = math.floor(scaled)
    return min(grid - 1, max(0, index))


def _position_cell_index(
    x: float, y: float, x_range: tuple[float, float], y_range: tuple[float, float], grid: int
) -> tuple[int, int] | None:
    x_lo, x_hi = x_range
    y_lo, y_hi = y_range
    if x < x_lo or x > x_hi or y < y_lo or y > y_hi:
        return None
    return (
        _axis_cell_index(x, x_lo, x_hi, grid),
        _axis_cell_index(y, y_lo, y_hi, grid),
    )


def analyze_positions(
    finished: list[dict[str, Any]], grid: int
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for obj in REQUIRED_OBJECTS:
        box = POSITION_BOXES[obj]
        x_range = box["x"]
        y_range = box["y"]
        x_edges = _edges(x_range[0], x_range[1], grid)
        y_edges = _edges(y_range[0], y_range[1], grid)
        counts: dict[tuple[int, int] | None, list[int]] = {}
        for run in finished:
            x, y, _z = run["object_position"][obj]
            cell = _position_cell_index(x, y, x_range, y_range, grid)
            bucket = counts.setdefault(cell, [0, 0])
            bucket[0] += int(run["succeeded"])
            bucket[1] += 1

        bins: list[dict[str, Any]] = []
        for ix in range(grid):
            for iy in range(grid):
                succeeded, count = counts.get((ix, iy), [0, 0])
                x_high_inclusive = ix == grid - 1
                y_high_inclusive = iy == grid - 1
                entry: dict[str, Any] = {
                    "label": (
                        f"x{_interval_label(x_edges[ix], x_edges[ix + 1], x_high_inclusive)}/"
                        f"y{_interval_label(y_edges[iy], y_edges[iy + 1], y_high_inclusive)}"
                    ),
                    "ix": ix,
                    "iy": iy,
                    "x_range": [x_edges[ix], x_edges[ix + 1]],
                    "y_range": [y_edges[iy], y_edges[iy + 1]],
                    "x_high_inclusive": x_high_inclusive,
                    "y_high_inclusive": y_high_inclusive,
                }
                entry.update(_success_summary(succeeded, count))
                bins.append(entry)
        succeeded, count = counts.get(None, [0, 0])
        outside: dict[str, Any] = {
            "label": OUTSIDE_LABEL,
            "ix": None,
            "iy": None,
            "x_range": None,
            "y_range": None,
            "x_high_inclusive": None,
            "y_high_inclusive": None,
        }
        outside.update(_success_summary(succeeded, count))
        bins.append(outside)

        result[obj] = {
            "grid": grid,
            "x_range": [x_range[0], x_range[1]],
            "y_range": [y_range[0], y_range[1]],
            "x_edges": x_edges,
            "y_edges": y_edges,
            "bins": bins,
        }
    return result


def analyze_run(log: dict[str, Any], label: str, grid: int) -> dict[str, Any]:
    runs = log["runs"]
    finished = [run for run in runs if run["finished"]]
    succeeded = sum(int(run["succeeded"]) for run in finished)
    statuses = {status: 0 for status in STATUSES}
    for run in runs:
        statuses[run["status"]] += 1

    light_names = sorted(log["runs"][0]["lighting"]) if runs else ["rect_light"]
    overall: dict[str, Any] = {
        "total": len(runs),
        "finished": len(finished),
        "succeeded": succeeded,
        "failed": len(finished) - succeeded,
        "aborted": statuses["aborted"],
        "success_rate": (succeeded / len(finished)) if finished else None,
        "ci95": wilson_ci(succeeded, len(finished)),
    }
    return {
        "label": label,
        "path": log["path"],
        "header": log["header"],
        "overall": overall,
        "statuses": statuses,
        "lighting_bins": analyze_lighting(finished, light_names),
        "position_bins": analyze_positions(finished, grid),
    }


def compare_logs(
    log_a: dict[str, Any],
    log_b: dict[str, Any],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    header_a = log_a["header"]
    header_b = log_b["header"]
    seed_a = header_a["seed"]
    seed_b = header_b["seed"]
    if seed_a != seed_b:
        raise StatsError(
            "paired comparison requires the same header seed/index sequence; "
            f"got {label_a} seed={seed_a} and {label_b} seed={seed_b}"
        )

    header_fields = ("task", "eval_file", "eval_sha256")
    for field in header_fields:
        missing = [
            label
            for label, header in ((label_a, header_a), (label_b, header_b))
            if field not in header or header[field] is None
        ]
        if missing:
            raise StatsError(
                f"paired comparison requires header field {field!r} in both logs; "
                f"missing in {', '.join(missing)}"
            )
        if header_a[field] != header_b[field]:
            raise StatsError(
                f"paired comparison requires matching header {field!r}; "
                f"got {label_a}={header_a[field]!r} and {label_b}={header_b[field]!r}"
            )

    finished_runs_a = {r["episode"]: r for r in log_a["runs"] if r["finished"]}
    finished_runs_b = {r["episode"]: r for r in log_b["runs"] if r["finished"]}
    common = sorted(set(finished_runs_a) & set(finished_runs_b))
    only_a = sorted(set(finished_runs_a) - set(finished_runs_b))
    only_b = sorted(set(finished_runs_b) - set(finished_runs_a))
    if not common:
        raise StatsError(
            "paired comparison requires at least one common finished episode index; "
            f"got none between {label_a} and {label_b}"
        )

    for index in common:
        difference = _first_factor_difference(
            finished_runs_a[index]["factors"],
            finished_runs_b[index]["factors"],
            "factors",
        )
        if difference is not None:
            raise StatsError(
                f"paired comparison episode {index} factors differ ({difference}); "
                "logs with the same seed but different eval/randomization settings "
                "cannot be paired"
            )

    finished_a = {i: r["succeeded"] for i, r in finished_runs_a.items()}
    finished_b = {i: r["succeeded"] for i, r in finished_runs_b.items()}

    both_succeeded = sum(1 for i in common if finished_a[i] and finished_b[i])
    a_only = sum(1 for i in common if finished_a[i] and not finished_b[i])
    b_only = sum(1 for i in common if not finished_a[i] and finished_b[i])
    both_failed = sum(1 for i in common if not finished_a[i] and not finished_b[i])

    paired_a_successes = both_succeeded + a_only
    paired_b_successes = both_succeeded + b_only
    n = len(common)
    p_value = mcnemar_exact_p(a_only, b_only)
    return {
        "seed": seed_a,
        "labels": [label_a, label_b],
        "n_paired": n,
        "unpaired": {"only_in_a": only_a, "only_in_b": only_b},
        "paired_success_rate": {
            "a": _success_summary(paired_a_successes, n),
            "b": _success_summary(paired_b_successes, n),
        },
        "contingency": {
            "both_succeeded": both_succeeded,
            "a_succeeded_b_failed": a_only,
            "a_failed_b_succeeded": b_only,
            "both_failed": both_failed,
        },
        "discordant_pairs": {
            "b": a_only,
            "c": b_only,
            "total": a_only + b_only,
        },
        "mcnemar": {
            "test": "exact two-sided binomial McNemar test",
            "p_value": p_value,
        },
    }


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fmt_ci(ci: dict[str, float] | None) -> str:
    if ci is None:
        return "n/a"
    return f"[{ci['low'] * 100:.1f}%, {ci['high'] * 100:.1f}%]"


def _fmt_p(value: float) -> str:
    return f"{value:.6g}"


def _md_summary_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Bin | Episodes | Succeeded | Success rate | 95% Wilson CI |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['count']} | {row['succeeded']} | "
            f"{_fmt_rate(row['success_rate'])} | {_fmt_ci(row['ci95'])} |"
        )
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = ["# Rollout evaluation statistics", ""]
    lines.append(
        "Success rates use finished episodes (`succeeded` + `failed`) as the denominator; "
        "`aborted` episodes are listed separately and excluded from rates, bins, and pairing. "
        "Intervals are 95% Wilson score intervals."
    )
    lines.append("")

    lines.extend(["## Runs", ""])
    lines.extend(
        [
            "| Run | Path | Task | Seed | Num envs | Eval file |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for run in report["runs"]:
        header = run["header"]
        lines.append(
            f"| {run['label']} | `{run['path']}` | {header.get('task', 'n/a')} | "
            f"{header.get('seed', 'n/a')} | {header.get('num_envs', 'n/a')} | "
            f"`{header.get('eval_file', 'n/a')}` |"
        )
    lines.append("")

    lines.extend(["## Overall success", ""])
    lines.extend(
        [
            "| Run | Total | Finished | Succeeded | Failed | Aborted | Success rate | 95% Wilson CI |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for run in report["runs"]:
        overall = run["overall"]
        lines.append(
            f"| {run['label']} | {overall['total']} | {overall['finished']} | "
            f"{overall['succeeded']} | {overall['failed']} | {overall['aborted']} | "
            f"{_fmt_rate(overall['success_rate'])} | {_fmt_ci(overall['ci95'])} |"
        )
    lines.append("")

    lines.extend(["## Status distribution", ""])
    lines.extend(
        [
            "| Run | succeeded | failed | aborted |",
            "|---|---:|---:|---:|",
        ]
    )
    for run in report["runs"]:
        statuses = run["statuses"]
        lines.append(
            f"| {run['label']} | {statuses['succeeded']} | {statuses['failed']} | "
            f"{statuses['aborted']} |"
        )
    lines.append("")

    if report["runs"]:
        lines.extend(["## Bins by run", ""])
    for run in report["runs"]:
        lines.extend([f"### Run: {run['label']}", ""])

        lines.extend(["#### Lighting bins", ""])
        for light_name, bins in run["lighting_bins"].items():
            lines.extend([f"**Light `{light_name}` — intensity (marginal)**", ""])
            intensity_rows = bins["intensity"]
            nonempty = [row for row in intensity_rows if row["count"] > 0]
            if nonempty:
                lines.extend(_md_summary_table(nonempty))
            else:
                lines.append("_No finished episodes._")
            empty_labels = [row["label"] for row in intensity_rows if row["count"] == 0]
            if empty_labels:
                lines.extend(["", f"Empty bins (0 finished episodes): {', '.join(empty_labels)}"])
            lines.append("")

            lines.extend(
                [f"**Light `{light_name}` — color temperature (marginal)**", ""]
            )
            temp_rows = bins["color_temperature"]
            nonempty = [row for row in temp_rows if row["count"] > 0]
            if nonempty:
                lines.extend(_md_summary_table(nonempty))
            else:
                lines.append("_No finished episodes._")
            empty_labels = [row["label"] for row in temp_rows if row["count"] == 0]
            if empty_labels:
                lines.extend(["", f"Empty bins (0 finished episodes): {', '.join(empty_labels)}"])
            lines.append("")

            lines.extend(
                [f"**Light `{light_name}` — intensity × color temperature (occupied)**", ""]
            )
            joint_rows = bins["joint"]
            if joint_rows:
                lines.extend(
                    [
                        "| Intensity bin | Color temp bin | Episodes | Succeeded | Success rate | 95% Wilson CI |",
                        "|---|---|---:|---:|---:|---|",
                    ]
                )
                for row in joint_rows:
                    lines.append(
                        f"| {row['intensity_bin']} | {row['color_temperature_bin']} | "
                        f"{row['count']} | {row['succeeded']} | "
                        f"{_fmt_rate(row['success_rate'])} | {_fmt_ci(row['ci95'])} |"
                    )
            else:
                lines.append("_No finished episodes._")
            lines.append("")

        lines.extend(["#### Object position bins", ""])
        for obj, pos_info in run["position_bins"].items():
            x_range = pos_info["x_range"]
            y_range = pos_info["y_range"]
            grid = pos_info["grid"]
            lines.extend(
                [
                    f"**`{obj}` — {grid}×{grid} grid over x[{x_range[0]:.2f}, {x_range[1]:.2f}], "
                    f"y[{y_range[0]:.2f}, {y_range[1]:.2f}]**",
                    "",
                ]
            )
            nonempty = [row for row in pos_info["bins"] if row["count"] > 0]
            if nonempty:
                lines.extend(
                    [
                        "| Cell | x range | y range | Episodes | Succeeded | Success rate | 95% Wilson CI |",
                        "|---|---|---|---:|---:|---:|---|",
                    ]
                )
                for row in nonempty:
                    if row["label"] == OUTSIDE_LABEL:
                        lines.append(
                            f"| outside | — | — | {row['count']} | {row['succeeded']} | "
                            f"{_fmt_rate(row['success_rate'])} | {_fmt_ci(row['ci95'])} |"
                        )
                    else:
                        x_interval = (
                            f"[{row['x_range'][0]:.3f}, {row['x_range'][1]:.3f}"
                            f"{']' if row.get('x_high_inclusive') else ')'}"
                        )
                        y_interval = (
                            f"[{row['y_range'][0]:.3f}, {row['y_range'][1]:.3f}"
                            f"{']' if row.get('y_high_inclusive') else ')'}"
                        )
                        lines.append(
                            f"| ({row['ix']},{row['iy']}) | {x_interval} | "
                            f"{y_interval} | "
                            f"{row['count']} | {row['succeeded']} | "
                            f"{_fmt_rate(row['success_rate'])} | {_fmt_ci(row['ci95'])} |"
                        )
            else:
                lines.append("_No finished episodes._")
            empty_cells = sum(
                1
                for row in pos_info["bins"]
                if row["label"] != OUTSIDE_LABEL and row["count"] == 0
            )
            lines.extend(
                [
                    "",
                    f"Grid cells with 0 finished episodes: {empty_cells}/{grid * grid}.",
                ]
            )
            lines.append("")

    comparison = report.get("comparison")
    lines.extend(["## Paired comparison", ""])
    if comparison is None:
        lines.append("Run a second log together with the first to get a paired McNemar comparison.")
        lines.append("")
    else:
        a_label, b_label = comparison["labels"]
        contingency = comparison["contingency"]
        paired_rate = comparison["paired_success_rate"]
        lines.extend(
            [
                f"- Logs: `{a_label}` (A) vs `{b_label}` (B), same seed `{comparison['seed']}`.",
                f"- Paired finished episodes: {comparison['n_paired']}.",
                f"- Paired success rates: A {_fmt_rate(paired_rate['a']['success_rate'])} "
                f"{_fmt_ci(paired_rate['a']['ci95'])}; B "
                f"{_fmt_rate(paired_rate['b']['success_rate'])} "
                f"{_fmt_ci(paired_rate['b']['ci95'])}.",
                "",
                "| | B succeeded | B failed |",
                "|---|---:|---:|",
                f"| A succeeded | {contingency['both_succeeded']} | {contingency['a_succeeded_b_failed']} |",
                f"| A failed | {contingency['a_failed_b_succeeded']} | {contingency['both_failed']} |",
                "",
                f"- Discordant pairs: b = {contingency['a_succeeded_b_failed']}, "
                f"c = {contingency['a_failed_b_succeeded']} "
                f"(total {comparison['discordant_pairs']['total']}).",
                f"- McNemar exact two-sided p-value: {_fmt_p(comparison['mcnemar']['p_value'])}.",
            ]
        )
        only_a = comparison["unpaired"]["only_in_a"]
        only_b = comparison["unpaired"]["only_in_b"]
        if only_a or only_b:
            lines.append(
                f"- Unpaired finished episode indices: only in A = {only_a}, only in B = {only_b}."
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_report(paths: list[str], labels: list[str], grid: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    logs = [load_rollout_log(path) for path in paths]
    runs = [analyze_run(log, label, grid) for log, label in zip(logs, labels)]
    comparison = None
    if len(logs) == 2:
        comparison = compare_logs(logs[0], logs[1], labels[0], labels[1])
    report: dict[str, Any] = {
        "tool": "scripts/ops/eval_stats.py",
        "log_format_version": ROLLOUT_LOG_VERSION,
        "bin_definitions": {
            "lighting": {
                "intensity": [
                    {
                        "label": label,
                        "low": low,
                        "high": high,
                        "low_inclusive": low_inc,
                        "high_inclusive": high_inc,
                    }
                    for label, low, high, low_inc, high_inc in INTENSITY_BINS
                ],
                "color_temperature": [
                    {
                        "label": label,
                        "low": low,
                        "high": high,
                        "low_inclusive": low_inc,
                        "high_inclusive": high_inc,
                    }
                    for label, low, high, low_inc, high_inc in COLOR_TEMPERATURE_BINS
                ],
                "outside_label": OUTSIDE_LABEL,
            },
            "position": {
                "grid": grid,
                "boxes": {
                    name: {"x": list(box["x"]), "y": list(box["y"])}
                    for name, box in POSITION_BOXES.items()
                },
                "outside_label": OUTSIDE_LABEL,
            },
        },
        "runs": runs,
        "comparison": comparison,
    }
    return report, logs


def _default_labels(paths: list[str]) -> list[str]:
    labels: list[str] = []
    used: dict[str, int] = {}
    for path in paths:
        base = Path(path).stem or "log"
        count = used.get(base, 0) + 1
        used[base] = count
        labels.append(base if count == 1 else f"{base}_{count}")
    return labels


def _write_text(path: str, content: str) -> None:
    if path == "-":
        sys.stdout.write(content)
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize rollout JSONL logs (overall success, status counts, lighting/position "
            "bins with Wilson 95% CIs, and optional paired exact McNemar comparison)."
        )
    )
    parser.add_argument(
        "logs",
        nargs="+",
        help="One rollout JSONL log, or two logs for a same-seed paired comparison.",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        help="Write JSON report to PATH ('-' for stdout).",
    )
    parser.add_argument(
        "--markdown",
        metavar="PATH",
        help="Write Markdown report to PATH ('-' for stdout).",
    )
    parser.add_argument(
        "--out-dir",
        metavar="DIR",
        help="Write eval_stats.md and eval_stats.json into DIR.",
    )
    parser.add_argument(
        "--position-grid",
        type=int,
        default=4,
        help="Grid cells per axis for object-position bins (default: 4; 4x4 over eval boxes).",
    )
    args = parser.parse_args(argv)

    if len(args.logs) not in (1, 2):
        parser.error("provide exactly one rollout log, or two logs for paired comparison")
    if args.position_grid < 1:
        parser.error("--position-grid must be >= 1")
    if args.out_dir and (args.json or args.markdown):
        parser.error("use either --out-dir or --json/--markdown, not both")
    if args.json == "-" and args.markdown == "-":
        parser.error("--json - and --markdown - cannot both write to stdout")
    if args.json and args.markdown and args.json != "-" and args.markdown != "-":
        if Path(args.json).resolve() == Path(args.markdown).resolve():
            parser.error("--json and --markdown must not point to the same path")

    labels = _default_labels(args.logs)
    try:
        report, _logs = build_report(args.logs, labels, args.position_grid)
    except StatsError as exc:
        print(f"eval_stats.py: error: {exc}", file=sys.stderr)
        return 2

    json_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    markdown_text = render_markdown(report)

    try:
        if args.out_dir:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "eval_stats.md").write_text(markdown_text, encoding="utf-8")
            (out_dir / "eval_stats.json").write_text(json_text, encoding="utf-8")
            print(f"wrote {out_dir / 'eval_stats.md'} and {out_dir / 'eval_stats.json'}")
        elif args.json or args.markdown:
            if args.json:
                _write_text(args.json, json_text)
            if args.markdown:
                _write_text(args.markdown, markdown_text)
        else:
            sys.stdout.write(markdown_text)
    except OSError as exc:
        print(f"eval_stats.py: error: cannot write output: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
