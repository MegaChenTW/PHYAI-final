#!/usr/bin/env python3
"""Summarize Cup Stacking per-attempt JSONL logs (scripts/datagen/generate.py --attempt_log).

Reads one or more JSONL files. Each line is one env attempt with fields:
task_id, seed, round_index, env_id, task_text, object_position, lighting,
success, reason, phase_at_end, step_count, recorded.

Reports total attempts and success rate, reason distribution, lighting
coverage on a 4x4 grid over evaluation intensity 2500-8000 / color
temperature 3000-6500 K, and blue/pink cup position coverage on 4x4 grids
over the evaluation boxes (blue x 8.80-9.00/y 6.38-6.58, pink x 9.00-9.20/y
6.38-6.58). Malformed lines, invalid rows and missing fields are counted and
reported rather than silently dropped.

Usage:
  python scripts/ops/analyze_attempt_log.py att1.jsonl [att2.jsonl ...] \
      [--json-out summary.json] [--md-out summary.md] \
      [--format both|json|markdown] [--strict]

Exit codes: 0 ok; 1 no valid attempts (or --strict with data-quality issues);
2 an input file could not be read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

INTENSITY_RANGE = (2500.0, 8000.0)
TEMP_RANGE = (3000.0, 6500.0)
LIGHT_BINS = (4, 4)

POSITION_AREAS = {
    "blue_cup": {"x": (8.80, 9.00), "y": (6.38, 6.58)},
    "pink_cup": {"x": (9.00, 9.20), "y": (6.38, 6.58)},
}
POSITION_BINS = (4, 4)

KNOWN_FIELDS = (
    "task_id",
    "seed",
    "round_index",
    "env_id",
    "task_text",
    "object_position",
    "lighting",
    "success",
    "reason",
    "phase_at_end",
    "step_count",
    "recorded",
)


def _decimal(value: float) -> Decimal:
    """Match store coverage: Decimal(str(value)), free of binary float noise."""
    return Decimal(str(float(value)))


def _cell_edge_dec(lo: Decimal, hi: Decimal, n: int, i: int) -> Decimal:
    return hi if i == n else lo + i * (hi - lo) / n


def make_bins(lo: float, hi: float, n: int) -> list[list[float]]:
    """n equal bins over [lo, hi], last edge exactly hi."""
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


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _lighting_pair(row: dict[str, Any]) -> tuple[float, float] | None:
    lighting = row.get("lighting")
    if not isinstance(lighting, dict):
        return None
    pair = lighting.get("rect_light")
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return None
    intensity = _finite_number(pair[0])
    temp = _finite_number(pair[1])
    if intensity is None or temp is None:
        return None
    return intensity, temp


def _position_xy(row: dict[str, Any], obj: str) -> tuple[float, float] | None:
    positions = row.get("object_position")
    if not isinstance(positions, dict):
        return None
    value = positions.get(obj)
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    x = _finite_number(value[0])
    y = _finite_number(value[1])
    if x is None or y is None:
        return None
    return x, y


def _init_grid(n_rows: int, n_cols: int) -> list[list[int]]:
    return [[0 for _ in range(n_cols)] for _ in range(n_rows)]


def _add_grid_count(grid: list[list[int]], row: int | None, col: int | None) -> None:
    if row is None or col is None:
        return
    grid[row][col] += 1


def _hashable_preview(text: str, limit: int = 100) -> str:
    one_line = text.replace("\n", "\\n")
    return one_line if len(one_line) <= limit else one_line[: limit - 3] + "..."


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token}")


def _first_nonfinite_path(value: Any, path: str = "") -> str | None:
    if isinstance(value, float):
        return (path or "<root>") if not math.isfinite(value) else None
    if isinstance(value, dict):
        for key, item in value.items():
            found = _first_nonfinite_path(item, f"{path}.{key}" if path else str(key))
            if found:
                return found
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found = _first_nonfinite_path(item, f"{path}[{index}]")
            if found:
                return found
    return None


def analyze(files: list[Path]) -> dict[str, Any]:
    file_errors: list[dict[str, Any]] = []
    malformed_lines: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    missing_field_counts: Counter[str] = Counter()
    null_field_counts: Counter[str] = Counter()
    rows_with_missing_fields = 0
    per_file: list[dict[str, Any]] = []

    valid_rows: list[dict[str, Any]] = []

    for path in files:
        if not path.is_file():
            file_errors.append({"file": str(path), "error": "file not found"})
            continue
        n_lines = 0
        n_blank = 0
        n_bad = 0
        n_invalid = 0
        n_valid = 0
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            file_errors.append({"file": str(path), "error": f"cannot read: {exc}"})
            continue

        for line_no, raw_line in enumerate(raw_bytes.splitlines(), start=1):
            n_lines += 1
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                n_bad += 1
                preview = _hashable_preview(raw_line.decode("utf-8", errors="replace"))
                malformed_lines.append(
                    {
                        "file": str(path),
                        "line": line_no,
                        "error": f"invalid UTF-8: {exc.reason} at byte {exc.start}",
                        "preview": preview,
                    }
                )
                continue
            if not line.strip():
                n_blank += 1
                continue
            try:
                row = json.loads(line, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                n_bad += 1
                malformed_lines.append(
                    {
                        "file": str(path),
                        "line": line_no,
                        "error": f"invalid JSON: {exc.msg}",
                        "preview": _hashable_preview(line),
                    }
                )
                continue
            except ValueError as exc:
                n_bad += 1
                malformed_lines.append(
                    {
                        "file": str(path),
                        "line": line_no,
                        "error": f"invalid JSON: {exc}",
                        "preview": _hashable_preview(line),
                    }
                )
                continue
            if not isinstance(row, dict):
                n_bad += 1
                malformed_lines.append(
                    {
                        "file": str(path),
                        "line": line_no,
                        "error": f"expected JSON object, got {type(row).__name__}",
                        "preview": _hashable_preview(line),
                    }
                )
                continue
            nonfinite_path = _first_nonfinite_path(row)
            if nonfinite_path is not None:
                n_bad += 1
                malformed_lines.append(
                    {
                        "file": str(path),
                        "line": line_no,
                        "error": f"non-finite numeric value at {nonfinite_path}",
                        "preview": _hashable_preview(line),
                    }
                )
                continue

            success = row.get("success")
            if not isinstance(success, bool):
                n_invalid += 1
                invalid_rows.append(
                    {
                        "file": str(path),
                        "line": line_no,
                        "error": "'success' is missing or not a boolean",
                    }
                )
                continue

            row_missing = [field for field in KNOWN_FIELDS if field not in row]
            for field in row_missing:
                missing_field_counts[field] += 1
            row_nulls = [field for field in KNOWN_FIELDS if field in row and row[field] is None]
            for field in row_nulls:
                null_field_counts[field] += 1
            if row_missing or row_nulls:
                rows_with_missing_fields += 1

            valid_rows.append(row)
            n_valid += 1

        per_file.append(
            {
                "file": str(path),
                "lines": n_lines,
                "blank_lines": n_blank,
                "valid_attempts": n_valid,
                "malformed_lines": n_bad,
                "invalid_rows": n_invalid,
            }
        )

    total = len(valid_rows)
    successes = sum(1 for row in valid_rows if row.get("success") is True)
    failures = total - successes
    success_rate = (successes / total) if total else None

    reason_counts: Counter[str] = Counter()
    recorded_count = 0
    for row in valid_rows:
        reason = row.get("reason")
        if isinstance(reason, str) and reason:
            reason_counts[reason] += 1
        elif "reason" in row and row["reason"] is not None:
            reason_counts["<invalid>"] += 1
        else:
            reason_counts["<missing>"] += 1
        if row.get("recorded") is True:
            recorded_count += 1

    # Lighting grid
    i_lo, i_hi = INTENSITY_RANGE
    t_lo, t_hi = TEMP_RANGE
    ni, nt = LIGHT_BINS
    light_attempts = _init_grid(ni, nt)
    light_successes = _init_grid(ni, nt)
    light_in_range = 0
    light_out_of_range = 0
    light_missing_or_invalid = 0
    for row in valid_rows:
        pair = _lighting_pair(row)
        if pair is None:
            light_missing_or_invalid += 1
            continue
        intensity, temp = pair
        bi = bin_index(intensity, i_lo, i_hi, ni) if i_lo <= intensity <= i_hi else None
        bj = bin_index(temp, t_lo, t_hi, nt) if t_lo <= temp <= t_hi else None
        if bi is None or bj is None:
            light_out_of_range += 1
            continue
        light_in_range += 1
        light_attempts[bi][bj] += 1
        if row.get("success") is True:
            light_successes[bi][bj] += 1

    lighting_summary = {
        "range": {"intensity": [i_lo, i_hi], "color_temperature": [t_lo, t_hi]},
        "bins": {"intensity": ni, "color_temperature": nt},
        "intensity_bins": make_bins(i_lo, i_hi, ni),
        "color_temperature_bins": make_bins(t_lo, t_hi, nt),
        "attempts": light_attempts,
        "successes": light_successes,
        "in_range": light_in_range,
        "out_of_range": light_out_of_range,
        "missing_or_invalid": light_missing_or_invalid,
    }

    # Position grids
    positions_summary: dict[str, Any] = {}
    for obj, area in POSITION_AREAS.items():
        x_lo, x_hi = area["x"]
        y_lo, y_hi = area["y"]
        nx, ny = POSITION_BINS
        grid_attempts = _init_grid(nx, ny)
        grid_successes = _init_grid(nx, ny)
        in_area = 0
        out_of_area = 0
        missing_or_invalid = 0
        for row in valid_rows:
            xy = _position_xy(row, obj)
            if xy is None:
                missing_or_invalid += 1
                continue
            x, y = xy
            if not (x_lo <= x <= x_hi and y_lo <= y <= y_hi):
                out_of_area += 1
                continue
            bi = bin_index(x, x_lo, x_hi, nx)
            bj = bin_index(y, y_lo, y_hi, ny)
            in_area += 1
            _add_grid_count(grid_attempts, bi, bj)
            if row.get("success") is True:
                _add_grid_count(grid_successes, bi, bj)
        positions_summary[obj] = {
            "area": {"x": [x_lo, x_hi], "y": [y_lo, y_hi]},
            "bins": {"x": nx, "y": ny},
            "x_bins": make_bins(x_lo, x_hi, nx),
            "y_bins": make_bins(y_lo, y_hi, ny),
            "attempts": grid_attempts,
            "successes": grid_successes,
            "in_area": in_area,
            "out_of_area": out_of_area,
            "missing_or_invalid": missing_or_invalid,
        }

    position_missing_or_invalid = {
        obj: summary["missing_or_invalid"] for obj, summary in positions_summary.items()
    }
    data_quality_ok = not (
        file_errors
        or malformed_lines
        or invalid_rows
        or rows_with_missing_fields
        or light_missing_or_invalid
        or any(position_missing_or_invalid.values())
    )

    return {
        "files": per_file,
        "file_errors": file_errors,
        "summary": {
            "total_attempts": total,
            "successes": successes,
            "failures": failures,
            "success_rate": success_rate,
            "recorded": recorded_count,
            "reason_counts": dict(sorted(reason_counts.items())),
        },
        "lighting": lighting_summary,
        "object_position": positions_summary,
        "data_quality": {
            "ok": data_quality_ok,
            "malformed_lines": malformed_lines,
            "invalid_rows": invalid_rows,
            "missing_field_counts": dict(sorted(missing_field_counts.items())),
            "null_field_counts": dict(sorted(null_field_counts.items())),
            "rows_with_missing_fields": rows_with_missing_fields,
            "missing_or_invalid_lighting": light_missing_or_invalid,
            "missing_or_invalid_positions": dict(sorted(position_missing_or_invalid.items())),
        },
    }


def _fmt_num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _grid_table_md(
    grid: list[list[int]],
    row_bins: list[list[float]],
    row_label: str,
    col_edges: list[list[float]],
    col_label: str,
) -> list[str]:
    header = f"| {row_label} \\ {col_label} | " + " | ".join(
        f"{b[0]:g}-{b[1]:g}" for b in col_edges
    ) + " |"
    sep = "|---|" + "|".join("---:" for _ in col_edges) + "|"
    lines = [header, sep]
    for i, rb in enumerate(row_bins):
        cells = " | ".join(str(v) for v in grid[i])
        lines.append(f"| {rb[0]:g}-{rb[1]:g} | {cells} |")
    return lines


def render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    dq = result["data_quality"]
    lines: list[str] = ["# Attempt Log Summary", ""]
    lines.append(f"- Files: {len(result['files'])}")
    lines.append(f"- Total attempts: {summary['total_attempts']}")
    lines.append(
        f"- Success / fail: {summary['successes']} / {summary['failures']} "
        f"(success rate: {_fmt_num(summary['success_rate'], 4)})"
    )
    lines.append(f"- Recorded episodes: {summary['recorded']}")
    lines.append("")

    lines += ["## Reason distribution", "", "| Reason | Attempts |", "|---|---:|"]
    if summary["reason_counts"]:
        for reason, count in summary["reason_counts"].items():
            lines.append(f"| {reason} | {count} |")
    else:
        lines.append("| (none) | 0 |")
    lines.append("")

    light = result["lighting"]
    lines += ["## Lighting coverage (attempts)", ""]
    lines.append(
        f"- Range: intensity {light['range']['intensity'][0]}-{light['range']['intensity'][1]}, "
        f"color temperature {light['range']['color_temperature'][0]}-{light['range']['color_temperature'][1]} K"
    )
    lines.append(
        f"- In range: {light['in_range']}; out of range: {light['out_of_range']}; "
        f"missing/invalid: {light['missing_or_invalid']}"
    )
    lines.append("")
    lines += _grid_table_md(
        light["attempts"],
        light["intensity_bins"],
        "Intensity",
        light["color_temperature_bins"],
        "Temp (K)",
    )
    lines.append("")
    lines += ["Successes by lighting cell:", ""]
    lines += _grid_table_md(
        light["successes"],
        light["intensity_bins"],
        "Intensity",
        light["color_temperature_bins"],
        "Temp (K)",
    )
    lines.append("")

    lines += ["## Object position coverage (attempts)", ""]
    for obj, pos in result["object_position"].items():
        lines.append(
            f"### {obj} (x {pos['area']['x'][0]}-{pos['area']['x'][1]}, "
            f"y {pos['area']['y'][0]}-{pos['area']['y'][1]})"
        )
        lines.append("")
        lines.append(
            f"- In area: {pos['in_area']}; out of area: {pos['out_of_area']}; "
            f"missing/invalid: {pos['missing_or_invalid']}"
        )
        lines.append("")
        lines += _grid_table_md(pos["attempts"], pos["x_bins"], "x", pos["y_bins"], "y")
        lines.append("")
        lines += ["Successes by position cell:", ""]
        lines += _grid_table_md(pos["successes"], pos["x_bins"], "x", pos["y_bins"], "y")
        lines.append("")

    lines += ["## Data quality", ""]
    lines.append(f"- Status: {'ok' if dq['ok'] else 'issues found'}")
    lines.append(f"- File errors: {len(result['file_errors'])}")
    lines.append(f"- Malformed lines: {len(dq['malformed_lines'])}")
    lines.append(f"- Invalid rows: {len(dq['invalid_rows'])}")
    lines.append(f"- Rows with missing/null fields: {dq['rows_with_missing_fields']}")
    if dq["missing_field_counts"]:
        lines.append(
            "- Missing field counts: "
            + ", ".join(f"{k}={v}" for k, v in dq["missing_field_counts"].items())
        )
    if dq["null_field_counts"]:
        lines.append(
            "- Null field counts: "
            + ", ".join(f"{k}={v}" for k, v in dq["null_field_counts"].items())
        )
    if result["file_errors"]:
        lines.append("")
        lines.append("File errors:")
        for item in result["file_errors"][:20]:
            lines.append(f"- {item['file']}: {item['error']}")
        if len(result["file_errors"]) > 20:
            lines.append(f"- ... and {len(result['file_errors']) - 20} more (see JSON)")
    if dq["malformed_lines"]:
        lines.append("")
        lines.append("Malformed lines:")
        for item in dq["malformed_lines"][:20]:
            lines.append(f"- {item['file']}:{item['line']}: {item['error']} ({item['preview']})")
        if len(dq["malformed_lines"]) > 20:
            lines.append(f"- ... and {len(dq['malformed_lines']) - 20} more (see JSON)")
    if dq["invalid_rows"]:
        lines.append("")
        lines.append("Invalid rows:")
        for item in dq["invalid_rows"][:20]:
            lines.append(f"- {item['file']}:{item['line']}: {item['error']}")
        if len(dq["invalid_rows"]) > 20:
            lines.append(f"- ... and {len(dq['invalid_rows']) - 20} more (see JSON)")
    lines.append("")
    return "\n".join(lines)


def render_text(result: dict[str, Any]) -> str:
    summary = result["summary"]
    dq = result["data_quality"]
    lines: list[str] = ["Attempt Log Summary"]
    lines.append(f"  Files            : {len(result['files'])}")
    lines.append(f"  Total attempts   : {summary['total_attempts']}")
    lines.append(
        f"  Success / fail   : {summary['successes']} / {summary['failures']} "
        f"(success rate {_fmt_num(summary['success_rate'], 4)})"
    )
    lines.append(f"  Recorded         : {summary['recorded']}")
    lines.append("  Reasons          : " + (", ".join(
        f"{k}={v}" for k, v in summary["reason_counts"].items()
    ) or "(none)"))

    light = result["lighting"]
    lines.append("")
    lines.append(
        f"Lighting coverage (I {light['range']['intensity'][0]}-{light['range']['intensity'][1]}, "
        f"T {light['range']['color_temperature'][0]}-{light['range']['color_temperature'][1]} K)"
    )
    lines.append(
        f"  in_range={light['in_range']} out_of_range={light['out_of_range']} "
        f"missing_or_invalid={light['missing_or_invalid']}"
    )
    for i, rb in enumerate(light["intensity_bins"]):
        cells = " ".join(f"{v:4d}" for v in light["attempts"][i])
        succ = " ".join(f"{v:4d}" for v in light["successes"][i])
        lines.append(f"  I {rb[0]:g}-{rb[1]:g}: attempts [{cells}] successes [{succ}]")

    lines.append("")
    lines.append("Object position coverage (first-observed factors in attempt log)")
    for obj, pos in result["object_position"].items():
        lines.append(
            f"  {obj}: area x {pos['area']['x'][0]}-{pos['area']['x'][1]} "
            f"y {pos['area']['y'][0]}-{pos['area']['y'][1]}"
        )
        lines.append(
            f"    in_area={pos['in_area']} out_of_area={pos['out_of_area']} "
            f"missing_or_invalid={pos['missing_or_invalid']}"
        )
        for i, xb in enumerate(pos["x_bins"]):
            cells = " ".join(f"{v:4d}" for v in pos["attempts"][i])
            succ = " ".join(f"{v:4d}" for v in pos["successes"][i])
            lines.append(f"    x {xb[0]:g}-{xb[1]:g}: attempts [{cells}] successes [{succ}]")

    lines.append("")
    lines.append(
        f"Data quality: {'ok' if dq['ok'] else 'issues found'}; "
        f"file_errors={len(result['file_errors'])} malformed={len(dq['malformed_lines'])} "
        f"invalid_rows={len(dq['invalid_rows'])} rows_with_missing_fields={dq['rows_with_missing_fields']}"
    )
    if dq["missing_field_counts"]:
        lines.append("  missing fields: " + ", ".join(
            f"{k}={v}" for k, v in dq["missing_field_counts"].items()
        ))
    if dq["null_field_counts"]:
        lines.append("  null fields: " + ", ".join(
            f"{k}={v}" for k, v in dq["null_field_counts"].items()
        ))
    for item in result["file_errors"][:20]:
        lines.append(f"  ERROR {item['file']}: {item['error']}")
    if len(result["file_errors"]) > 20:
        lines.append(f"  ... and {len(result['file_errors']) - 20} more file errors")
    for item in dq["malformed_lines"][:20]:
        lines.append(f"  MALFORMED {item['file']}:{item['line']}: {item['error']} ({item['preview']})")
    if len(dq["malformed_lines"]) > 20:
        lines.append(f"  ... and {len(dq['malformed_lines']) - 20} more malformed lines")
    for item in dq["invalid_rows"][:20]:
        lines.append(f"  INVALID {item['file']}:{item['line']}: {item['error']}")
    if len(dq["invalid_rows"]) > 20:
        lines.append(f"  ... and {len(dq['invalid_rows']) - 20} more invalid rows")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("logs", nargs="+", type=Path, help="Attempt log JSONL file(s).")
    parser.add_argument("--json-out", type=Path, help="Write the JSON summary to this path.")
    parser.add_argument("--md-out", type=Path, help="Write the Markdown summary to this path.")
    parser.add_argument(
        "--format",
        choices=("both", "json", "markdown"),
        default="both",
        help="Format printed to stdout (default: both).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if malformed lines, invalid rows, missing files or missing fields exist.",
    )
    args = parser.parse_args()

    result = analyze(args.logs)
    json_text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    md_text = render_markdown(result)
    text_text = render_text(result)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text, encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    if args.format == "json":
        print(json_text, end="")
    elif args.format == "markdown":
        print(md_text)
    else:
        print(text_text)
        print("JSON:")
        print(json_text, end="")
        print()
        print(md_text)

    dq = result["data_quality"]
    for item in result["file_errors"]:
        print(f"ERROR: {item['file']}: {item['error']}", file=sys.stderr)
    if dq["malformed_lines"]:
        print(f"WARNING: {len(dq['malformed_lines'])} malformed JSONL line(s)", file=sys.stderr)
    if dq["invalid_rows"]:
        print(f"WARNING: {len(dq['invalid_rows'])} invalid attempt row(s)", file=sys.stderr)
    if dq["rows_with_missing_fields"]:
        print(
            f"WARNING: {dq['rows_with_missing_fields']} row(s) with missing/null fields",
            file=sys.stderr,
        )

    if result["file_errors"]:
        return 2
    if result["summary"]["total_attempts"] == 0:
        print("ERROR: no valid attempt rows found", file=sys.stderr)
        return 1
    if args.strict and not dq["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
