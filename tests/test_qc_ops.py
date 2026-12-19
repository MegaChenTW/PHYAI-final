"""CPU-only tests for the QC helpers in scripts/ops/."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
QC_PATH = REPO_ROOT / "scripts" / "ops" / "qc_dataset.py"
ANALYZE_PATH = REPO_ROOT / "scripts" / "ops" / "analyze_attempt_log.py"
VERIFY_SH = REPO_ROOT / "scripts" / "ops" / "verify_dataset.sh"

NAME_TEXT = "pick up the blue cup and place it on the pink cup."
COLOR_TEXT = "pick up the blue object and place it on the pink object."


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


qc_dataset = _load_module("ops_qc_dataset", QC_PATH)
analyze_attempt_log = _load_module("ops_analyze_attempt_log", ANALYZE_PATH)


def _features() -> dict:
    return {
        "action": {"dtype": "float32", "shape": [8], "names": [f"dim_{i}" for i in range(8)]},
        "observation.state": {"dtype": "float32", "shape": [9], "names": ["s"] * 9},
        "object_position.blue_cup": {"dtype": "float32", "shape": [3], "names": ["x", "y", "z"]},
        "object_position.pink_cup": {"dtype": "float32", "shape": [3], "names": ["x", "y", "z"]},
        "lighting.rect_light": {
            "dtype": "float32",
            "shape": [2],
            "names": ["intensity", "color_temperature"],
        },
        "object_color.blue_cup": {"dtype": "float32", "shape": [3], "names": ["r", "g", "b"]},
        "object_color.pink_cup": {"dtype": "float32", "shape": [3], "names": ["r", "g", "b"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }


def _default_blue_start():
    return [8.85, 6.45, 0.9666]


def _default_pink_start():
    return [9.10, 6.48, 0.964]


def _default_blue_last():
    return [9.106, 6.470, 1.055]


def _default_pink_last():
    return [9.100, 6.480, 0.964]


def make_episode_rows(
    episode_index: int,
    frames=range(3),
    task_index: int = 0,
    *,
    task_indexes=None,
    blue_start=None,
    pink_start=None,
    blue_last=None,
    pink_last=None,
    lighting_start=(5000.0, 4800.0),
    lighting_end=None,
    nan_action_pos=None,
    nan_lighting_first=False,
    nan_color_first=False,
    first_blue_missing=False,
) -> list[dict]:
    frames = list(frames)
    if task_indexes is None:
        task_indexes = [task_index] * len(frames)
    blue_start = _default_blue_start() if blue_start is None else blue_start
    pink_start = _default_pink_start() if pink_start is None else pink_start
    blue_last = _default_blue_last() if blue_last is None else blue_last
    pink_last = _default_pink_last() if pink_last is None else pink_last
    lighting_end = lighting_start if lighting_end is None else lighting_end
    rows = []
    for pos, frame in enumerate(frames):
        is_first = pos == 0
        is_last = pos == len(frames) - 1
        blue = blue_last if is_last else blue_start
        pink = pink_last if is_last else pink_start
        lighting = list(lighting_end if is_last else lighting_start)
        if nan_lighting_first and is_first:
            lighting = [np.nan, np.nan]
        action = np.zeros(8, dtype=np.float32)
        if nan_action_pos is not None and pos == nan_action_pos:
            action[0] = np.nan
        color = np.array([0.25, 0.41, 0.88], dtype=np.float32)
        if nan_color_first and is_first:
            color[0] = np.nan
        blue_cell = None if (first_blue_missing and is_first) else np.array(blue, dtype=np.float32)
        rows.append(
            {
                "episode_index": episode_index,
                "frame_index": int(frame),
                "task_index": int(task_indexes[pos]),
                "action": action,
                "observation.state": np.zeros(9, dtype=np.float32),
                "object_position.blue_cup": blue_cell,
                "object_position.pink_cup": np.array(pink, dtype=np.float32),
                "lighting.rect_light": np.array(lighting, dtype=np.float32),
                "object_color.blue_cup": color,
                "object_color.pink_cup": color,
                "timestamp": np.array([pos / 60.0], dtype=np.float32),
            }
        )
    return rows


def write_dataset(
    root: Path,
    rows: list[dict],
    tasks=(("task", [0, 1], [NAME_TEXT, COLOR_TEXT])),
    *,
    info_overrides: dict | None = None,
    drop_columns: list[str] | None = None,
    tasks_overrides: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    features = _features()
    if tasks_overrides:
        features.update(tasks_overrides)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "franka_panda",
        "fps": 60,
        "total_episodes": len({r["episode_index"] for r in rows}),
        "total_frames": len(rows),
        "features": features,
    }
    if info_overrides:
        info.update(info_overrides)
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    _, task_indices, task_texts = tasks
    tasks_df = pd.DataFrame({"task_index": task_indices, "task": task_texts})
    pq.write_table(
        pa.Table.from_pandas(tasks_df, preserve_index=False), root / "meta" / "tasks.parquet"
    )

    columns = list(features.keys())
    if rows:
        df = pd.DataFrame(rows)
        for col in columns:
            if col not in df.columns:
                df[col] = None
        df = df[columns]
        df["index"] = np.arange(len(df), dtype=np.int64)
    else:
        df = pd.DataFrame(columns=columns)
    table = pa.Table.from_pandas(df, preserve_index=False)
    if drop_columns:
        table = table.drop(drop_columns)
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")
    return root


def test_healthy_synthetic_dataset_passes(tmp_path):
    rows = make_episode_rows(0, frames=range(3), task_index=0)
    rows += make_episode_rows(
        1,
        frames=range(4),
        task_index=1,
        lighting_start=(7500.0, 6000.0),
        blue_start=[8.95, 6.55, 0.97],
        pink_start=[9.15, 6.40, 0.964],
        blue_last=[9.154, 6.42, 1.055],
        pink_last=[9.15, 6.40, 0.964],
    )
    root = write_dataset(tmp_path / "healthy", rows)

    report, exit_code = qc_dataset.run_qc(root)
    assert exit_code == 0
    assert report is not None
    summary = report["summary"]
    assert summary["ok"] is True
    assert summary["episodes"] == 2
    assert summary["passed"] == 2
    assert summary["failed"] == 0
    assert summary["task_forms"] == {"name": 1, "color": 1, "mixed": 0, "other": 0, "missing": 0}
    assert report["dataset"]["errors"] == []
    assert report["failures"] == []

    text = qc_dataset.render_text(report)
    markdown = qc_dataset.render_markdown(report)
    assert "PASS" in text and "name=1, color=1" in text
    assert "PASS" in markdown and "| name | 1 |" in markdown

    json_out = tmp_path / "healthy.json"
    proc = subprocess.run(
        [sys.executable, str(QC_PATH), str(root), "--json-out", str(json_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(json_out.read_text(encoding="utf-8"))["summary"]["ok"] is True


def test_empty_dataset_fails_with_exit_1(tmp_path):
    root = write_dataset(tmp_path / "empty", [], info_overrides={"total_episodes": 0, "total_frames": 0})
    report, exit_code = qc_dataset.run_qc(root)
    assert exit_code == 1
    assert report is not None
    assert report["summary"]["ok"] is False
    assert report["summary"]["episodes"] == 0
    assert any("no episodes" in err.lower() for err in report["dataset"]["errors"])
    text = qc_dataset.render_text(report)
    assert "FAIL" in text
    assert "no episodes" in text.lower()

    proc = subprocess.run(
        [sys.executable, str(QC_PATH), str(root), "--format", "text"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "no episodes" in proc.stdout.lower()
    assert "Traceback" not in proc.stderr


@pytest.mark.parametrize(
    ("text", "expected_form"),
    [
        ("pick up the fork and place it on the plate.", "other"),
        ("pick up the blue cup and place it on the pink object.", "mixed"),
    ],
)
def test_invalid_task_text_fails(tmp_path, text, expected_form):
    rows = make_episode_rows(0, frames=range(2), task_index=0)
    root = write_dataset(
        tmp_path / f"bad_task_{expected_form}",
        rows,
        tasks=("task", [0], [text]),
    )
    report, exit_code = qc_dataset.run_qc(root)
    assert exit_code == 1
    assert report is not None
    ep = report["episodes"][0]
    assert ep["pass"] is False
    assert ep["task_form"] == expected_form
    assert f"invalid_task_form:{expected_form}" in ep["failures"]
    assert report["summary"]["task_forms"][expected_form] == 1
    assert report["summary"]["ok"] is False


def test_task_index_varies_within_episode_fails(tmp_path):
    rows = make_episode_rows(0, frames=range(3), task_index=0, task_indexes=[0, 1, 0])
    root = write_dataset(tmp_path / "task_index_varies", rows)
    report, exit_code = qc_dataset.run_qc(root)
    assert exit_code == 1
    assert report is not None
    assert "task_index_varies_within_episode" in report["episodes"][0]["failures"]
    assert report["episodes"][0]["pass"] is False


def test_noncontiguous_nan_eval_condition_and_lighting_fail(tmp_path):
    rows = []
    # ep0: frame_index gap
    rows += make_episode_rows(0, frames=[0, 1, 3], task_index=0)
    # ep1: NaN in action
    rows += make_episode_rows(1, frames=range(2), task_index=0, nan_action_pos=0)
    # ep2: last-frame dz = 0.05 (< required 0.08)
    rows += make_episode_rows(
        2,
        frames=range(2),
        task_index=1,
        blue_last=[9.106, 6.470, 1.014],
        pink_last=[9.100, 6.480, 0.964],
    )
    # ep3: lighting missing at first frame
    rows += make_episode_rows(3, frames=range(2), task_index=1, nan_lighting_first=True)
    root = write_dataset(tmp_path / "multi_fail", rows)

    report, exit_code = qc_dataset.run_qc(root)
    assert exit_code == 1
    assert report is not None
    by_ep = {ep["episode_index"]: ep for ep in report["episodes"]}
    assert "frame_index_not_contiguous" in by_ep[0]["failures"]
    assert "non_finite_values:action" in by_ep[1]["failures"]
    assert "last_frame_eval_condition_not_met" in by_ep[2]["failures"]
    assert "lighting_start_non_finite" in by_ep[3]["failures"]
    assert "non_finite_values:lighting.rect_light" in by_ep[3]["failures"]
    assert all(not ep["pass"] for ep in report["episodes"])
    assert report["summary"]["passed"] == 0
    assert report["summary"]["failed"] == 4


def test_first_frame_position_error_fails(tmp_path):
    rows = make_episode_rows(0, frames=range(3), task_index=0, first_blue_missing=True)
    root = write_dataset(tmp_path / "first_pos_bad", rows)
    report, exit_code = qc_dataset.run_qc(root)
    assert exit_code == 1
    assert report is not None
    ep = report["episodes"][0]
    assert ep["pass"] is False
    assert "first_position_blue_cup_missing" in ep["failures"]
    assert report["summary"]["object_positions"]["blue_cup"][
        "episodes_missing_or_invalid_position"
    ] == 1


def test_missing_required_column_fails(tmp_path):
    rows = make_episode_rows(0, frames=range(2), task_index=0)
    root = write_dataset(
        tmp_path / "missing_col",
        rows,
        drop_columns=["lighting.rect_light"],
    )
    report, exit_code = qc_dataset.run_qc(root)
    assert exit_code == 1
    assert report is not None
    assert report["summary"]["ok"] is False
    assert any(
        "missing required column" in err.lower() and "lighting.rect_light" in err
        for err in report["dataset"]["errors"]
    )
    assert "missing_column:lighting.rect_light" in report["episodes"][0]["failures"]
    text = qc_dataset.render_text(report)
    markdown = qc_dataset.render_markdown(report)
    assert "FAIL" in text and "FAIL" in markdown
    assert "lighting.rect_light" in text


def test_episode_warnings_are_reported_in_text_and_json(tmp_path):
    rows = make_episode_rows(
        0,
        frames=range(2),
        task_index=0,
        lighting_start=(2000.0, 4800.0),
        lighting_end=(2100.0, 4800.0),
    )
    root = write_dataset(tmp_path / "warnings", rows)
    report, exit_code = qc_dataset.run_qc(root)
    assert exit_code == 0
    assert report is not None
    warnings = report["summary"]["warning_reason_counts"]
    assert warnings.get("lighting_start_outside_eval_range") == 1
    assert warnings.get("lighting_varies_within_episode") == 1
    assert "lighting_start_outside_eval_range" in qc_dataset.render_text(report)
    assert "lighting_varies_within_episode" in qc_dataset.render_markdown(report)


def test_analyze_attempt_log_malformed_missing_nonutf8_and_counts(tmp_path):
    good_success = {
        "task_id": "task",
        "seed": 1,
        "round_index": 0,
        "env_id": 0,
        "task_text": NAME_TEXT,
        "object_position": {"blue_cup": [8.85, 6.45, 1.0], "pink_cup": [9.10, 6.48, 1.0]},
        "lighting": {"rect_light": [3000.0, 3500.0]},
        "success": True,
        "reason": "success",
        "phase_at_end": 8,
        "step_count": 780,
        "recorded": True,
    }
    good_fail = {
        **good_success,
        "round_index": 1,
        "success": False,
        "reason": "object_fell",
        "recorded": False,
    }
    missing_fields = {k: v for k, v in good_success.items() if k not in ("lighting", "step_count")}
    missing_fields["round_index"] = 2
    missing_success = {k: v for k, v in good_success.items() if k != "success"}
    missing_success["round_index"] = 3

    raw = b"\n".join(
        [
            json.dumps(good_success).encode("utf-8"),
            json.dumps(good_fail).encode("utf-8"),
            json.dumps(missing_fields).encode("utf-8"),
            b"{not json",
            b'{"bad_utf8": "\xff"}',
            b'{"success": true, "lighting": {"rect_light": [NaN, 4000.0]}}',
            b'{"success": true, "lighting": {"rect_light": [1e999, 4000.0]}}',
            json.dumps(missing_success).encode("utf-8"),
        ]
    ) + b"\n"
    log_path = tmp_path / "attempts.jsonl"
    log_path.write_bytes(raw)
    json_out = tmp_path / "summary.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(ANALYZE_PATH),
            str(log_path),
            "--json-out",
            str(json_out),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Traceback" not in proc.stderr
    assert "WARNING" in proc.stderr
    result = json.loads(json_out.read_text(encoding="utf-8"))
    summary = result["summary"]
    assert summary["total_attempts"] == 3
    assert summary["successes"] == 2
    assert summary["failures"] == 1
    assert summary["reason_counts"] == {"object_fell": 1, "success": 2}
    assert summary["recorded"] == 2
    dq = result["data_quality"]
    assert dq["ok"] is False
    assert len(dq["invalid_rows"]) == 1
    assert dq["missing_field_counts"] == {"lighting": 1, "step_count": 1}
    assert dq["rows_with_missing_fields"] == 1
    errors = [item["error"] for item in dq["malformed_lines"]]
    assert len(errors) == 4
    assert sum("invalid UTF-8" in err for err in errors) == 1
    assert sum("non-standard JSON constant NaN" in err for err in errors) == 1
    assert sum("non-finite numeric value" in err for err in errors) == 1
    assert result["file_errors"] == []

    strict_proc = subprocess.run(
        [sys.executable, str(ANALYZE_PATH), str(log_path), "--strict", "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert strict_proc.returncode == 1
    assert "Traceback" not in strict_proc.stderr


def test_analyze_attempt_log_invalid_utf8_only_does_not_traceback(tmp_path):
    log_path = tmp_path / "bad_bytes.jsonl"
    log_path.write_bytes(b"\xff\xfe\x00not utf8\n")
    proc = subprocess.run(
        [sys.executable, str(ANALYZE_PATH), str(log_path), "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "WARNING" in proc.stderr


def test_bin_boundaries_match_store_grid_and_both_scripts():
    for lo, hi, n in ((2500.0, 8000.0, 4), (3000.0, 6500.0, 4), (8.80, 9.00, 4), (6.38, 6.58, 4)):
        expected_edges = [
            float(analyze_attempt_log._cell_edge_dec(
                analyze_attempt_log._decimal(lo),
                analyze_attempt_log._decimal(hi),
                n,
                i,
            ))
            for i in range(n + 1)
        ]
        qc_edges = [qc_dataset.make_bins(lo, hi, n)[0][0]] + [
            b[1] for b in qc_dataset.make_bins(lo, hi, n)
        ]
        an_edges = [analyze_attempt_log.make_bins(lo, hi, n)[0][0]] + [
            b[1] for b in analyze_attempt_log.make_bins(lo, hi, n)
        ]
        assert qc_edges == expected_edges
        assert an_edges == expected_edges

    cases = [
        (2500.0, 2500.0, 8000.0, 4, 0),
        (3874.9999, 2500.0, 8000.0, 4, 0),
        (3875.0, 2500.0, 8000.0, 4, 1),
        (5250.0, 2500.0, 8000.0, 4, 2),
        (6625.0, 2500.0, 8000.0, 4, 3),
        (8000.0, 2500.0, 8000.0, 4, 3),
        (3000.0, 3000.0, 6500.0, 4, 0),
        (4750.0, 3000.0, 6500.0, 4, 2),
        (6500.0, 3000.0, 6500.0, 4, 3),
        (8.85, 8.80, 9.00, 4, 1),
        (6.43, 6.38, 6.58, 4, 1),
        (8.799999, 8.80, 9.00, 4, None),
        (9.0001, 8.80, 9.00, 4, None),
        (float("nan"), 2500.0, 8000.0, 4, None),
        (float("inf"), 2500.0, 8000.0, 4, None),
    ]
    for value, lo, hi, n, expected in cases:
        assert qc_dataset.bin_index(value, lo, hi, n) == expected, (value, lo, hi, n)
        assert analyze_attempt_log.bin_index(value, lo, hi, n) == expected, (value, lo, hi, n)

    edge_row = {
        "task_id": "task",
        "seed": 1,
        "round_index": 0,
        "env_id": 0,
        "task_text": NAME_TEXT,
        "object_position": {"blue_cup": [8.85, 6.43, 1.0], "pink_cup": [9.10, 6.48, 1.0]},
        "lighting": {"rect_light": [3875.0, 3875.0]},
        "success": True,
        "reason": "success",
        "phase_at_end": 8,
        "step_count": 780,
        "recorded": True,
    }
    result = analyze_attempt_log.analyze([])  # shape check on empty input
    assert result["summary"]["total_attempts"] == 0
    # Exercise analyze() with a real file so grid placement is checked.
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "edge.jsonl"
        path.write_text(json.dumps(edge_row) + "\n", encoding="utf-8")
        result = analyze_attempt_log.analyze([path])
    assert result["data_quality"]["ok"] is True
    assert result["lighting"]["attempts"][1][1] == 1
    assert result["object_position"]["blue_cup"]["attempts"][1][1] == 1


def _make_fake_uv(tmp_path):
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    log_path = tmp_path / "uv_calls.log"
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$UV_LOG\"\nexit 0\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["UV_LOG"] = str(log_path)
    return env, log_path


def test_verify_dataset_sh_help_and_parameter_smoke(tmp_path):
    help_proc = subprocess.run(
        ["bash", str(VERIFY_SH), "--help"], capture_output=True, text=True, check=False
    )
    assert help_proc.returncode == 0
    assert "Usage:" in help_proc.stdout
    assert "--no-figures" in help_proc.stdout
    assert "set -euo pipefail" not in help_proc.stdout

    missing_arg = subprocess.run(
        ["bash", str(VERIFY_SH)], capture_output=True, text=True, check=False
    )
    assert missing_arg.returncode == 2
    assert "dataset directory is required" in missing_arg.stderr

    bad_dir = subprocess.run(
        ["bash", str(VERIFY_SH), str(tmp_path / "does_not_exist")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_dir.returncode == 2

    env, log_path = _make_fake_uv(tmp_path)
    repo_root = tmp_path / "fake_repo"
    repo_root.mkdir()
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    spec_dir = tmp_path / "specs"
    spec_dir.mkdir()
    for name in ("image_augmentation.ttl", "object_pose.ttl", "object_property.ttl"):
        (spec_dir / name).write_text("# dummy\n", encoding="utf-8")
    stores = tmp_path / "stores"
    env["REPO_ROOT"] = str(repo_root)

    proc = subprocess.run(
        [
            "bash",
            str(VERIFY_SH),
            str(dataset),
            "--stores",
            str(stores),
            "--name",
            "testds",
            "--spec-dir",
            str(spec_dir),
            "--task",
            "HCIS-CupStacking-EvalAligned-SingleArm-v0",
            "--no-figures",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    calls = log_path.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 2
    assert calls[0].startswith("run python scripts/store.py ingest ")
    assert f"--dataset {dataset}" in calls[0]
    assert f"--stores {stores}" in calls[0]
    assert "--name testds" in calls[0]
    assert "--task HCIS-CupStacking-EvalAligned-SingleArm-v0" in calls[0]
    assert calls[1].startswith("run python scripts/store.py verify ")
    assert f"--store {stores / 'testds'}" in calls[1]
    for spec_name in ("image_augmentation.ttl", "object_pose.ttl", "object_property.ttl"):
        assert str(spec_dir / spec_name) in calls[1]
    assert "--format text" in calls[1]
    assert "--no-figures" in calls[1]
    assert "--json" not in "\n".join(calls)

    missing_spec_dir = tmp_path / "specs_missing"
    missing_spec_dir.mkdir()
    (missing_spec_dir / "image_augmentation.ttl").write_text("# dummy\n", encoding="utf-8")
    before = log_path.read_text(encoding="utf-8")
    fail_proc = subprocess.run(
        [
            "bash",
            str(VERIFY_SH),
            str(dataset),
            "--spec-dir",
            str(missing_spec_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert fail_proc.returncode == 2
    assert "spec file not found" in fail_proc.stderr
    assert log_path.read_text(encoding="utf-8") == before
