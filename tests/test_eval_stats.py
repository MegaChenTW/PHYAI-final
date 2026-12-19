"""CPU-only tests for ``scripts/ops/eval_stats.py`` and branch eval helpers.

Pure standard library + pytest; no Isaac Sim, GPU, or external fixtures.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STATS_PATH = REPO_ROOT / "scripts" / "ops" / "eval_stats.py"


def _load_stats_module():
    spec = importlib.util.spec_from_file_location("eval_stats_under_test", STATS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


es = _load_stats_module()

HEADER = {
    "type": "header",
    "version": 1,
    "task": "Public-CupStacking-Lighting-Eval-v0",
    "seed": 42,
    "eval_file": "eval/cup_stacking_lighting_eval.py",
    "eval_sha256": "abc123",
    "checkpoint": "/tmp/fake/pretrained_model",
    "num_envs": 1,
    "episode_length_s": 20,
}


def _episode(
    index: int,
    status: str = "succeeded",
    *,
    lighting: list[float] | None = None,
    blue: tuple[float, float, float] = (8.90, 6.48, 1.0),
    pink: tuple[float, float, float] = (9.10, 6.48, 1.0),
    extra_factors: dict | None = None,
) -> dict:
    factors = {
        "object_position": {
            "blue_cup": list(blue),
            "pink_cup": list(pink),
        },
        "lighting": {"rect_light": list(lighting if lighting is not None else [3000.0, 3500.0])},
    }
    if extra_factors:
        factors.update(extra_factors)
    return {
        "type": "episode",
        "episode": index,
        "status": status,
        "factors": factors,
        "instruction": "pick up the blue cup and place it on the pink cup.",
    }


def _write_log(path: Path, episodes: list[dict], header_overrides: dict | None = None) -> Path:
    header = copy.deepcopy(HEADER)
    if header_overrides:
        for key, value in header_overrides.items():
            if value is _DELETE:
                header.pop(key, None)
            else:
                header[key] = value
    lines = [json.dumps(header)]
    lines.extend(json.dumps(episode) for episode in episodes)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


_DELETE = object()


def _run_cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(STATS_PATH), *map(str, args)],
        capture_output=True,
        text=True,
    )


# ---------- statistics ----------


@pytest.mark.parametrize(
    ("successes", "n", "expected_low", "expected_high"),
    [
        (0, 1, 0.0, 0.7934506856227626),
        (1, 1, 0.20654931437723745, 1.0),
        (0, 10, 0.0, 0.2775327998628892),
        (10, 10, 0.7224672001371107, 1.0),
        (3, 10, 0.10779126740630099, 0.6032218525388546),
        (25, 50, 0.3664451431682858, 0.6335548568317142),
    ],
)
def test_wilson_ci_known_values(successes, n, expected_low, expected_high):
    ci = es.wilson_ci(successes, n)
    assert ci is not None
    assert ci["low"] == pytest.approx(expected_low, abs=1e-9)
    assert ci["high"] == pytest.approx(expected_high, abs=1e-9)


def test_wilson_ci_edge_cases():
    assert es.wilson_ci(0, 0) is None
    assert es.wilson_ci(0, 0) is None
    with pytest.raises(ValueError):
        es.wilson_ci(2, 1)
    with pytest.raises(ValueError):
        es.wilson_ci(-1, 2)


@pytest.mark.parametrize(
    ("b", "c", "expected_p"),
    [
        (0, 0, 1.0),
        (1, 4, 0.375),
        (4, 1, 0.375),
        (2, 8, 0.109375),
        (2, 0, 0.5),
        (10, 0, 2 / 1024),
        (5, 5, 1.0),
    ],
)
def test_mcnemar_exact_known_values(b, c, expected_p):
    assert es.mcnemar_exact_p(b, c) == pytest.approx(expected_p, abs=1e-12)


def test_mcnemar_exact_rejects_negative_counts():
    with pytest.raises(ValueError):
        es.mcnemar_exact_p(-1, 0)
    with pytest.raises(ValueError):
        es.mcnemar_exact_p(0, -1)


# ---------- lighting bins ----------


def test_lighting_bin_boundaries_and_outside():
    intensity = es.INTENSITY_BINS
    temperature = es.COLOR_TEMPERATURE_BINS

    assert es._classify(2500.0, intensity) == "[2500,3500)"
    assert es._classify(3499.999, intensity) == "[2500,3500)"
    assert es._classify(3500.0, intensity) == "[3500,4500)"
    assert es._classify(4500.0, intensity) == "[4500,5500)"
    assert es._classify(5500.0, intensity) == "[5500,6500)"
    assert es._classify(6500.0, intensity) == "[6500,8000]"
    assert es._classify(8000.0, intensity) == "[6500,8000]"
    assert es._classify(2499.999, intensity) == es.OUTSIDE_LABEL
    assert es._classify(8000.001, intensity) == es.OUTSIDE_LABEL

    assert es._classify(3000.0, temperature) == "[3000,4000)"
    assert es._classify(3999.999, temperature) == "[3000,4000)"
    assert es._classify(4000.0, temperature) == "[4000,5500)"
    assert es._classify(5500.0, temperature) == "[5500,6500]"
    assert es._classify(6500.0, temperature) == "[5500,6500]"
    assert es._classify(2999.999, temperature) == es.OUTSIDE_LABEL
    assert es._classify(6500.001, temperature) == es.OUTSIDE_LABEL


def test_lighting_bins_counts_successes_and_outside():
    finished = [
        {"lighting": {"rect_light": [2500.0, 3000.0]}, "succeeded": True},
        {"lighting": {"rect_light": [3500.0, 4000.0]}, "succeeded": False},
        {"lighting": {"rect_light": [5500.0, 5500.0]}, "succeeded": True},
        {"lighting": {"rect_light": [8000.0, 6500.0]}, "succeeded": True},
        {"lighting": {"rect_light": [9000.0, 2000.0]}, "succeeded": False},
    ]
    bins = es.analyze_lighting(finished, ["rect_light"])["rect_light"]

    intensity = {row["label"]: row for row in bins["intensity"]}
    expected_intensity = {
        "[2500,3500)": (1, 1),
        "[3500,4500)": (1, 0),
        "[4500,5500)": (0, 0),
        "[5500,6500)": (1, 1),
        "[6500,8000]": (1, 1),
        es.OUTSIDE_LABEL: (1, 0),
    }
    for label, (count, succeeded) in expected_intensity.items():
        assert intensity[label]["count"] == count
        assert intensity[label]["succeeded"] == succeeded
        if count == 0:
            assert intensity[label]["success_rate"] is None
            assert intensity[label]["ci95"] is None
        else:
            assert intensity[label]["success_rate"] == pytest.approx(succeeded / count)
            assert intensity[label]["ci95"] is not None

    temperature = {row["label"]: row for row in bins["color_temperature"]}
    expected_temperature = {
        "[3000,4000)": (1, 1),
        "[4000,5500)": (1, 0),
        "[5500,6500]": (2, 2),
        es.OUTSIDE_LABEL: (1, 0),
    }
    for label, (count, succeeded) in expected_temperature.items():
        assert temperature[label]["count"] == count
        assert temperature[label]["succeeded"] == succeeded

    joint = {
        (row["intensity_bin"], row["color_temperature_bin"]): row for row in bins["joint"]
    }
    assert joint[("[2500,3500)", "[3000,4000)")]["succeeded"] == 1
    assert joint[("[6500,8000]", "[5500,6500]")]["succeeded"] == 1
    assert joint[(es.OUTSIDE_LABEL, es.OUTSIDE_LABEL)]["count"] == 1
    assert sum(row["count"] for row in bins["intensity"]) == 5
    assert sum(row["count"] for row in bins["color_temperature"]) == 5
    assert sum(row["count"] for row in bins["joint"]) == 5


# ---------- position bins ----------


def test_position_cell_boundaries_and_labels():
    blue_x = es.POSITION_BOXES["blue_cup"]["x"]
    blue_y = es.POSITION_BOXES["blue_cup"]["y"]
    pink_x = es.POSITION_BOXES["pink_cup"]["x"]
    pink_y = es.POSITION_BOXES["pink_cup"]["y"]

    def cell(x, y, xr=blue_x, yr=blue_y):
        return es._position_cell_index(x, y, xr, yr, 4)

    assert cell(8.80, 6.38) == (0, 0)
    assert cell(8.85, 6.43) == (1, 1)
    assert cell(8.8999, 6.4799) == (1, 1)
    assert cell(8.90, 6.48) == (2, 2)
    assert cell(8.95, 6.53) == (3, 3)
    assert cell(9.00, 6.58) == (3, 3)
    assert cell(8.7999, 6.48) is None
    assert cell(9.0001, 6.48) is None
    assert cell(8.90, 6.3799) is None
    assert cell(8.90, 6.5801) is None
    assert cell(9.00, 6.38, pink_x, pink_y) == (0, 0)
    assert cell(9.20, 6.58, pink_x, pink_y) == (3, 3)
    assert cell(8.9999, 6.48, pink_x, pink_y) is None

    positions = [
        (8.80, 6.38),
        (8.85, 6.43),
        (8.90, 6.48),
        (8.95, 6.53),
        (9.00, 6.58),
        (8.75, 6.48),
    ]
    finished = [
        {"object_position": {"blue_cup": [x, y, 1.0], "pink_cup": [9.10, 6.48, 1.0]},
         "succeeded": i % 2 == 0}
        for i, (x, y) in enumerate(positions)
    ]
    result = es.analyze_positions(finished, 4)["blue_cup"]
    assert result["grid"] == 4
    assert len(result["bins"]) == 4 * 4 + 1
    by_cell = {
        (row["ix"], row["iy"]): row for row in result["bins"] if row["ix"] is not None
    }
    assert by_cell[(0, 0)]["count"] == 1 and by_cell[(0, 0)]["succeeded"] == 1
    assert by_cell[(1, 1)]["count"] == 1 and by_cell[(1, 1)]["succeeded"] == 0
    assert by_cell[(2, 2)]["count"] == 1 and by_cell[(2, 2)]["succeeded"] == 1
    assert by_cell[(3, 3)]["count"] == 2 and by_cell[(3, 3)]["succeeded"] == 1

    outside = [row for row in result["bins"] if row["label"] == es.OUTSIDE_LABEL][0]
    assert outside["ix"] is None and outside["count"] == 1 and outside["succeeded"] == 0
    assert sum(row["count"] for row in result["bins"]) == 6
    assert sum(row["succeeded"] for row in result["bins"]) == 3

    assert by_cell[(0, 0)]["label"] == "x[8.800,8.850)/y[6.380,6.430)"
    assert by_cell[(0, 3)]["label"] == "x[8.800,8.850)/y[6.530,6.580]"
    assert by_cell[(3, 0)]["label"] == "x[8.950,9.000]/y[6.380,6.430)"
    assert by_cell[(3, 3)]["label"] == "x[8.950,9.000]/y[6.530,6.580]"
    assert by_cell[(3, 3)]["x_high_inclusive"] is True
    assert by_cell[(0, 0)]["x_high_inclusive"] is False
    assert by_cell[(0, 0)]["y_high_inclusive"] is False


# ---------- log parsing / validation ----------


def test_load_rejects_malformed_json(tmp_path):
    path = tmp_path / "bad_json.jsonl"
    path.write_text(json.dumps(HEADER) + "\n{" + "\n", encoding="utf-8")
    with pytest.raises(es.StatsError) as excinfo:
        es.load_rollout_log(path)
    assert f"{path}:2: invalid JSON" in str(excinfo.value)


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (
            lambda row: row.pop("factors"),
            "missing object field 'factors'",
        ),
        (
            lambda row: row["factors"].pop("lighting"),
            "missing 'factors.lighting' mapping",
        ),
        (
            lambda row: row["factors"]["object_position"].pop("pink_cup"),
            "missing 'factors.object_position.pink_cup'",
        ),
        (
            lambda row: row["factors"]["lighting"].__setitem__("rect_light", [3000.0]),
            "expected a list of 2 numbers",
        ),
        (
            lambda row: row["factors"]["object_position"].__setitem__(
                "blue_cup", [8.9, 6.48]
            ),
            "expected a list of 3 numbers",
        ),
        (
            lambda row: row.__setitem__("status", "crashed"),
            "invalid status 'crashed'",
        ),
        (
            lambda row: row.__setitem__("episode", "zero"),
            "episode index must be an integer",
        ),
    ],
)
def test_load_rejects_missing_or_invalid_episode_fields(tmp_path, mutate, needle):
    episode = _episode(0)
    mutate(episode)
    path = _write_log(tmp_path / "bad.jsonl", [episode])
    with pytest.raises(es.StatsError) as excinfo:
        es.load_rollout_log(path)
    assert needle in str(excinfo.value)


def test_load_rejects_missing_header_fields(tmp_path):
    for field in ("seed",):
        path = _write_log(
            tmp_path / f"bad_header_{field}.jsonl",
            [_episode(0)],
            header_overrides={field: _DELETE},
        )
        with pytest.raises(es.StatsError) as excinfo:
            es.load_rollout_log(path)
        assert f"missing required field '{field}'" in str(excinfo.value)

    bad_type = _write_log(
        tmp_path / "bad_seed_type.jsonl",
        [_episode(0)],
        header_overrides={"seed": "42"},
    )
    with pytest.raises(es.StatsError) as excinfo:
        es.load_rollout_log(bad_type)
    assert "header 'seed' must be an integer" in str(excinfo.value)


def test_load_rejects_duplicate_episode(tmp_path):
    path = _write_log(tmp_path / "duplicate.jsonl", [_episode(0), _episode(0)])
    with pytest.raises(es.StatsError) as excinfo:
        es.load_rollout_log(path)
    assert "duplicate episode index 0" in str(excinfo.value)


def test_load_rejects_inconsistent_factor_keys(tmp_path):
    extra_obj = _episode(1)
    extra_obj["factors"]["object_position"]["extra_cup"] = [9.0, 6.0, 1.0]
    path = _write_log(tmp_path / "obj_keys.jsonl", [_episode(0), extra_obj])
    with pytest.raises(es.StatsError) as excinfo:
        es.load_rollout_log(path)
    assert "object_position keys" in str(excinfo.value)

    extra_light = _episode(1)
    extra_light["factors"]["lighting"]["other_light"] = [4000.0, 5000.0]
    path2 = _write_log(tmp_path / "light_keys.jsonl", [_episode(0), extra_light])
    with pytest.raises(es.StatsError) as excinfo:
        es.load_rollout_log(path2)
    assert "lighting keys" in str(excinfo.value)


# ---------- paired comparison validation ----------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task", "Public-CupStacking-WidePos-Eval-v0"),
        ("eval_file", "eval/cup_stacking_widepos_eval.py"),
        ("eval_sha256", "different-sha"),
    ],
)
def test_compare_rejects_header_identity_mismatch(tmp_path, field, value):
    log_a = es.load_rollout_log(_write_log(tmp_path / "a.jsonl", [_episode(0)]))
    log_b = es.load_rollout_log(
        _write_log(
            tmp_path / "b.jsonl",
            [_episode(0)],
            header_overrides={field: value},
        )
    )
    with pytest.raises(es.StatsError) as excinfo:
        es.compare_logs(log_a, log_b, "A", "B")
    assert f"matching header {field!r}" in str(excinfo.value)


def test_compare_rejects_missing_header_identity_field(tmp_path):
    for field in ("task", "eval_file", "eval_sha256"):
        log_a = es.load_rollout_log(_write_log(tmp_path / "a.jsonl", [_episode(0)]))
        log_b = es.load_rollout_log(
            _write_log(
                tmp_path / "b.jsonl",
                [_episode(0)],
                header_overrides={field: _DELETE},
            )
        )
        with pytest.raises(es.StatsError) as excinfo:
            es.compare_logs(log_a, log_b, "A", "B")
        assert f"requires header field {field!r} in both logs" in str(excinfo.value)


def test_compare_rejects_seed_mismatch(tmp_path):
    log_a = es.load_rollout_log(_write_log(tmp_path / "a.jsonl", [_episode(0)]))
    log_b = es.load_rollout_log(
        _write_log(
            tmp_path / "b.jsonl",
            [_episode(0)],
            header_overrides={"seed": 43},
        )
    )
    with pytest.raises(es.StatsError) as excinfo:
        es.compare_logs(log_a, log_b, "A", "B")
    message = str(excinfo.value)
    assert "same header seed/index sequence" in message
    assert "seed=42" in message and "seed=43" in message


@pytest.mark.parametrize(
    ("episode_b", "needle"),
    [
        (_episode(0, blue=(8.91, 6.48, 1.0)), "factors.object_position.blue_cup[0]"),
        (_episode(0, lighting=[3001.0, 3500.0]), "factors.lighting.rect_light[0]"),
        (
            _episode(0, extra_factors={"extra_factor": {"value": [1.0]}}),
            "factors: keys differ",
        ),
    ],
)
def test_compare_rejects_factor_mismatch(tmp_path, episode_b, needle):
    log_a = es.load_rollout_log(_write_log(tmp_path / "a.jsonl", [_episode(0)]))
    log_b = es.load_rollout_log(_write_log(tmp_path / "b.jsonl", [episode_b]))
    with pytest.raises(es.StatsError) as excinfo:
        es.compare_logs(log_a, log_b, "A", "B")
    message = str(excinfo.value)
    assert "paired comparison episode 0 factors differ" in message
    assert needle in message


def test_compare_rejects_no_common_finished_episode(tmp_path):
    log_a = es.load_rollout_log(_write_log(tmp_path / "a.jsonl", [_episode(0)]))
    log_b = es.load_rollout_log(
        _write_log(tmp_path / "b.jsonl", [_episode(0, status="aborted")])
    )
    with pytest.raises(es.StatsError) as excinfo:
        es.compare_logs(log_a, log_b, "A", "B")
    assert "at least one common finished episode index" in str(excinfo.value)


def test_paired_comparison_success(tmp_path):
    statuses_a = [
        "succeeded",
        "failed",
        "succeeded",
        "succeeded",
        "succeeded",
        "failed",
        "aborted",
        "succeeded",
    ]
    statuses_b = [
        "succeeded",
        "failed",
        "succeeded",
        "failed",
        "failed",
        "failed",
        "aborted",
        "succeeded",
    ]
    lightings = [
        [3000.0, 3500.0],
        [8000.0, 6500.0],
        [2500.0, 3000.0],
        [5500.0, 5500.0],
        [9000.0, 2000.0],
        [4500.0, 4000.0],
        [7000.0, 6000.0],
        [6500.0, 4000.0],
    ]
    blue_positions = [
        (8.80, 6.38, 1.0),
        (8.85, 6.43, 1.0),
        (8.90, 6.48, 1.0),
        (8.95, 6.53, 1.0),
        (8.75, 6.48, 1.0),
        (9.00, 6.58, 1.0),
        (8.86, 6.44, 1.0),
        (8.92, 6.50, 1.0),
    ]
    log_a_path = tmp_path / "run_a.jsonl"
    log_b_path = tmp_path / "run_b.jsonl"
    episodes_a = [
        _episode(i, status, lighting=lightings[i], blue=blue_positions[i])
        for i, status in enumerate(statuses_a)
    ]
    episodes_b = [
        _episode(i, status, lighting=lightings[i], blue=blue_positions[i])
        for i, status in enumerate(statuses_b)
    ]
    _write_log(log_a_path, episodes_a)
    _write_log(
        log_b_path,
        episodes_b,
        header_overrides={
            "eval_file": "eval/cup_stacking_widepos_eval.py",
            "eval_sha256": "def456",
        },
    )
    # Same seed/factors but different eval file is an impossible pairing.
    with pytest.raises(es.StatsError):
        es.build_report([str(log_a_path), str(log_b_path)], ["A", "B"], 4)

    # Align the header identity so the logs are a valid paired comparison.
    _write_log(log_b_path, episodes_b)
    report, _logs = es.build_report(
        [str(log_a_path), str(log_b_path)], ["A", "B"], 4
    )
    assert report["runs"][0]["label"] == "A"
    assert report["runs"][1]["label"] == "B"
    assert report["runs"][0]["overall"]["total"] == 8
    assert report["runs"][0]["overall"]["finished"] == 7
    assert report["runs"][0]["overall"]["succeeded"] == 5
    assert report["runs"][0]["overall"]["aborted"] == 1
    assert report["runs"][0]["overall"]["success_rate"] == pytest.approx(5 / 7)
    assert report["runs"][1]["overall"]["succeeded"] == 3

    comparison = report["comparison"]
    assert comparison is not None
    assert comparison["seed"] == 42
    assert comparison["n_paired"] == 7
    assert comparison["unpaired"] == {"only_in_a": [], "only_in_b": []}
    assert comparison["contingency"] == {
        "both_succeeded": 3,
        "a_succeeded_b_failed": 2,
        "a_failed_b_succeeded": 0,
        "both_failed": 2,
    }
    assert comparison["discordant_pairs"] == {"b": 2, "c": 0, "total": 2}
    assert comparison["mcnemar"]["p_value"] == pytest.approx(0.5)
    assert comparison["paired_success_rate"]["a"]["success_rate"] == pytest.approx(5 / 7)
    assert comparison["paired_success_rate"]["b"]["success_rate"] == pytest.approx(3 / 7)
    json.dumps(report)
    markdown = es.render_markdown(report)
    assert "## Paired comparison" in markdown
    assert "McNemar exact two-sided p-value: 0.5" in markdown
    assert "x[8.800,8.850)" not in markdown
    assert "[8.800, 8.850)" in markdown
    assert "[8.950, 9.000]" in markdown
    assert "outside" in markdown


# ---------- CLI ----------


def test_cli_success_paths(tmp_path):
    log_path = _write_log(tmp_path / "single.jsonl", [_episode(0), _episode(1, "failed")])

    plain = _run_cli(log_path)
    assert plain.returncode == 0, plain.stderr
    assert plain.stdout.startswith("# Rollout evaluation statistics")
    assert "## Overall success" in plain.stdout
    assert "| single |" in plain.stdout

    out_dir = tmp_path / "out"
    with_dir = _run_cli(log_path, "--out-dir", out_dir)
    assert with_dir.returncode == 0, with_dir.stderr
    assert (out_dir / "eval_stats.md").is_file()
    assert (out_dir / "eval_stats.json").is_file()
    data = json.loads((out_dir / "eval_stats.json").read_text(encoding="utf-8"))
    assert data["runs"][0]["overall"]["succeeded"] == 1
    assert data["runs"][0]["overall"]["failed"] == 1

    json_out = tmp_path / "stats.json"
    md_out = tmp_path / "stats.md"
    with_files = _run_cli(log_path, "--json", json_out, "--markdown", md_out)
    assert with_files.returncode == 0, with_files.stderr
    assert json.loads(json_out.read_text(encoding="utf-8"))["runs"][0]["overall"]["total"] == 2
    assert "# Rollout evaluation statistics" in md_out.read_text(encoding="utf-8")

    stdout_json = _run_cli(log_path, "--json", "-")
    assert stdout_json.returncode == 0, stdout_json.stderr
    assert json.loads(stdout_json.stdout)["runs"][0]["overall"]["succeeded"] == 1


def test_cli_paired_success(tmp_path):
    log_a = _write_log(
        tmp_path / "a.jsonl",
        [_episode(0, "succeeded"), _episode(1, "failed")],
    )
    log_b = _write_log(
        tmp_path / "b.jsonl",
        [_episode(0, "succeeded"), _episode(1, "succeeded")],
    )
    proc = _run_cli(log_a, log_b, "--json", "-")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["comparison"]["n_paired"] == 2
    assert data["comparison"]["contingency"]["a_failed_b_succeeded"] == 1
    assert data["comparison"]["mcnemar"]["p_value"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("case", "needle"),
    [
        ("malformed", "invalid JSON"),
        ("missing_field", "missing 'factors.lighting' mapping"),
        ("duplicate", "duplicate episode index 0"),
    ],
)
def test_cli_exit_2_for_bad_log(tmp_path, case, needle):
    if case == "malformed":
        path = tmp_path / "bad_json.jsonl"
        path.write_text(json.dumps(HEADER) + "\n{" + "\n", encoding="utf-8")
    elif case == "missing_field":
        episode = _episode(0)
        episode["factors"].pop("lighting")
        path = _write_log(tmp_path / "bad_field.jsonl", [episode])
    else:
        path = _write_log(tmp_path / "duplicate.jsonl", [_episode(0), _episode(0)])
    proc = _run_cli(path)
    assert proc.returncode == 2
    assert "eval_stats.py: error:" in proc.stderr
    assert needle in proc.stderr


def test_cli_exit_2_for_bad_pairs(tmp_path):
    log_a_path = _write_log(tmp_path / "a.jsonl", [_episode(0)])

    # Seed mismatch.
    log_b_seed = _write_log(
        tmp_path / "b_seed.jsonl",
        [_episode(0)],
        header_overrides={"seed": 99},
    )
    proc = _run_cli(log_a_path, log_b_seed)
    assert proc.returncode == 2
    assert "same header seed/index sequence" in proc.stderr

    # Header eval_file/task/hash mismatch.
    log_b_eval = _write_log(
        tmp_path / "b_eval.jsonl",
        [_episode(0)],
        header_overrides={"eval_file": "eval/cup_stacking_widepos_eval.py"},
    )
    proc = _run_cli(log_a_path, log_b_eval)
    assert proc.returncode == 2
    assert "matching header 'eval_file'" in proc.stderr

    # Same seed/header but factors differ.
    log_b_factors = _write_log(
        tmp_path / "b_factors.jsonl",
        [_episode(0, lighting=[3000.5, 3500.0])],
    )
    proc = _run_cli(log_a_path, log_b_factors)
    assert proc.returncode == 2
    assert "paired comparison episode 0 factors differ" in proc.stderr
    assert "factors.lighting.rect_light[0]" in proc.stderr


def test_cli_exit_2_for_output_conflicts_and_bad_args(tmp_path):
    log_path = _write_log(tmp_path / "log.jsonl", [_episode(0)])

    same_path = tmp_path / "stats.out"
    proc = _run_cli(log_path, "--json", same_path, "--markdown", same_path)
    assert proc.returncode == 2
    assert "must not point to the same path" in proc.stderr
    assert not same_path.exists()

    normalized_same = tmp_path / "." / "stats.out"
    proc = _run_cli(
        log_path,
        "--json",
        same_path,
        "--markdown",
        str(tmp_path / "sub" / ".." / "stats.out"),
    )
    assert proc.returncode == 2
    assert "must not point to the same path" in proc.stderr
    assert not same_path.exists()
    assert not normalized_same.exists()

    proc = _run_cli(log_path, "--json", "-", "--markdown", "-")
    assert proc.returncode == 2
    assert "cannot both write to stdout" in proc.stderr

    proc = _run_cli(log_path, "--out-dir", tmp_path / "out", "--json", tmp_path / "x.json")
    assert proc.returncode == 2
    assert "use either --out-dir" in proc.stderr

    proc = _run_cli(log_path, "--position-grid", "0")
    assert proc.returncode == 2
    assert "--position-grid must be >= 1" in proc.stderr

    proc = _run_cli(tmp_path / "missing.jsonl")
    assert proc.returncode == 2
    assert "file not found" in proc.stderr
