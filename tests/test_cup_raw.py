"""Boundary and integrity checks for the independent raw-position audit."""

import json

import pytest

from report.check_raw import cells, verify_steps


def test_edges_and_outliers():
    assert cells(((8.8, 6.43), (9.2, 6.58), (8000, 3000))) == [(0, 1), (3, 3), (2, 0)]
    assert cells(((9.004, 6.4), (8.99, 6.5), (2499, 4500))) == [None, None, None]


def event(kind, step, d):
    return dict(
        type=kind,
        episode=0,
        env_id=0,
        step=step,
        sim_time_s=step / 60,
        pink_xyz=[9, 6.5, 1],
        blue_xyz=[9 + d[0], 6.5 + d[1], 1 + d[2]],
        delta_xyz=d,
        strict_success=kind != "reset",
    )


def fixture(delta=(0.02, -0.02, 0.08)):
    reset = event("reset", 0, (-0.1, 0, 0))
    info = dict(
        object_position=dict(blue_cup=reset["blue_xyz"], pink_cup=reset["pink_xyz"]),
        lighting=dict(rect_light=[4600, 5000]),
    )
    step = event("step", 1, delta)
    result = dict(
        step,
        type="result",
        first_strict_step=1,
        status="succeeded",
        frames=1,
        reason="terminated",
    )
    return [dict(factors=info, status="succeeded")], [
        dict(num_envs=8, step_dt=1 / 60, video_stride=5, video_fps=12),
        reset,
        step,
        result,
    ]


def run(tmp_path, rows, events):
    path = tmp_path / "audit.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in events))
    return verify_steps(path, rows)


@pytest.mark.parametrize("d", [(0.02, -0.02, 0.08), (-0.02, 0.02, 0.1)])
def test_inclusive_success_tolerances(tmp_path, d):
    assert run(tmp_path, *fixture(d)) == 1


@pytest.mark.parametrize(
    "d", [(0.0201, 0, 0.09), (0, -0.0201, 0.09), (0, 0, 0.07999), (0, 0, 0.1001)]
)
def test_reject_inconsistent_geometry(tmp_path, d):
    with pytest.raises(ValueError, match="Geometry mismatch"):
        run(tmp_path, *fixture(d))


def test_missing_frame_or_verdict(tmp_path):
    rows, events = fixture()
    with pytest.raises(ValueError, match="Missing result"):
        run(tmp_path, rows, events[:-1])
    with pytest.raises(ValueError, match="Broken step sequence"):
        run(tmp_path, rows, events[:-1] + [event("step", 2, (0, 0, 0.09))])
    rows[0]["status"] = "failed"
    with pytest.raises(ValueError, match="Wrong score"):
        run(tmp_path, rows, events)


def test_timeout_requires_all_steps(tmp_path):
    rows, events = fixture()
    rows[0]["status"] = "failed"
    events = events[:2] + [
        dict(event("step", j, (-0.1, 0, 0)), strict_success=False)
        for j in range(1, 1201)
    ]
    end = dict(
        events[-1],
        type="result",
        first_strict_step=None,
        status="failed",
        frames=240,
        reason="time_out",
    )
    assert run(tmp_path, rows, events + [end]) == 1200
    with pytest.raises(ValueError, match="Invalid timeout"):
        run(tmp_path, rows, events[:-1] + [dict(end, step=1199, sim_time_s=1199 / 60)])
