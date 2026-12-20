"""Check that portable tables retain empty cells and use official denominators."""

import pytest

from report.tables import bins, score
from scripts.cup_eval.report import rate


def test_empty_intervals_and_zero_hits_are_different():
    assert score(rate(0, 0))["rate"] == "N/A"
    assert score(rate(0, 2))["rate"] == 0
    with pytest.raises(ValueError, match="Empty"):
        score(dict(rate(0, 0), wilson_high=0))
    with pytest.raises(ValueError, match="score"):
        score(dict(rate(0, 2), rate=1))


@pytest.mark.parametrize(
    "axis,width", [("blue_cup", 4), ("pink_cup", 4), ("rect_light", 3)]
)
def test_export_preserves_grid_and_checks_totals(axis, width):
    grid = [
        dict(i=i, j=j, episodes=i, covered=i >= 2, **rate(0, 0))
        for i in range(width)
        for j in range(width)
    ]
    grid[1].update(rate(2, 3))
    overall = rate(2, 3)
    entries = list(bins(axis, grid, overall))
    assert entries[width]["successes"] == 2
    assert entries[0]["wilson_low"] == "N/A"
    with pytest.raises(ValueError, match="regional"):
        list(bins(axis, grid, rate(2, 4)))
    with pytest.raises(ValueError, match="duplicated"):
        list(bins(axis, grid[1:] + grid[1:2], overall))
    grid[1]["covered"] = True
    with pytest.raises(ValueError, match="coverage"):
        list(bins(axis, grid, overall))


def test_unknown_failures_keep_measured_subgroups():
    from report.evidence import failure_observations

    row = dict(
        official_status="failed",
        failure_stage="unknown",
        finding="Observed motion",
        min_finger_gap_m="0.01",
        max_blue_xy_shift_m="0.140",
        first_clearance_step="",
    )
    rows = [
        row,
        dict(row, min_finger_gap_m="", max_blue_xy_shift_m="0.08"),
        dict(
            row,
            finding="Uncertain",
            min_finger_gap_m="0.055",
            max_blue_xy_shift_m="",
            first_clearance_step="420",
        ),
        {"official_status": "succeeded"},
    ]
    a, b = failure_observations(rows, {"unknown": 3})
    assert a["stage"] == "unknown" and a["trials"] == 2
    assert a["median_max_shift_mm"] == 110 and a["shift_observed"] == 2
    assert a["gap_at_most_10mm"] == 1 and a["gap_observed"] == 1
    assert b["sustained_clearance"] == 1 and b["median_max_shift_mm"] is None
    with pytest.raises(ValueError, match="categories"):
        failure_observations(rows, {"grasp": 3})
    with pytest.raises(ValueError, match="finite"):
        failure_observations([dict(row, min_finger_gap_m="nan")], {"unknown": 1})
    with pytest.raises(ValueError, match="aborted"):
        failure_observations([{"official_status": "aborted"}], {})
