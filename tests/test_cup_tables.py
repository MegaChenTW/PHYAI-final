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
