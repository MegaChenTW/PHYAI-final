"""Tests for the first measured closing event, independent of the outcome."""

import csv
import pytest

from report.closing import BANDS, first_closing, summarize


def fixture_rows(episode=4):
    summary = {
        "episode": str(episode),
        "end_step": "49",
        "first_clearance_step": "",
        "run_id": "A",
        "official_status": "failed",
    }
    rows = [
        {
            "run_id": "A",
            "episode": str(episode),
            "step": str(step),
            "finger_gap_m": "0.075"
            if 30 <= step <= 35 or 37 <= step <= 43
            else "0.060",
            "ee_x_m": "0.006",
            "ee_y_m": "-0.008",
            "blue_x_m": "0.0",
            "blue_y_m": "0.0",
        }
        for step in range(50)
    ]
    return summary, rows


def test_measure_first_close_after_initialization():
    episode, rows = fixture_rows()
    r = first_closing(episode, rows)
    assert r["step"] == 36 and r["distance_mm"] == 10
    assert r["dy_mm"] == -8 and r["band"] == BANDS[0]
    assert not r["hit"] and not r["clearance"]
    rows[32]["finger_gap_m"] = "0.073"
    rows[44]["ee_x_m"], rows[44]["ee_y_m"] = "0.025", "0"
    r = first_closing(episode, rows)
    assert r["step"] == 44 and r["band"] == BANDS[1]


@pytest.mark.parametrize("step,key", [(33, "finger_gap_m"), (36, "ee_y_m")])
def test_missing_hand_information_does_not_fall_through_to_later_attempt(step, key):
    episode, rows = fixture_rows()
    rows[step][key] = ""
    r = first_closing(episode, rows)
    assert r["band"] == "unobserved" and r["distance_mm"] is None


def test_incomplete_or_unphysical_trace():
    episode, rows = fixture_rows()
    with pytest.raises(ValueError, match="Incomplete"):
        first_closing(episode, rows[:-1])
    rows[35]["finger_gap_m"] = "nan"
    with pytest.raises(ValueError, match="finger"):
        first_closing(episode, rows)


def test_unobserved_trials_remain_in_summary(tmp_path):
    e1, r1 = fixture_rows()
    e2, r2 = fixture_rows(8)
    for r in r2:
        r["finger_gap_m"] = "0.08"
    e2["first_clearance_step"] = "42"
    e2["official_status"] = "succeeded"
    path = tmp_path / "trajectory.csv"
    with path.open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(r1[0]))
        w.writeheader()
        w.writerows(r1 + r2)
    s = summarize([e1, e2], path)
    assert s["observed"] == 1 and s["median_mm"] == 10
    assert s["groups"][BANDS[-1]]["hit"]["successes"] == 1
    assert s["groups"][BANDS[1]]["clearance"]["rate"] is None
    with pytest.raises(ValueError, match="unknown"):
        summarize([e1], path)
