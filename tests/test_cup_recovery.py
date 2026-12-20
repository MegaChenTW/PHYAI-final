"""Recovery checks include unused successes and the tail of the longer run."""

import copy
import json

import numpy as np
import pytest

from report.acquisition import light_draws
from report.recovery import compare, verify_arm, verify_schedule


def example_schedule(seed, delay):
    draws = np.asarray(
        list(light_draws(seed, 12, wide=True)), dtype=np.float32
    ).tolist()
    return [
        dict(
            batch=i,
            durations=[160, 80 + shift, 20, 100, 120, 40, 80 - shift],
            lights=draws[i * 4 : i * 4 + 4],
        )
        for i, shift in enumerate((delay, 0, 0))
    ]


def test_matched_lights_are_checked_for_every_slot():
    journal = example_schedule(1107, 15)
    assert len(verify_schedule(journal, 1107, 12, 15)) == 12
    with pytest.raises(ValueError, match="schedule"):
        verify_schedule(journal, 1107, 12, 0)
    with pytest.raises(ValueError, match="Incomplete"):
        verify_schedule(journal, 1107, 10, 15)
    journal[2]["lights"][0][1] += 1
    with pytest.raises(ValueError, match="lighting"):
        verify_schedule(journal, 1107, 12, 15)


def test_common_rounds_are_paired_and_tail_is_retained():
    baseline = [
        dict(start=[i], gap=i < 4, accepted=i == 2, terminal=i in (2, 6))
        for i in range(8)
    ]
    shifted = copy.deepcopy(baseline)
    shifted.extend(
        [dict(start=[i], gap=False, accepted=True, terminal=True) for i in range(8, 12)]
    )
    shifted[2]["terminal"] = shifted[2]["accepted"] = False
    shifted[0]["terminal"] = shifted[0]["accepted"] = True
    result = compare(baseline, shifted)
    assert result["extra"] == [0, 4]
    assert result["common"] == 8
    assert result["blue_gap"]["gained"] == result["blue_gap"]["lost"] == 1
    assert result["other"]["both_succeeded"] == 1
    assert result["other"]["both_accepted"] == 0
    assert result["delayed"] == {"blue_gap": 1, "other": 4}
    shifted[3]["start"] = [2]
    with pytest.raises(ValueError, match="Mismatched"):
        compare(baseline, shifted)
    with pytest.raises(ValueError, match="full rounds"):
        compare(baseline, shifted[:7])


def test_check_phases_and_respect_quota(tmp_path, monkeypatch):
    (tmp_path / "reference.csv").write_text("frozen")
    (tmp_path / "feedback.csv").write_text("frozen")
    monkeypatch.setattr("report.recovery.replay_positions", lambda *a, **kw: None)
    journal = example_schedule(1107, 15)[:1]
    (tmp_path / "recovery.jsonl").write_text(json.dumps(journal[0]) + "\n")
    events = [
        dict(
            type="header",
            mode="generate",
            controller="state_machine",
            run_id="r",
            seed=1107,
            num_envs=4,
        )
    ]
    for k in range(4):
        row = dict(run_id="r", episode=k)
        events.append(
            dict(**row, type="reset", blue_xyz=[8.82, 6.57, 1], pink_xyz=[9.15, 6.5, 1])
        )
        t = 0
        for phase, count in enumerate(journal[0]["durations"]):
            for _ in range(count):
                t += 1
                events.append(dict(**row, type="step", step=t, phase=phase))
        events.append(
            dict(
                **row,
                type="result",
                step=t,
                delta_xyz=[0, 0, 0.091],
                strict_success=True,
                reason="state_machine_done" if k < 2 else "quota_complete",
                status="succeeded" if k < 2 else "failed",
            )
        )

    def run():
        (tmp_path / "audit.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in events)
        )
        return verify_arm(tmp_path, tmp_path / "feedback.csv", 15, target=2)

    assert [r["accepted"] for r in run()] == [True, True, False, False]
    events[-1]["status"] = "succeeded"
    with pytest.raises(ValueError, match="skipped"):
        run()
    events[-1]["status"] = "failed"
    events[-1]["delta_xyz"][0] = 0.021
    with pytest.raises(ValueError, match="terminal"):
        run()
    events[256]["phase"] = 2
    with pytest.raises(ValueError, match="phase"):
        run()
