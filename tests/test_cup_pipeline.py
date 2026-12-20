import csv
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from scripts.cup_pipeline.check_collection import summarize
from scripts.store import _write_json


def test_export_light_cells(tmp_path):
    path = tmp_path / "check.json"
    _write_json(
        SimpleNamespace(json=path),
        SimpleNamespace(
            to_dict=lambda: {"cells": {(0, 1): {"intensity": Decimal("2500.5")}}}
        ),
    )
    assert json.loads(path.read_text()) == {"cells": {"[0, 1]": {"intensity": 2500.5}}}


def test_quota_and_failed_slot(tmp_path):
    (tmp_path / "meta/episodes").mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text('{"total_episodes":1}')
    rows = [
        dict(
            type="result",
            episode=i,
            env_id=i,
            status=status,
            reason=reason,
            first_strict_step=None,
            strict_success=strict,
        )
        for i, (status, reason, strict) in enumerate(
            [
                ("failed", "final_geometry", False),
                ("succeeded", "state_machine_done", True),
                ("failed", "quota_complete", True),
            ]
        )
    ]
    (tmp_path / "audit.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    )
    with pytest.raises(ValueError):
        summarize(tmp_path, tmp_path, 2)
    assert summarize(tmp_path, tmp_path, 1) == {
        "accepted": 1,
        "quota_complete": 1,
        "final_geometry": 1,
    }
    with (tmp_path / "attempts.csv").open() as fp:
        assert [r["episode"] for r in csv.DictReader(fp)] == ["", "0", ""]


def test_measure_settling_and_identity(tmp_path):
    import pandas as pd
    from scripts.cup_pipeline.collection_evidence import measure

    (tmp_path / "data").mkdir()
    (tmp_path / "meta/episodes").mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text('{"total_episodes":1}')
    header = dict(
        type="header",
        run_id="run",
        experiment_id="demo",
        mode="generate",
        controller="state_machine",
        seed=17,
        num_envs=1,
    )
    common = dict(run_id="run", episode=0, env_id=0)
    pink = [9.12, 6.42, 0.964]
    start = [8.952, 6.511, 0.966]
    end = [9.123, 6.411, 1.056]
    rows = [
        header,
        dict(
            **common,
            type="reset",
            step=0,
            blue_xyz=[8.949, 6.511, 1.0],
            pink_xyz=[9.12, 6.42, 1.0],
        ),
        dict(**common, type="step", step=6, blue_xyz=start, pink_xyz=pink),
        dict(
            **common,
            type="result",
            step=7,
            blue_xyz=end,
            pink_xyz=pink,
            status="succeeded",
            strict_success=True,
            reason="state_machine_done",
            first_strict_step=7,
        ),
    ]
    (tmp_path / "audit.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    )
    summarize(tmp_path, tmp_path, 1)
    df = pd.DataFrame(
        {
            "episode_index": [0, 0],
            "frame_index": [0, 1],
            "object_position.blue_cup": [start, end],
            "object_position.pink_cup": [pink, pink],
        }
    )
    file = tmp_path / "data" / "frames.parquet"
    df.to_parquet(file, index=False)
    stats, starts = measure(tmp_path, tmp_path)
    assert stats["changed_either_cell"] == 1
    assert stats["drift"]["blue_cup"]["median_mm"] == pytest.approx(3)
    assert stats["drift"]["pink_cup"]["cell_changes"] == 0
    assert starts[0]["attempt"] == 1 and starts[0]["episode"] == 0
    df["object_position.blue_cup"] = [end, start]
    df.to_parquet(file, index=False)
    with pytest.raises(AssertionError, match="blue_cup in episode 0"):
        measure(tmp_path, tmp_path)


def test_joint_nearest_must_match_both_cups_in_same_episode():
    import numpy as np
    from scripts.cup_pipeline.proximity import nearest_mm

    demos = np.array(
        [
            [[0.0, 0.0], [0.30, 0.0]],
            [[0.10, 0.0], [0.4, 0.0]],
            [[0.03, 0.04], [0.37, 0.0]],
        ]
    )
    # Separate nearest neighbors would both give zero. The best shared row has a 50 mm maximum.
    idx, distance = nearest_mm(demos, [[0.0, 0.0], [0.40, 0.0]])
    assert idx == 2
    assert distance == pytest.approx(50.0)


def test_official_marginal_coverage_can_include_unseen_pair():
    from scripts.cup_pipeline.proximity import cells, grids, included

    a = cells(((8.80, 6.38), (9.0, 6.58)))
    b = cells(((9.0, 6.58), (9.20, 6.43)))
    assert a == ((0, 0), (0, 3))
    assert b == ((3, 3), (3, 1))
    support = grids([a, a, b, b])
    assert included((a[0], b[1]), support)
    outside = cells(((9.001, 6.58), (9.20, 6.43)))
    assert not included(outside, support)


def test_viewer_uses_a_paired_win_and_a_separate_failure():
    from scripts.cup_pipeline.replay import choices

    def case(i, won, lift):
        return {
            "episode": i,
            "official_status": "succeeded" if won else "failed",
            "first_clearance_step": "300" if lift else "",
        }

    base = {i: case(i, i == 0, False) for i in range(4)}
    candidate = {i: case(i, i < 2, i != 2) for i in range(4)}
    slots = choices(base, candidate)
    assert slots == {
        "baseline": base[1],
        "selected": candidate[1],
        "failure": candidate[3],
    }
    assert choices(base, base)["selected"] == base[0]
    for row in candidate.values():
        row["official_status"] = "failed"
    assert choices(base, candidate)["selected"] == candidate[0]
    assert choices(base, candidate)["failure"] == candidate[1]
    with pytest.raises(ValueError, match="complete"):
        choices(base, {0: candidate[0]})


def test_viewer_preserves_original_clip_and_refuses_to_replace_it(tmp_path):
    from scripts.cup_pipeline.replay import write_clips

    path = tmp_path / "original.mp4"
    path.write_bytes(b"xxxxftyp0123")
    clip = dict(
        path=path,
        failure_stage="unknown",
        experiment_id="e1_final",
        seed=95173,
        episode=9,
        official_status="failed",
        model="e1",
        horizon=100,
        weights="a" * 64,
    )
    slots = {"baseline": clip}
    manifest = write_clips(slots, tmp_path)
    assert write_clips(slots, tmp_path) == manifest
    assert (tmp_path / "rec-baseline.mp4").read_bytes() == path.read_bytes()
    assert "trial 9" in manifest["baseline"]["caption"]
    path.write_bytes(b"xxxxftyp0124")
    with pytest.raises(ValueError, match="different run"):
        write_clips(slots, tmp_path)


def test_development_tie_breaker_uses_horizon_then_run_id():
    from report.selection import rank

    configs = {k: {"horizon": v} for k, v in (("e4", 25), ("e3", 100), ("e1", 100))}
    assert rank(configs, {"e4": 1, "e3": 1, "e1": 1}) == "e1"
    assert rank(configs, {"e4": 1, "e3": 1, "e1": 0}) == "e3"
    assert rank(configs, {"e4": 2, "e3": 1, "e1": 1}) == "e4"
    with pytest.raises(ValueError, match="Missing"):
        rank(configs, {"e4": 0})


def test_review_reuses_files_without_overwriting_slots(tmp_path):
    from scripts.cup_pipeline.trial_catalog import digest, mount

    for name in ("one", "two"):
        (tmp_path / name).write_bytes(name.encode())
    original = tmp_path / "one"
    for _ in range(2):
        assert mount(tmp_path, "dev-e1-0", original) == digest(original)
    with pytest.raises(ValueError, match="Conflicting"):
        mount(tmp_path, "dev-e1-0", tmp_path / "two")
    assert (tmp_path / "trial-dev-e1-0.mp4").samefile(original)
    assert original.read_bytes() == b"one"


def test_hit_gaps_are_descriptive_and_do_not_change_the_score(tmp_path, monkeypatch):
    from report import evidence

    monkeypatch.setattr(evidence, "ROOT", tmp_path)
    monkeypatch.setattr(evidence, "SOURCES", {})
    audit = tmp_path / "audit.jsonl"
    hits = [
        {
            "type": "result",
            "episode": i,
            "status": "succeeded",
            "strict_success": True,
            "reason": "terminated",
            "first_strict_step": 480,
            "step": 480,
            "sim_time_s": 8.0,
            "finger_pos": fingers,
            "delta_xyz": [0, 0.01, 0.09],
        }
        for i, fingers in enumerate(
            ([0.025, 0.025], [0.039, 0.040], [0.034, 0.036], None)
        )
    ]
    audit.write_text("".join(json.dumps(h, separators=(",", ":")) + "\n" for h in hits))
    clips = [{"episode": h["episode"], "official_status": "succeeded"} for h in hits]
    report = evidence.hit_positions(tmp_path, clips)
    assert report["at_most_60_mm"] == report["at_least_75_mm"] == report["missing"] == 1
    assert len(report["episodes"]) == 4
    with pytest.raises(ValueError, match="Terminal hand sample"):
        evidence.hit_positions(tmp_path, clips[1:])
