"""CPU round trips through the actual cup capture and official log writers."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packages/simulator/src"))

from scripts.cup_trace.__main__ import main  # noqa: E402
from simulator.utils.cup_capture import CupCapture  # noqa: E402
from simulator.utils.rollout_log import RolloutLogWriter  # noqa: E402


class Scene(dict):
    def __init__(self, n):
        super().__init__()
        self.env_origins = torch.arange(n)[:, None] * torch.tensor([15.0, 0.0, 0.0])
        self["ee_frame"] = SimpleNamespace(
            data=SimpleNamespace(target_frame_names=["tool", "end_effector"], target_pos_w=torch.zeros(n, 2, 3))
        )
        self.sensors = {"ee_frame": self["ee_frame"]}
        for name in ("blue_cup", "pink_cup"):
            self[name] = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(n, 3)))
        self["robot"] = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(n, 9)))

    def move(self, cases, step):
        for e, case in enumerate(cases):
            x, z, pink_x = 0.0, 1.0 if step == 0 else 0.967, 0.2
            gap, hand_z = 0.08, 0.20
            if case != "approach" and step >= 14:
                hand_z = 0.015
            if step >= 17 and case not in ("approach", "open"):
                gap = 0.004 if case == "grasp" else 0.045
            if case in ("lift", "spike") and step >= 20:
                z += 0.04 if case == "lift" else (0.12 if step == 20 else 0.0)
            if (
                case in ("transport", "alignment", "aligned", "release", "reopened", "success", "drop")
                and step >= 20
            ):
                x = min(max(step - 23, 0) / 5, 1.0) * {"transport": 0.09, "alignment": 0.16, "drop": 0.09}.get(
                    case, 0.2
                )
                z += 0.14
                if case in ("release", "reopened") and step >= 32:
                    gap = 0.08
                    if case == "release" and step > 32:
                        hand_z, z, x = 0.18, 0.974, 0.24
                if case == "drop" and step >= 31:
                    # A subsequent slide over the target should not imply alignment while lifted.
                    z, x = 0.967, 0.2
                if case == "success" and step == 40:
                    z = 1.054
            if case == "disturbed" and step >= 22:
                pink_x += 0.1
            origin = self.env_origins[e]
            self["blue_cup"].data.root_pos_w[e] = origin + torch.tensor([x, 0.0, z])
            self["pink_cup"].data.root_pos_w[e] = origin + torch.tensor([pink_x, 0.0, 1.0 if step == 0 else 0.964])
            self["ee_frame"].data.target_pos_w[e, 1] = origin + torch.tensor([x, 0.0, z + hand_z])
            self["robot"].data.joint_pos[e, -2:] = gap / 2


def write_case(root, monkeypatch, cases, *, video=False):
    header = dict(
        task="Public-CupStacking-Eval-v0", seed=42, checkpoint="mock/000010/pretrained_model", num_envs=len(cases)
    )
    audit, official = root / "audit.jsonl", root / "rollout.jsonl"
    monkeypatch.setenv("CUP_AUDIT", str(audit))
    monkeypatch.setenv("CUP_EXPERIMENT_ID", "fixture")
    monkeypatch.delenv("CUP_LIVE_PATH", raising=False)
    monkeypatch.delenv("CUP_RECORD_DIR", raising=False)
    if video:
        monkeypatch.setenv("CUP_RECORD_DIR", str(root / "clips"))
    scene = Scene(len(cases))
    scene.move(cases, 0)
    cfg = SimpleNamespace(seed=42, tracked_object_names=["blue_cup", "pink_cup"])
    images = {name: torch.zeros(len(cases), 32, 48, 3, dtype=torch.uint8) for name in ("front", "wrist")}
    env = SimpleNamespace(
        cfg=cfg,
        scene=scene,
        obs_buf={"policy": images},
        num_envs=len(cases),
        step_dt=0.05,
        recorder_manager=SimpleNamespace(record_pre_reset=lambda ids: None),
    )
    options = SimpleNamespace(
        task=header["task"], policy_type="lerobot-act", policy_checkpoint_path=header["checkpoint"]
    )
    log = RolloutLogWriter(official, header)
    observer = CupCapture(env, options, rollout_log=official)
    observer.start_round(0, len(cases))
    with observer.observe_resets():
        for step in range(1, 41):
            scene.move(cases, step)
            images["front"][..., 0] = step * 5
            images["wrist"][..., 2] = 235
            terminated = torch.tensor([case == "success" and step == 40 for case in cases])
            done = torch.tensor(
                [case != "aborted" and step == (35 if case == "approach" else 40) for case in cases]
            )
            if done.any():
                env.recorder_manager.record_pre_reset(done.nonzero().flatten())
            observer.step(newly_done=done, terminated=terminated)
    observer.close()
    for i, case in reversed(list(enumerate(cases))):
        status = {"success": "succeeded", "aborted": "aborted"}.get(case, "failed")
        log.write_episode(
            i, status, {"object_position": {"blue_cup": [0.0, 0.0, 1.0], "pink_cup": [0.2, 0.0, 1.0]}}
        )
    log.close()
    return audit, official


def read_csv(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def cli(tmp_path, *options, name="analysis", compare=True):
    args = ["--audit", str(tmp_path / "audit.jsonl"), "--out-dir", str(tmp_path / name), *options]
    if compare:
        args += ["--rollout-log", str(tmp_path / "rollout.jsonl")]
    return main(args)


def test_interleaved_stage_order_and_official_comparison(tmp_path, monkeypatch):
    cases = [
        "approach",
        "grasp",
        "lift",
        "transport",
        "alignment",
        "release",
        "aligned",
        "success",
        "aborted",
        "reopened",
        "spike",
        "open",
        "partial",
        "disturbed",
        "drop",
    ]
    write_case(tmp_path, monkeypatch, cases)
    assert cli(tmp_path) == 0
    root = tmp_path / "analysis"
    rows = read_csv(root / "episodes.csv")
    assert [r["failure_stage"] for r in rows] == [
        "approach",
        "grasp",
        "lift",
        "transport",
        "alignment",
        "release",
        "unknown",
        "",
        "",
        "unknown",
        "unknown",
        "grasp",
        "unknown",
        "unknown",
        "transport",
    ]
    assert all(r["status_match"] == "True" and r["outcome_source"] == "official" for r in rows)
    assert rows[0]["end_step"] == "35" and rows[1]["end_step"] == "40"
    assert rows[5]["evidence_step"] == "32" and rows[5]["first_strict_step"] == ""
    assert rows[7]["strict_final"] == "True" and rows[7]["first_strict_step"] == "40"
    assert rows[8]["outcome"] == "aborted"
    assert float(rows[2]["peak_rise_m"]) == pytest.approx(0.04, abs=1e-6)
    assert float(rows[2]["baseline_blue_z_m"]) == pytest.approx(0.967, abs=1e-6)
    summary = json.loads((root / "summary.json").read_text())
    assert summary["official"] == {"failed": 13, "succeeded": 1, "aborted": 1}
    assert sum(summary["failure_stages"].values()) == 13
    assert not summary["issues"]
    traj = read_csv(root / "trajectory.csv")
    assert len(traj) == len(cases) * 41 - 5
    assert traj[0]["step"] == "0" and traj[-1]["step"] == "40"
    assert float(traj[36]["ee_z_m"]) == pytest.approx(1.2)
    assert float(traj[36]["finger_gap_m"]) == pytest.approx(0.08)
    assert not (root / "frames").exists()


def test_legacy_missing_hand_and_ambiguous_reopening(tmp_path, monkeypatch):
    audit, _ = write_case(tmp_path, monkeypatch, ["approach", "grasp", "lift", "release", "transport", "alignment"])
    records = read_jsonl(audit)
    for row in records:
        for key in ("attempt", "ee_xyz", "finger_pos"):
            row.pop(key, None)
    write_jsonl(audit, records)
    assert cli(tmp_path) == 0
    rows = read_csv(tmp_path / "analysis/episodes.csv")
    assert [r["failure_stage"] for r in rows] == ["unknown"] * 4 + ["transport", "alignment"]
    assert all(r["min_ee_blue_m"] == r["max_finger_gap_m"] == "" for r in rows)
    assert "No lift observed" in rows[0]["finding"]
    assert rows[0]["evidence_step"] == ""


def test_partial_telemetry_and_stale_snapshots_do_not_create_labels(tmp_path, monkeypatch):
    audit, _ = write_case(tmp_path, monkeypatch, ["grasp", "release", "transport", "approach", "lift"])
    data = read_jsonl(audit)
    for r in data:
        if r.get("episode") == 0 and r["step"] == 22:
            r.pop("finger_pos")
        elif r.get("episode") == 1 and r["step"] == 32:
            r.pop("ee_xyz")
        elif r.get("episode") == 2 and r["step"] == 20:
            r.update(blue_xyz=None, pink_xyz=None, delta_xyz=None, strict_success=None)
        elif r.get("episode") == 3 and r["type"] == "result":
            r["delta_xyz"] = [0, 0, 0]
    data = [r for r in data if not (r.get("episode") == 4 and r["step"] == 21)]
    write_jsonl(audit, data)
    assert cli(tmp_path) == 1
    rows = read_csv(tmp_path / "analysis/episodes.csv")
    assert all(r["failure_stage"] == "unknown" for r in rows)
    assert not rows[0]["issues"] and not rows[1]["issues"]
    assert all(r["issues"] for r in rows[2:])


def test_score_mismatch_and_unmatched_ids_are_visible(tmp_path, monkeypatch):
    _, log = write_case(tmp_path, monkeypatch, ["success", "grasp", "lift"])
    data = read_jsonl(log)
    for row in data:
        if row.get("episode") == 0:
            row["status"] = "failed"
        if row.get("episode") == 1:
            row["factors"]["object_position"]["blue_cup"][0] += 0.01
        if row.get("episode") == 2:
            row["episode"] = 3
    write_jsonl(log, data)
    assert cli(tmp_path) == 1
    rows = read_csv(tmp_path / "analysis/episodes.csv")
    assert rows[0]["outcome"] == "failed" and rows[0]["audit_status"] == "succeeded"
    assert "terminal strict mismatch" in rows[0]["issues"] and rows[0]["status_match"] == "False"
    assert rows[1]["issues"] == "blue reset mismatch"
    assert rows[2]["issues"] == "missing official episode"
    assert rows[3]["issues"] == "missing audit episode"
    assert all(r["failure_stage"] == "unknown" for r in rows)


def test_appended_runs_and_header_validation(tmp_path, monkeypatch):
    audit, log = write_case(tmp_path, monkeypatch, ["grasp"])
    data = read_jsonl(audit)
    write_jsonl(audit, data + [dict(row, run_id="second") for row in data])
    with pytest.raises(SystemExit, match="2"):
        cli(tmp_path)
    assert cli(tmp_path, "--run-id", "second") == 0
    assert read_csv(tmp_path / "analysis/episodes.csv")[0]["run_id"] == "second"
    with pytest.raises(SystemExit, match="2"):
        cli(tmp_path, "--run-id", "second")  # No accidental overwrite.
    rows = read_jsonl(log)
    rows[0]["seed"] = 100
    write_jsonl(log, rows)
    with pytest.raises(SystemExit, match="2"):
        cli(tmp_path, "--run-id", "second", name="other")


def test_collector_status_does_not_override_geometry(tmp_path, monkeypatch):
    audit, _ = write_case(tmp_path, monkeypatch, ["grasp"])
    data = read_jsonl(audit)
    data[0].update(mode="generate", controller="state_machine", checkpoint=None, rollout_log=None)
    data[-1].update(status="succeeded", reason="state_machine_done")
    write_jsonl(audit, data)
    assert cli(tmp_path, compare=False) == 0
    row = read_csv(tmp_path / "analysis/episodes.csv")[0]
    assert row["audit_status"] == "succeeded" and row["strict_final"] == "False"
    assert row["official_status"] == "" and row["outcome_source"] == "final_geometry"
    assert row["failure_stage"] == "grasp"


def test_evidence_uses_actual_decoded_frame_before_auto_reset(tmp_path, monkeypatch):
    write_case(tmp_path, monkeypatch, ["grasp", "success"], video=True)
    assert cli(tmp_path, "--frames", "--frame-episodes", "1") == 0
    folder = tmp_path / "analysis"
    rows = read_csv(folder / "evidence.csv")
    assert {r["episode"] for r in rows} == {"1"}
    hit = next(r for r in rows if r["role"] == "strict_hit")
    assert (hit["requested_step"], hit["frame_step"], hit["frame_index"]) == ("40", "38", "19")
    with av.open(hit["video"]) as clip:
        original = list(clip.decode(video=0))[-1].to_ndarray(format="rgb24")
    with Image.open(folder / hit["image"]) as evidence:
        assert evidence.height > original.shape[0] and evidence.width >= original.shape[1]
        x = (evidence.width - original.shape[1]) // 2
        np.testing.assert_array_equal(np.asarray(evidence)[104:136, x : x + 96], original)
    assert not list((folder / "frames").glob("episode-000000*"))


def test_untrusted_manifest_and_missing_clips_preserve_the_report(tmp_path, monkeypatch):
    write_case(tmp_path, monkeypatch, ["release"], video=True)
    (manifest,) = (tmp_path / "clips").glob("*/metadata.jsonl")
    data = read_jsonl(manifest)
    data[0]["run_id"] = "other"
    write_jsonl(manifest, data)
    assert cli(tmp_path, "--frames") == 1
    assert not (tmp_path / "analysis/frames").exists()
    assert read_csv(tmp_path / "analysis/episodes.csv")[0]["failure_stage"] == "release"
    summary = json.loads((tmp_path / "analysis/summary.json").read_text())
    assert "run_id" in summary["evidence_errors"][0]


def test_closing_or_opening_at_the_wrong_time_is_not_release(tmp_path, monkeypatch):
    audit, _ = write_case(tmp_path, monkeypatch, ["release", "lift", "aligned"])
    records = read_jsonl(audit)
    for row in records:
        if row.get("episode") == 0 and row["step"] == 32:
            # Reopening happened away from blue. Being open again one sample later is insufficient.
            row["ee_xyz"][0] += 0.10
        if row.get("episode") == 1 and row["step"] >= 20:
            # Blue bobbed up while the hand stayed low.
            row["ee_xyz"][2] = 0.982
        if row.get("episode") == 2 and row["step"] >= 32:
            # Implausible finger units may not serve as opening evidence.
            row["finger_pos"] = [40.0, 40.0]
    write_jsonl(audit, records)
    assert cli(tmp_path) == 0
    rows = read_csv(tmp_path / "analysis/episodes.csv")
    assert all(r["failure_stage"] == "unknown" for r in rows)
    assert float(rows[2]["max_finger_gap_m"]) == pytest.approx(0.08)


def test_result_only_manifest_and_interrupted_attempt_are_incomplete(tmp_path, monkeypatch):
    audit, _ = write_case(tmp_path, monkeypatch, ["approach", "grasp", "alignment"])
    rows = [r for r in read_jsonl(audit) if (r.get("episode"), r["type"]) not in {(0, "step"), (1, "result")}]
    for row in rows:
        if row.get("episode") == 2 and row["step"] == 7:
            row["strict_success"] = True
    write_jsonl(audit, rows)
    assert cli(tmp_path) == 1
    rows = read_csv(tmp_path / "analysis/episodes.csv")
    assert all(r["failure_stage"] == "unknown" for r in rows)
    assert "incomplete step sequence" in rows[0]["issues"]
    assert "missing result" in rows[1]["issues"]
    assert "inconsistent strict verdict" in rows[2]["issues"]


def test_transient_collection_hit_is_not_a_success_or_a_release_inference(tmp_path, monkeypatch):
    audit, _ = write_case(tmp_path, monkeypatch, ["aligned"])
    data = read_jsonl(audit)
    data[0].update(mode="generate", controller="state_machine", checkpoint=None, rollout_log=None)
    for row in data:
        if row.get("step") == 32:
            row["blue_xyz"][2] = row["pink_xyz"][2] + 0.09
            row["delta_xyz"] = [0.0, 0.0, 0.09]
            row["strict_success"] = True
    data[-1].update(status="succeeded", reason="state_machine_done", first_strict_step=32)
    write_jsonl(audit, data)
    assert cli(tmp_path, compare=False) == 0
    row = read_csv(tmp_path / "analysis/episodes.csv")[0]
    assert row["first_strict_step"] == "32" and row["strict_final"] == "False"
    assert row["failure_stage"] == "unknown" and "transient" in row["finding"]


@pytest.mark.parametrize("problem", ["wrong slot", "duplicate result", "wrong time", "invalid JSON"])
def test_malformed_audit_rejected_before_outputs(tmp_path, monkeypatch, problem):
    audit, _ = write_case(tmp_path, monkeypatch, ["approach", "grasp"])
    data = read_jsonl(audit)
    if problem == "wrong slot":
        data[3]["env_id"] = 1
    if problem == "duplicate result":
        data.append(data[-1])
    if problem == "wrong time":
        data[2]["sim_time_s"] = 42
    write_jsonl(audit, data)
    if problem == "invalid JSON":
        with audit.open("a") as out:
            out.write('{"')
    with pytest.raises(SystemExit, match="2"):
        cli(tmp_path)
    assert not (tmp_path / "analysis").exists()


def test_preclosed_fingers_and_interrupted_hand_motion_are_ambiguous(tmp_path, monkeypatch):
    audit, _ = write_case(tmp_path, monkeypatch, ["grasp", "lift"])
    rows = read_jsonl(audit)
    for row in rows:
        if row.get("episode") == 0 and row["step"] >= 10:
            row["finger_pos"] = [0.002, 0.002]
        elif row.get("episode") == 1 and row["step"] == 19:
            row.pop("ee_xyz")
    write_jsonl(audit, rows)
    assert cli(tmp_path) == 0
    assert [r["failure_stage"] for r in read_csv(tmp_path / "analysis/episodes.csv")] == ["unknown", "unknown"]


def test_immediate_abort_is_valid_and_unscored(tmp_path, monkeypatch):
    audit, _ = write_case(tmp_path, monkeypatch, ["aborted"])
    header, reset = read_jsonl(audit)[:2]
    terminal = dict(reset, type="result", status="aborted", reason="interrupted", first_strict_step=None)
    write_jsonl(audit, [header, reset, terminal])
    assert cli(tmp_path) == 0
    row = read_csv(tmp_path / "analysis/episodes.csv")[0]
    assert row["outcome"] == "aborted" and row["status_match"] == "True"
    assert not any(row[k] for k in ("strict_match", "failure_stage", "issues"))
