"""CPU tests for the optional cup observer. No Isaac Sim launch or policy checkpoint."""

from __future__ import annotations

import ast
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
SIM_SRC = ROOT / "packages" / "simulator" / "src"
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

from simulator.utils import cup_capture as capture  # noqa: E402


@pytest.fixture(autouse=True)
def clear_settings(monkeypatch):
    for key in ("CUP_LIVE_PATH", "CUP_RECORD_DIR", "CUP_AUDIT", "CUP_EXPERIMENT_ID"):
        monkeypatch.delenv(key, raising=False)


class Scene(dict):
    """Each parallel env sees the same local scene at a different world origin."""

    def __init__(self, count):
        super().__init__()
        self.env_origins = torch.arange(count, dtype=torch.float32)[:, None] * torch.tensor([15.0, -15.0, 0.0])
        for name, xyz in (("blue_cup", [8.9, 6.5, 1.0]), ("pink_cup", [9.1, 6.5, 1.0])):
            self[name] = SimpleNamespace(data=SimpleNamespace(root_pos_w=self.env_origins + torch.tensor(xyz)))


class Recorder:
    def __init__(self):
        self.resets = []

    def record_pre_reset(self, env_ids, force_export_or_skip=None):
        self.resets.append((env_ids.tolist(), force_export_or_skip))
        return "original"


@pytest.fixture
def env():
    count = 3
    images = torch.zeros((count, 32, 48, 3), dtype=torch.uint8)
    observation = {"front": images.clone(), "wrist": images.clone()}
    observation["front"][:, :, :, 0] = 255
    observation["wrist"][:, :, :, 2] = 255
    return SimpleNamespace(
        num_envs=count,
        step_dt=1 / 60,
        scene=Scene(count),
        cfg=SimpleNamespace(seed=324, tracked_object_names=["blue_cup", "pink_cup"]),
        obs_buf={"policy": observation},
        recorder_manager=Recorder(),
    )


def args():
    return SimpleNamespace(task="HCIS-CupStacking-SingleArm-v0")


def read_jsonl(path, event=None):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if event is None or r["type"] == event]


def test_disabled_and_other_tasks_are_inert(tmp_path, monkeypatch):
    for cfg in (None, SimpleNamespace(tracked_object_names=["fork", "knife"])):
        if cfg:
            monkeypatch.setenv("CUP_LIVE_PATH", str(tmp_path / "out.jpg"))
            monkeypatch.setenv("CUP_RECORD_DIR", str(tmp_path / "movies"))
            monkeypatch.setenv("CUP_AUDIT", str(tmp_path / "audit.jsonl"))
        observer = capture.CupCapture(SimpleNamespace(cfg=cfg), args())
        observer.start_round(0, 1)
        with observer.observe_resets():
            observer.step()
            observer.finish(0, "failed", "time_out")
        observer.close()
    assert not list(tmp_path.iterdir())


def test_exact_official_predicate_at_boundaries():
    # Execute just the course predicate and its parameters. Importing the whole eval file would
    # start Isaac Lab imports, register a task and reseed the process.
    tree = ast.parse((ROOT / "eval/cup_stacking_eval.py").read_text())
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "blue_cup_on_top_pink_cup")
    cfg = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EvalTerminationsCfg")
    params = next(n.value for n in ast.walk(cfg) if isinstance(n, ast.keyword) and n.arg == "params")
    ns = {"torch": torch, "SceneEntityCfg": lambda name: SimpleNamespace(name=name)}
    exec(compile(ast.Module([func], []), "course_predicate", "exec"), ns)
    kwargs = eval(compile(ast.Expression(params), "course_params", "eval"), ns)
    delta = torch.tensor(
        [
            [0.02, -0.02, 0.08],
            [-0.02, 0.02, 0.10],
            [0.020001, 0.0, 0.09],
            [0.0, -0.020001, 0.09],
            [0.0, 0.0, 0.079999],
            [0.0, 0.0, 0.100001],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -0.09],
        ],
        dtype=torch.float32,
    )
    scene = Scene(len(delta))
    scene["blue_cup"].data.root_pos_w = delta
    scene["pink_cup"].data.root_pos_w.zero_()
    official = ns[func.name](SimpleNamespace(scene=scene), **kwargs).tolist()
    assert official == [True, True, False, False, False, False, False, False]
    assert [p["strict_success"] for p in capture._positions(scene, len(delta))] == official


def test_live_is_atomic_front_left_and_wall_clock_limited(env, tmp_path, monkeypatch):
    path = tmp_path / "subdir" / "live.jpg"
    monkeypatch.setenv("CUP_LIVE_PATH", str(path))
    now = [100.0]
    monkeypatch.setattr(capture, "time", SimpleNamespace(monotonic=lambda: now[0]))
    writes = []
    replace = capture.os.replace

    def verify_replace(src, dst):
        assert Path(src).parent == path.parent and dst == path
        with Image.open(src) as image:
            assert image.size == (96, 32) and image.format == "JPEG"
            assert image.getpixel((8, 8))[0] > 245 and image.getpixel((88, 8))[2] > 245
        if writes:
            with Image.open(dst) as previous:
                previous.verify()
        writes.append(now[0])
        replace(src, dst)

    monkeypatch.setattr(capture.os, "replace", verify_replace)
    observer = capture.CupCapture(env, args())
    observer.start_round(0, 3)
    for i in range(1, 120):
        now[0] = 100 + i / 120
        observer.step()
    assert len(writes) == 12
    now[0] += 10  # no catch-up burst
    for _ in range(10):
        observer.step()
    observer.close()
    assert len(writes) == 13 and list(path.parent.iterdir()) == [path]


def test_live_failure_keeps_previous_jpeg_and_audit(env, tmp_path, monkeypatch, capsys):
    path = tmp_path / "live.jpg"
    path.write_bytes(b"previous")
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv("CUP_LIVE_PATH", str(path))
    monkeypatch.setenv("CUP_AUDIT", str(audit))

    def fail(*args):
        raise OSError("simulated write failure")

    monkeypatch.setattr(capture.os, "replace", fail)
    observer = capture.CupCapture(env, args())
    observer.start_round(0, 1)
    observer.step()
    observer.close()
    assert path.read_bytes() == b"previous" and set(tmp_path.iterdir()) == {path, audit}
    assert read_jsonl(audit, "result")[0]["status"] == "aborted"
    assert "live disabled" in capsys.readouterr().err


def test_generation_audits_reset_motion_and_final_verdict_separately(env, tmp_path, monkeypatch):
    env.obs_buf = None  # audit-only runs need no cameras
    audit = tmp_path / "runs" / "audit.jsonl"
    monkeypatch.setenv("CUP_AUDIT", str(audit))
    observer = capture.CupCapture(env, args())
    observer.start_round(4, 3)
    blue = env.scene["blue_cup"].data.root_pos_w
    pink = env.scene["pink_cup"].data.root_pos_w
    blue[1] = pink[1] + torch.tensor([0.0, 0.0, 0.09])
    observer.step(phase=5)
    blue[1] = pink[1] + torch.tensor([0.04, 0.0, 0.0])
    observer.step(phase=6)
    for e, status in enumerate(("failed", "succeeded", "failed")):
        observer.finish(e, status, "state_machine_done")
    observer.close()
    assert [r["episode"] for r in read_jsonl(audit, "reset")] == [4, 5, 6]
    assert read_jsonl(audit, "reset")[1]["blue_xyz"] == pytest.approx([8.9, 6.5, 1])
    assert [r["phase"] for r in read_jsonl(audit, "step")] == [5] * 3 + [6] * 3
    results = read_jsonl(audit, "result")
    assert len(results) == 3
    assert results[1]["status"] == "succeeded" and not results[1]["strict_success"]
    assert results[1]["delta_xyz"] == pytest.approx([0.04, 0, 0], abs=2e-6)
    assert results[1]["first_strict_step"] == 1
    assert results[0]["first_strict_step"] is None
    # A second invocation appends its own header and run id.
    capture.CupCapture(env, args()).close()
    assert len({row["run_id"] for row in read_jsonl(audit, "header")}) == 2


def test_rollout_latches_first_terminal_pose_and_excludes_extra_slots(env, tmp_path, monkeypatch):
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv("CUP_AUDIT", str(audit))
    observer = capture.CupCapture(env, args(), rollout_log="official.jsonl")
    manager = env.recorder_manager
    blue = env.scene["blue_cup"].data.root_pos_w
    pink = env.scene["pink_cup"].data.root_pos_w
    observer.start_round(3, 2)
    with observer.observe_resets():
        blue[0] = pink[0] + torch.tensor([0.0, 0.0, 0.09])
        assert manager.record_pre_reset(torch.tensor([0, 2]), True) == "original"
        blue[0] = 99.0  # already reset by the time env.step returns
        observer.step(newly_done=torch.tensor([True, False, False]), terminated=torch.tensor([True, False, True]))
        manager.record_pre_reset(torch.tensor([0, 1]))
        blue[1] = 99.0
        observer.step(newly_done=torch.tensor([False, True, False]), terminated=torch.tensor([True, False, False]))
    assert manager.resets == [([0, 2], True), ([0, 1], None)]
    assert "record_pre_reset" not in vars(manager)
    observer.start_round(5, 1)
    with observer.observe_resets():
        pass  # manual reset
    observer.close()
    assert [(r["episode"], r["step"]) for r in read_jsonl(audit, "step")] == [(3, 1), (4, 1), (4, 2)]
    results = read_jsonl(audit, "result")
    assert [(r["status"], r["strict_success"]) for r in results] == [
        ("succeeded", True),
        ("failed", False),
        ("aborted", False),
    ]
    assert results[0]["blue_xyz"][2] == pytest.approx(1.09)
    assert results[1]["blue_xyz"] == pytest.approx([8.9, 6.5, 1])


def test_records_playable_per_attempt_video_and_metadata(env, tmp_path, monkeypatch):
    monkeypatch.setenv("CUP_RECORD_DIR", str(tmp_path))
    monkeypatch.setenv("CUP_EXPERIMENT_ID", "E1")
    cli = SimpleNamespace(
        task="Public-CupStacking-Eval-v0", policy_type="lerobot-act", policy_checkpoint_path="step-12"
    )
    observer = capture.CupCapture(env, cli, rollout_log="official.jsonl")
    env.obs_buf["policy"]["front"][1] = torch.tensor([0, 255, 0])
    observer.start_round(0, 2)
    with observer.observe_resets():
        for i in range(1, 11):
            mask = torch.tensor([i == 5, i == 10, False])
            if mask.any():
                env.recorder_manager.record_pre_reset(mask.nonzero().flatten())
                env.obs_buf["policy"]["front"][mask] = 0
            observer.step(newly_done=mask, terminated=mask & torch.tensor([True, False, False]))
    observer.close()
    (metadata,) = tmp_path.glob("*/metadata.jsonl")
    (header,) = read_jsonl(metadata, "header")
    assert (header["experiment_id"], header["seed"], header["checkpoint"]) == ("E1", 324, "step-12")
    assert header["controller"] == "lerobot-act" and header["video_fps"] == 12
    assert not list(tmp_path.rglob("*.part.mp4"))
    assert len(list(tmp_path.rglob("*.mp4"))) == 2
    for result in read_jsonl(metadata, "result"):
        e = result["env_id"]
        with av.open(str(metadata.parent / result["video"])) as movie:
            images = [frame.to_ndarray(format="rgb24") for frame in movie.decode(video=0)]
        assert len(images) == result["frames"] == e + 1
        assert images[-1].shape == (32, 96, 3)
        assert np.argmax(images[-1][8, 8]) == e and np.argmax(images[-1][8, 88]) == 2


def test_missing_pose_never_blocks_real_reset_or_fakes_terminal_xyz(env, tmp_path, monkeypatch):
    path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("CUP_AUDIT", str(path))
    observer = capture.CupCapture(env, args(), rollout_log="official.jsonl")
    observer.start_round(0, 2)

    def unavailable(*args):
        raise RuntimeError("pose buffer unavailable")

    with observer.observe_resets():
        with monkeypatch.context() as context:
            context.setattr(capture, "_positions", unavailable)
            assert env.recorder_manager.record_pre_reset(torch.tensor([0])) == "original"
            observer.step(newly_done=torch.tensor([True, False]), terminated=torch.tensor([True, False]))
        # Simulate an Isaac version that no longer calls record_pre_reset in step().
        observer.step(newly_done=torch.tensor([False, True]), terminated=torch.tensor([False, False]))
    observer.close()
    rows = read_jsonl(path, "result")
    assert [row["status"] for row in rows] == ["succeeded", "failed"]
    assert all(row["strict_success"] is None and row["blue_xyz"] is None for row in rows)


def test_invalid_simulation_data_stays_valid_jsonl(env, tmp_path, monkeypatch):
    path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("CUP_AUDIT", str(path))
    observer = capture.CupCapture(env, args())
    observer.start_round(0, 2)
    env.scene["blue_cup"].data.root_pos_w[0, 1] = torch.nan
    observer.step()
    observer.close()
    assert "NaN" not in path.read_text()
    assert [r["strict_success"] for r in read_jsonl(path, "result")] == [None, False]


def test_diagnostics_never_replace_an_official_log(env, tmp_path, monkeypatch):
    path = tmp_path / "official.jsonl"
    path.write_text("original\n")
    monkeypatch.setenv("CUP_AUDIT", str(path))
    monkeypatch.setenv("CUP_LIVE_PATH", str(path))
    observer = capture.CupCapture(env, args(), rollout_log=path)
    observer.start_round(0, 2)
    observer.step()
    observer.close()
    assert path.read_text() == "original\n"


def test_audit_tracks_gripper_and_named_tip_relative_to_each_origin(env, tmp_path, monkeypatch):
    path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("CUP_AUDIT", str(path))
    tips = torch.zeros(3, 2, 3)
    tips[:, 1] = env.scene.env_origins + torch.tensor([9.0, 6.4, 1.2])
    env.scene["ee_frame"] = SimpleNamespace(
        data=SimpleNamespace(target_frame_names=["left_finger", "end_effector"], target_pos_w=tips)
    )
    env.scene.sensors = {"ee_frame": env.scene["ee_frame"]}
    joints = torch.zeros(3, 9)
    joints[:, -2:] = 0.04
    env.scene["robot"] = SimpleNamespace(data=SimpleNamespace(joint_pos=joints))
    observer = capture.CupCapture(env, args())
    observer.start_round(0, 2)
    tips[1, 1, 2] -= 0.1
    joints[1, -2:] = 0.015
    observer.step()
    observer.close()
    assert read_jsonl(path, "reset")[1]["ee_xyz"] == pytest.approx([9.0, 6.4, 1.2])
    row = read_jsonl(path, "step")[1]
    assert row["ee_xyz"] == pytest.approx([9.0, 6.4, 1.1])
    assert row["finger_pos"] == pytest.approx([0.015, 0.015])
