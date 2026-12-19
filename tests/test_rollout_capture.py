"""CPU-only tests for the non-official rollout capture helper.

Importing scripts/rollout.py (or scripts/ops/rollout_capture.py) directly boots
Isaac Sim, so the frozen-copy check and CLI checks use AST/source inspection.
The pure-CPU helper module is imported and exercised with synthetic frames.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROLLOUT = ROOT / "scripts" / "rollout.py"
CAPTURE_ROLLOUT = ROOT / "scripts" / "ops" / "rollout_capture.py"
UTILS_PATH = ROOT / "scripts" / "ops" / "rollout_capture_utils.py"

if str(UTILS_PATH.parent) not in sys.path:
    sys.path.insert(0, str(UTILS_PATH.parent))
import rollout_capture_utils as u  # noqa: E402


EXPECTED_COMMIT = "5fe2c20e5accab4e0ace6dfb231aba6af4ef7560"
EXPECTED_OFFICIAL_SHA256 = (
    "0179bb5a0c15afca50319fa4117fd15bd1ef864ec13d9b418b9561abe7fcbe41"
)


# ---------------------------------------------------------------------------
# Source / AST checks: frozen official logic + CLI contract
# ---------------------------------------------------------------------------


def _mentions_capture(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and "capture" in sub.id.lower():
            return True
        if isinstance(sub, ast.Attribute) and "capture" in sub.attr.lower():
            return True
        if isinstance(sub, ast.alias):
            for name in (sub.name, sub.asname):
                if name and "capture" in name.lower():
                    return True
        if isinstance(sub, ast.arg) and "capture" in sub.arg.lower():
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if sub.value.startswith("--capture_"):
                return True
        if isinstance(sub, ast.keyword) and sub.arg and "capture" in sub.arg.lower():
            return True
    return False


def _is_capture_statement(stmt: ast.stmt) -> bool:
    if isinstance(
        stmt,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try),
    ):
        return False
    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)):
        return _mentions_capture(stmt)
    if isinstance(stmt, ast.If):
        return _mentions_capture(stmt.test)
    return False


class _CaptureStripper(ast.NodeTransformer):
    def _clean(self, body: list[ast.stmt]) -> list[ast.stmt]:
        out = []
        for stmt in body:
            if _is_capture_statement(stmt):
                continue
            self.visit(stmt)
            out.append(stmt)
        return out

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._clean(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.body = self._clean(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        node.body = self._clean(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.body = self._clean(node.body)
        return node

    def visit_If(self, node: ast.If) -> ast.If:
        node.body = self._clean(node.body)
        node.orelse = self._clean(node.orelse)
        return node

    def visit_For(self, node: ast.For) -> ast.For:
        node.body = self._clean(node.body)
        node.orelse = self._clean(node.orelse)
        return node

    def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AsyncFor:
        node.body = self._clean(node.body)
        node.orelse = self._clean(node.orelse)
        return node

    def visit_While(self, node: ast.While) -> ast.While:
        node.body = self._clean(node.body)
        node.orelse = self._clean(node.orelse)
        return node

    def visit_With(self, node: ast.With) -> ast.With:
        node.body = self._clean(node.body)
        return node

    def visit_AsyncWith(self, node: ast.AsyncWith) -> ast.AsyncWith:
        node.body = self._clean(node.body)
        return node

    def visit_Try(self, node: ast.Try) -> ast.Try:
        node.body = self._clean(node.body)
        for handler in node.handlers:
            self.visit(handler)
        node.orelse = self._clean(node.orelse)
        node.finalbody = self._clean(node.finalbody)
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.ExceptHandler:
        node.body = self._clean(node.body)
        return node


def _stripped_dump(source: str) -> str:
    tree = _CaptureStripper().visit(ast.parse(source))
    return ast.dump(tree, include_attributes=False)


def _parser_add_argument_dumps(source: str) -> list[str]:
    tree = ast.parse(source)
    calls = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "parser"
        ):
            calls.append(ast.dump(node, include_attributes=False))
    return calls


def test_official_rollout_sha256_is_unchanged_and_pinned() -> None:
    digest = hashlib.sha256(OFFICIAL_ROLLOUT.read_bytes()).hexdigest()
    assert digest == EXPECTED_OFFICIAL_SHA256
    assert u.OFFICIAL_ROLLOUT_SHA256 == EXPECTED_OFFICIAL_SHA256
    assert u.OFFICIAL_ROLLOUT_COMMIT == EXPECTED_COMMIT


def test_helper_header_marks_non_official_and_cites_source_commit_sha() -> None:
    text = CAPTURE_ROLLOUT.read_text()
    header = "\n".join(text.splitlines()[:15])
    lowered = header.lower()
    assert "non-official" in lowered
    assert "visual evidence" in lowered
    assert "scripts/rollout.py" in header
    assert EXPECTED_COMMIT in header
    assert EXPECTED_OFFICIAL_SHA256 in header
    assert "official scores" in lowered or "official results" in lowered


def test_helper_core_ast_equals_official_after_stripping_only_capture_hooks() -> None:
    official_src = OFFICIAL_ROLLOUT.read_text()
    helper_src = CAPTURE_ROLLOUT.read_text()

    # Sanity: the stripper must actually remove capture code, not be vacuous.
    assert "observe_step" in helper_src and "observe_step" not in official_src
    assert "mark_finished" in helper_src and "mark_finished" not in official_src
    assert "begin_round" in helper_src and "begin_round" not in official_src
    assert "finish_round" in helper_src and "finish_round" not in official_src
    assert "_add_rollout_capture_arguments(parser)" in helper_src
    assert "_create_rollout_capture_session(args_cli, task_id)" in helper_src

    official_clean = _stripped_dump(official_src)
    helper_clean = _stripped_dump(helper_src)
    assert helper_clean == official_clean, (
        "scripts/ops/rollout_capture.py changed official rollout logic outside "
        "capture-only statements"
    )


def test_all_original_parser_flags_are_ast_identical_and_capture_hook_called() -> None:
    official_calls = _parser_add_argument_dumps(OFFICIAL_ROLLOUT.read_text())
    helper_calls = _parser_add_argument_dumps(CAPTURE_ROLLOUT.read_text())
    assert len(official_calls) >= 10
    assert helper_calls == official_calls, "original rollout.py argparse flags/defaults changed"

    helper_tree = ast.parse(CAPTURE_ROLLOUT.read_text())
    hooked = False
    for node in ast.walk(helper_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_add_rollout_capture_arguments"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "parser"
        ):
            hooked = True
            break
    assert hooked, "helper must register capture flags on the original parser"


def test_utils_has_no_isaac_or_torch_or_lerobot_imports() -> None:
    tree = ast.parse(UTILS_PATH.read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"isaaclab", "isaacsim", "omni", "torch", "lerobot", "carb", "gymnasium"}
    assert not (imported & forbidden)
    assert {"argparse", "json", "numpy", "subprocess", "zlib"}.issubset(imported)


def test_capture_argparse_flags_defaults_and_optional_forms() -> None:
    parser = argparse.ArgumentParser(prog="rollout_capture.py")
    u.add_capture_arguments(parser)

    defaults = parser.parse_args([])
    assert defaults.capture_dir is None
    assert defaults.capture_every == 2
    assert defaults.capture_fps == 30.0
    assert defaults.capture_video is True
    assert defaults.capture_snapshots is True

    explicit = parser.parse_args(
        [
            "--capture_dir",
            "/tmp/cap",
            "--capture_every",
            "3",
            "--capture_fps",
            "15",
            "--no-capture_video",
            "--no-capture_snapshots",
        ]
    )
    assert explicit.capture_dir == "/tmp/cap"
    assert explicit.capture_every == 3
    assert explicit.capture_fps == 15.0
    assert explicit.capture_video is False
    assert explicit.capture_snapshots is False

    enabled = parser.parse_args(["--capture_video", "--capture_snapshots"])
    assert enabled.capture_video is True
    assert enabled.capture_snapshots is True

    help_text = parser.format_help()
    for flag in (
        "--capture_dir",
        "--capture_every",
        "--capture_fps",
        "--capture_video",
        "--capture_snapshots",
    ):
        assert flag in help_text


def test_create_capture_session_is_off_by_default_and_never_raises(tmp_path: Path, capsys) -> None:
    args = argparse.Namespace(
        capture_dir=None,
        capture_every=2,
        capture_fps=30.0,
        capture_video=True,
        capture_snapshots=True,
        seed=42,
        policy_checkpoint_path="ckpt",
        policy_type="lerobot-act",
    )
    assert u.create_capture_session(args, "task") is None
    assert capsys.readouterr().out == ""

    args.capture_dir = str(tmp_path / "capture")
    session = u.create_capture_session(args, "task")
    assert isinstance(session, u.CaptureSession)
    assert not session.disabled
    assert (tmp_path / "capture").is_dir()
    session.close()
    assert (tmp_path / "capture" / f"{session.tag}_capture_summary.json").is_file()

    args.capture_dir = str(tmp_path / "bad_every")
    args.capture_every = 0
    assert u.create_capture_session(args, "task") is None
    assert "capture disabled" in capsys.readouterr().out

    args.capture_every = 2
    args.capture_dir = str(tmp_path / "bad_fps")
    args.capture_fps = 0.0
    assert u.create_capture_session(args, "task") is None
    assert "capture disabled" in capsys.readouterr().out

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    args.capture_fps = 30.0
    args.capture_dir = str(blocker)
    assert u.create_capture_session(args, "task") is None
    assert "capture disabled" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Pure frame / naming / PNG helpers
# ---------------------------------------------------------------------------


def test_to_rgb_uint8_conversion_copy_and_validation() -> None:
    src = np.zeros((4, 5, 3), dtype=np.uint8)
    src[..., 0] = 7
    out = u.to_rgb_uint8(src)
    assert out.shape == (4, 5, 3) and out.dtype == np.uint8
    assert out is not src
    out[..., 0] = 99
    assert int(src[0, 0, 0]) == 7, "input frame was mutated"

    floats = np.zeros((2, 2, 3), dtype=np.float32)
    floats[..., 1] = 0.5
    scaled = u.to_rgb_uint8(floats)
    assert scaled.dtype == np.uint8
    assert int(scaled[0, 0, 1]) == 127

    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    assert u.to_rgb_uint8(rgba).shape == (2, 2, 3)

    gray = np.arange(4, dtype=np.uint8).reshape(2, 2)
    gray_rgb = u.to_rgb_uint8(gray)
    assert gray_rgb.shape == (2, 2, 3)
    np.testing.assert_array_equal(gray_rgb[..., 0], gray_rgb[..., 1])
    np.testing.assert_array_equal(gray_rgb[..., 0], gray)

    with pytest.raises(ValueError):
        u.to_rgb_uint8(np.zeros((2, 2, 2), dtype=np.uint8))


def test_resize_rgb_nearest() -> None:
    arr = np.arange(2 * 2 * 3, dtype=np.uint8).reshape(2, 2, 3)
    out = u.resize_rgb_nearest(arr, 4, 4)
    assert out.shape == (4, 4, 3)
    np.testing.assert_array_equal(out[0, 0], arr[0, 0])
    np.testing.assert_array_equal(out[1, 1], arr[0, 0])
    np.testing.assert_array_equal(out[2, 2], arr[1, 1])
    np.testing.assert_array_equal(out[3, 3], arr[1, 1])
    with pytest.raises(ValueError):
        u.resize_rgb_nearest(arr, 0, 4)


def test_stack_front_wrist_layout_padding_and_mismatched_heights() -> None:
    front = np.zeros((4, 6, 3), dtype=np.uint8)
    front[..., 0] = 255
    wrist = np.zeros((4, 6, 3), dtype=np.uint8)
    wrist[..., 1] = 255
    stacked = u.stack_front_wrist(front, wrist)
    assert stacked.shape == (4, 12, 3) and stacked.dtype == np.uint8
    assert stacked.flags.c_contiguous
    assert tuple(stacked[0, 0]) == (255, 0, 0)
    assert tuple(stacked[0, 6]) == (0, 255, 0)
    np.testing.assert_array_equal(front[..., 0], 255)
    assert int(front[..., 1].max()) == 0

    odd = u.stack_front_wrist(
        np.zeros((3, 5, 3), dtype=np.uint8), np.zeros((3, 5, 3), dtype=np.uint8)
    )
    assert odd.shape == (4, 10, 3)  # padded to even height/width for yuv420p

    mismatched = u.stack_front_wrist(
        np.zeros((4, 6, 3), dtype=np.uint8), np.zeros((2, 3, 3), dtype=np.uint8)
    )
    assert mismatched.shape == (4, 12, 3)


def test_frame_steps_and_snapshot_steps() -> None:
    assert u.frame_steps(0, 2) == []
    assert u.frame_steps(1, 2) == [0]
    assert u.frame_steps(5, 2) == [0, 2, 4]
    assert u.frame_steps(6, 2) == [0, 2, 4, 5]
    assert u.frame_steps(5, 1) == [0, 1, 2, 3, 4]
    assert u.frame_steps(3, 0) == [0, 1, 2]

    assert u.snapshot_steps(5) == {"first": 0, "mid": 2, "last": 4}
    assert u.snapshot_steps(1) == {"first": 0, "mid": 0, "last": 0}
    with pytest.raises(ValueError):
        u.snapshot_steps(0)


def test_naming_includes_task_seed_episode_step_and_role(tmp_path: Path) -> None:
    tag = u.make_tag("eval/cup stacking.py", 42)
    assert tag == "eval_cup_stacking_seed42"
    assert "/" not in tag and " " not in tag
    assert u.make_tag("HCIS-CupStacking-SingleArm-v0", 7) == "HCIS-CupStacking-SingleArm-v0_seed7"

    paths0 = u.episode_output_paths(tmp_path, tag, 0)
    paths1 = u.episode_output_paths(tmp_path, tag, 1)
    assert paths0["video"] == tmp_path / f"{tag}_episode_0.mp4"
    assert paths0["metadata"] == tmp_path / f"{tag}_episode_0.json"
    assert paths0["video"] != paths1["video"]

    png = u.snapshot_path(tmp_path, tag, 3, 7, "mid")
    assert png.name == f"{tag}_episode_3_step_000007_mid.png"
    assert png != u.snapshot_path(tmp_path, tag, 3, 7, "first")


def test_build_episode_metadata_schema_and_atomic_json(tmp_path: Path) -> None:
    metadata = u.build_episode_metadata(
        task_id="HCIS-CupStacking-SingleArm-v0",
        seed=42,
        checkpoint="ckpt/path",
        policy_type="lerobot-act",
        tag="tag_seed42",
        episode_index=3,
        status="succeeded",
        num_steps=120,
        capture_every=2,
        capture_fps=30.0,
        capture_video=True,
        capture_snapshots=True,
        video_path="tag_seed42_episode_3.mp4",
        video_steps=[0, 2, 118, 119],
        snapshots=[{"role": "first", "step": 0, "path": "a.png"}],
    )
    required = {
        "helper",
        "official_rollout_source",
        "official_rollout_commit",
        "official_rollout_sha256",
        "note",
        "task",
        "seed",
        "checkpoint",
        "policy_type",
        "tag",
        "episode_index",
        "status",
        "final_status",
        "num_control_steps",
        "step_range",
        "capture_every",
        "capture_fps",
        "capture_video_enabled",
        "capture_snapshots_enabled",
        "video",
        "video_frame_steps",
        "video_num_frames",
        "snapshots",
    }
    assert required.issubset(metadata)
    assert metadata["episode_index"] == 3
    assert metadata["status"] == metadata["final_status"] == "succeeded"
    assert metadata["num_control_steps"] == 120
    assert metadata["step_range"] == [0, 119]
    assert metadata["video_num_frames"] == 4
    assert metadata["official_rollout_sha256"] == EXPECTED_OFFICIAL_SHA256
    assert metadata["official_rollout_commit"] == EXPECTED_COMMIT

    path = tmp_path / "meta.json"
    u.write_json(path, metadata)
    assert json.loads(path.read_text()) == metadata
    assert not list(tmp_path.glob("*.tmp"))


def _parse_png(data: bytes) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    chunks: dict[bytes, list[bytes]] = {}
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        crc = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        assert crc == (zlib.crc32(tag + payload) & 0xFFFFFFFF)
        chunks.setdefault(tag, []).append(payload)
        pos += 12 + length
    width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
        ">IIBBBBB", chunks[b"IHDR"][0]
    )
    assert (bit_depth, color_type, comp, flt, interlace) == (8, 2, 0, 0, 0)
    raw = zlib.decompress(b"".join(chunks[b"IDAT"]))
    stride = width * 3
    rows = []
    for row_idx in range(height):
        row = raw[row_idx * (stride + 1) : (row_idx + 1) * (stride + 1)]
        assert row[0] == 0
        rows.append(np.frombuffer(row[1:], dtype=np.uint8).reshape(width, 3))
    return np.stack(rows), (width, height, bit_depth, color_type)


def test_encode_png_and_write_png_roundtrip(tmp_path: Path) -> None:
    arr = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    data = u.encode_png(arr)
    decoded, dims = _parse_png(data)
    assert dims == (5, 3, 8, 2)
    np.testing.assert_array_equal(decoded, arr)

    path = tmp_path / "frame.png"
    u.write_png(path, arr)
    assert path.read_bytes() == data
    assert not list(tmp_path.glob("*.tmp"))


def test_annotate_frame_returns_new_frame_and_draws_when_pillow_available() -> None:
    arr = np.zeros((160, 480, 3), dtype=np.uint8)
    out = u.annotate_frame(arr, "ep 0 | step 2 | mid | succeeded")
    assert out.shape == arr.shape and out.dtype == np.uint8
    assert out is not arr
    np.testing.assert_array_equal(arr, np.zeros_like(arr))
    if importlib.util.find_spec("PIL") is not None:
        assert not np.array_equal(out, arr), "Pillow is installed but no label was drawn"


# ---------------------------------------------------------------------------
# CaptureSession end-to-end on synthetic CPU frames
# ---------------------------------------------------------------------------


class _FakeTensor:
    """Minimal torch.Tensor-like wrapper to test duck-typed observation reads."""

    def __init__(self, array: np.ndarray):
        self._array = array

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._array


class _FakeMask:
    def __init__(self, values: list[bool]):
        self._values = values

    def detach(self) -> "_FakeMask":
        return self

    def cpu(self) -> "_FakeMask":
        return self

    def tolist(self) -> list[bool]:
        return list(self._values)


def _fake_obs(step: int, height: int = 48, width: int = 64, batch: int = 1) -> dict:
    front = np.zeros((batch, height, width, 3), dtype=np.uint8)
    wrist = np.zeros((batch, height, width, 3), dtype=np.uint8)
    for env in range(batch):
        front[env, :, :, 0] = (step * 20 + env * 5) % 256
        wrist[env, :, :, 2] = (200 - step * 20 + env) % 256
    return {
        "front": _FakeTensor(front),
        "wrist": _FakeTensor(wrist),
        "task_description": "pick up the blue cup",
    }


def test_session_snapshots_metadata_pixels_and_non_mutation(tmp_path: Path) -> None:
    task = "HCIS-CupStacking-SingleArm-v0"
    session = u.CaptureSession(
        tmp_path,
        task,
        seed=42,
        checkpoint="ckpt/path",
        policy_type="lerobot-act",
        capture_every=1,
        capture_fps=10.0,
        capture_video=False,
        capture_snapshots=True,
        candidate_interval=1,
    )
    assert not session.disabled
    session.begin_round([0])
    for step in range(5):
        obs = _fake_obs(step)
        before_front = obs["front"].numpy().copy()
        before_wrist = obs["wrist"].numpy().copy()
        session.observe_step(obs, batch=1)
        np.testing.assert_array_equal(obs["front"].numpy(), before_front)
        np.testing.assert_array_equal(obs["wrist"].numpy(), before_wrist)
    session.mark_finished(_FakeMask([True]), _FakeMask([True]), 1)
    session.finish_round()
    session.close()

    tag = u.make_tag(task, 42)
    meta_path = tmp_path / f"{tag}_episode_0.json"
    summary_path = tmp_path / f"{tag}_capture_summary.json"
    assert meta_path.is_file() and summary_path.is_file()
    meta = json.loads(meta_path.read_text())
    assert meta["episode_index"] == 0
    assert meta["task"] == task
    assert meta["seed"] == 42
    assert meta["status"] == meta["final_status"] == "succeeded"
    assert meta["num_control_steps"] == 5
    assert meta["step_range"] == [0, 4]
    assert meta["video"] is None
    assert meta["video_num_frames"] == 0
    assert meta["video_frame_steps"] == []
    assert meta["capture_every"] == 1
    assert meta["capture_fps"] == 10.0
    assert meta["official_rollout_sha256"] == EXPECTED_OFFICIAL_SHA256

    snapshots = meta["snapshots"]
    assert [s["role"] for s in snapshots] == ["first", "mid", "last"]
    assert [s["step"] for s in snapshots] == [0, 2, 4]
    for snap in snapshots:
        path = Path(snap["path"])
        assert path.is_file()
        assert path.name == f"{tag}_episode_0_step_{snap['step']:06d}_{snap['role']}.png"
        decoded, dims = _parse_png(path.read_bytes())
        assert dims[:2] == (128, 48)  # 640-ish front+wrist analogue, even dims
        # Bottom-right pixel is outside the top-left overlay label: wrist signal.
        expected_blue = (200 - snap["step"] * 20) % 256
        assert tuple(int(v) for v in decoded[47, 127]) == (0, 0, expected_blue)

    summary = json.loads(summary_path.read_text())
    assert summary["helper"] == u.HELPER_LABEL
    assert len(summary["episodes"]) == 1
    assert summary["episodes"][0]["episode_index"] == 0
    assert not list(tmp_path.glob("*.tmp"))


def test_session_multiple_episodes_aborted_and_failed_metadata(tmp_path: Path) -> None:
    session = u.CaptureSession(
        tmp_path,
        "HCIS-CupStacking-SingleArm-v0",
        seed=7,
        capture_every=2,
        capture_fps=30.0,
        capture_video=False,
        capture_snapshots=False,
    )
    session.begin_round([0])
    for step in range(2):
        session.observe_step(_fake_obs(step), batch=1)
    session.finish_round()  # no terminal mask: aborted

    session.begin_round([1])
    for step in range(3):
        session.observe_step(_fake_obs(step), batch=1)
    session.mark_finished(_FakeMask([True]), _FakeMask([False]), 1)
    session.finish_round()
    session.close()

    tag = u.make_tag("HCIS-CupStacking-SingleArm-v0", 7)
    meta0 = json.loads((tmp_path / f"{tag}_episode_0.json").read_text())
    meta1 = json.loads((tmp_path / f"{tag}_episode_1.json").read_text())
    assert meta0["episode_index"] == 0
    assert meta0["status"] == meta0["final_status"] == "aborted"
    assert meta0["num_control_steps"] == 2
    assert meta0["step_range"] == [0, 1]
    assert meta0["snapshots"] == []
    assert meta1["episode_index"] == 1
    assert meta1["status"] == meta1["final_status"] == "failed"
    assert meta1["num_control_steps"] == 3
    assert meta1["step_range"] == [0, 2]
    summary = json.loads((tmp_path / f"{tag}_capture_summary.json").read_text())
    assert [ep["episode_index"] for ep in summary["episodes"]] == [0, 1]


def test_session_batched_envs_finish_independently(tmp_path: Path) -> None:
    session = u.CaptureSession(
        tmp_path,
        "task",
        seed=3,
        capture_every=1,
        capture_fps=10.0,
        capture_video=False,
        capture_snapshots=True,
        candidate_interval=1,
    )
    session.begin_round([10, 11])
    session.observe_step(_fake_obs(0, height=32, width=40, batch=2), batch=2)
    session.mark_finished(_FakeMask([True, False]), _FakeMask([True, False]), 2)
    session.observe_step(_fake_obs(1, height=32, width=40, batch=2), batch=2)
    session.mark_finished(_FakeMask([False, True]), _FakeMask([False, False]), 2)
    session.finish_round()
    session.close()

    tag = u.make_tag("task", 3)
    meta10 = json.loads((tmp_path / f"{tag}_episode_10.json").read_text())
    meta11 = json.loads((tmp_path / f"{tag}_episode_11.json").read_text())
    assert (meta10["status"], meta10["num_control_steps"]) == ("succeeded", 1)
    assert (meta11["status"], meta11["num_control_steps"]) == ("failed", 2)
    # Env 0's single frame must be red-channel 0 (env 0), not env 1's +5.
    first_png = Path(meta10["snapshots"][0]["path"])
    decoded, _ = _parse_png(first_png.read_bytes())
    assert tuple(int(v) for v in decoded[31, 79]) == (0, 0, 200)


def _video_backend_available() -> bool:
    return shutil.which("ffmpeg") is not None or importlib.util.find_spec("cv2") is not None


@pytest.mark.skipif(not _video_backend_available(), reason="no ffmpeg or cv2 available")
def test_session_writes_playable_mp4_and_metadata(tmp_path: Path) -> None:
    session = u.CaptureSession(
        tmp_path,
        "HCIS-CupStacking-SingleArm-v0",
        seed=5,
        capture_every=2,
        capture_fps=10.0,
        capture_video=True,
        capture_snapshots=False,
    )
    session.begin_round([0])
    for step in range(6):
        session.observe_step(_fake_obs(step), batch=1)
    session.mark_finished(_FakeMask([True]), _FakeMask([False]), 1)
    session.finish_round()
    session.close()

    tag = u.make_tag("HCIS-CupStacking-SingleArm-v0", 5)
    meta = json.loads((tmp_path / f"{tag}_episode_0.json").read_text())
    assert meta["status"] == "failed"
    assert meta["video_frame_steps"] == [0, 2, 4, 5]
    assert meta["video_num_frames"] == 4
    assert meta["snapshots"] == []
    assert meta["video"] is not None
    video_path = Path(meta["video"])
    assert video_path.is_file()
    data = video_path.read_bytes()
    assert len(data) > 100
    assert b"ftyp" in data[:64]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(video_path), "-f", "null", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")


def test_video_writer_failure_degrades_without_losing_snapshots(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("no encoder")

    monkeypatch.setattr(u, "_open_video_writer", boom)
    session = u.CaptureSession(
        tmp_path,
        "task",
        seed=1,
        capture_every=1,
        capture_fps=10.0,
        capture_video=True,
        capture_snapshots=True,
        candidate_interval=1,
    )
    session.begin_round([0])
    for step in range(3):
        session.observe_step(_fake_obs(step, height=16, width=16), batch=1)
    session.mark_finished(_FakeMask([True]), _FakeMask([True]), 1)
    session.finish_round()
    session.close()

    assert session.disabled is False
    out = capsys.readouterr().out
    assert "MP4 capture disabled" in out
    tag = u.make_tag("task", 1)
    meta = json.loads((tmp_path / f"{tag}_episode_0.json").read_text())
    assert meta["status"] == "succeeded"
    assert meta["video"] is None
    assert len(meta["snapshots"]) == 3
    assert all(Path(snap["path"]).is_file() for snap in meta["snapshots"])


def test_capture_error_isolated_and_disables_session(tmp_path: Path, monkeypatch, capsys) -> None:
    calls = []

    def failing_png(*args, **kwargs):
        calls.append(1)
        raise OSError("disk full")

    monkeypatch.setattr(u, "write_png", failing_png)
    session = u.CaptureSession(
        tmp_path,
        "task",
        seed=1,
        capture_every=1,
        capture_fps=10.0,
        capture_video=False,
        capture_snapshots=True,
        candidate_interval=1,
    )
    session.begin_round([0])
    for step in range(3):
        session.observe_step(_fake_obs(step, height=16, width=16), batch=1)
    # None of these may raise into the rollout loop.
    session.mark_finished(_FakeMask([True]), _FakeMask([True]), 1)
    session.finish_round()
    session.close()

    assert session.disabled is True
    assert len(calls) == 1
    assert "capture disabled" in capsys.readouterr().out
    # Subsequent calls are harmless no-ops.
    session.begin_round([1])
    session.observe_step({}, batch=1)
    session.mark_finished(_FakeMask([True]), _FakeMask([True]), 1)
    session.finish_round()
    session.close()


def test_missing_camera_key_disables_capture_without_raising(tmp_path: Path, capsys) -> None:
    session = u.CaptureSession(tmp_path, "task", seed=1, capture_video=False)
    session.begin_round([0])
    session.observe_step({"front": np.zeros((1, 8, 8, 3), dtype=np.uint8)}, batch=1)
    assert session.disabled is True
    assert "capture disabled" in capsys.readouterr().out
    session.close()


def test_capture_dir_that_is_a_file_is_handled_gracefully(tmp_path: Path, capsys) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    session = u.CaptureSession(blocker, "task", seed=1)
    assert session.disabled is True
    session.begin_round([0])
    session.observe_step({}, batch=1)
    session.mark_finished(_FakeMask([True]), _FakeMask([True]), 1)
    session.finish_round()
    session.close()
    assert "capture disabled" in capsys.readouterr().out
