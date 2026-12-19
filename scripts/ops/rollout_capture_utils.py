"""Pure-CPU helpers for the non-official rollout capture helper.

This module deliberately imports no Isaac Sim / Isaac Lab / torch code so the
image, naming, metadata and argparse logic can be unit tested on a CPU-only
machine.  The rollout helper (``scripts/ops/rollout_capture.py``) only passes
observations in; this module never touches the policy, actions or RNG.

Visual evidence only: official scores must come from the unmodified
``scripts/rollout.py`` JSONL log.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any

import numpy as np


# Frozen official script this helper is derived from.
OFFICIAL_ROLLOUT_RELPATH = "scripts/rollout.py"
OFFICIAL_ROLLOUT_COMMIT = "5fe2c20e5accab4e0ace6dfb231aba6af4ef7560"
OFFICIAL_ROLLOUT_SHA256 = (
    "0179bb5a0c15afca50319fa4117fd15bd1ef864ec13d9b418b9561abe7fcbe41"
)
HELPER_LABEL = "scripts/ops/rollout_capture.py (non-official helper)"
HELPER_NOTE = (
    "Visual evidence only (policy front+wrist observations). "
    "Official scores/results must be cited from scripts/rollout.py JSONL logs."
)


# ---------------------------------------------------------------------------
# CLI arguments (new non-official flags only; official flags stay in rollout.py)
# ---------------------------------------------------------------------------


def add_capture_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the optional non-official visual-capture CLI flags."""
    group = parser.add_argument_group(
        "non-official rollout capture (visual evidence only; requires --capture_dir)"
    )
    group.add_argument(
        "--capture_dir",
        type=str,
        default=None,
        help=(
            "Non-official helper: write MP4 videos, key PNG snapshots and JSON metadata "
            "to this directory. When omitted, this helper behaves like scripts/rollout.py."
        ),
    )
    group.add_argument(
        "--capture_every",
        type=int,
        default=2,
        help="Capture one video frame every N control steps (default: 2).",
    )
    group.add_argument(
        "--capture_fps",
        type=float,
        default=30.0,
        help="Playback FPS for the front+wrist MP4 video (default: 30).",
    )
    group.add_argument(
        "--capture_video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Capture an MP4 per episode when --capture_dir is set (default: on).",
    )
    group.add_argument(
        "--capture_snapshots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write first/mid/last PNG snapshots per episode when --capture_dir is set (default: on).",
    )


# ---------------------------------------------------------------------------
# Frame conversion / layout helpers (numpy only)
# ---------------------------------------------------------------------------


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def to_rgb_uint8(frame: Any, copy: bool = True) -> np.ndarray:
    """Return a contiguous HxWx3 uint8 RGB copy/view without mutating ``frame``."""
    arr = _to_numpy(frame)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3:
        raise ValueError(f"expected an HxWx3 image frame, got shape {arr.shape}")
    channels = arr.shape[2]
    if channels == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif channels == 4:
        arr = arr[..., :3]
    elif channels != 3:
        raise ValueError(f"expected 1, 3 or 4 image channels, got shape {arr.shape}")

    if arr.dtype == np.uint8:
        out = arr
    elif np.issubdtype(arr.dtype, np.floating):
        arr = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=255.0, neginf=0.0)
        scale = 255.0 if (arr.size == 0 or float(np.max(np.abs(arr))) <= 1.0) else 1.0
        out = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    else:
        out = np.clip(arr, 0, 255).astype(np.uint8)

    if copy:
        out = np.array(out, dtype=np.uint8, copy=True)
    if not out.flags.c_contiguous:
        out = np.ascontiguousarray(out)
    return out


def resize_rgb_nearest(image: Any, target_h: int, target_w: int) -> np.ndarray:
    """Nearest-neighbour resize (no OpenCV/Pillow dependency)."""
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target size must be positive, got {target_h}x{target_w}")
    arr = to_rgb_uint8(image, copy=False)
    src_h, src_w = arr.shape[:2]
    if src_h == target_h and src_w == target_w:
        return np.array(arr, dtype=np.uint8, copy=True, order="C")
    ys = (np.arange(target_h, dtype=np.int64) * src_h) // target_h
    xs = (np.arange(target_w, dtype=np.int64) * src_w) // target_w
    out = arr[ys[:, None], xs[None, :]]
    return np.ascontiguousarray(out)


def stack_front_wrist(front: Any, wrist: Any) -> np.ndarray:
    """Horizontally concatenate front (left) and wrist (right) as RGB uint8.

    Width/height are padded by one pixel if needed so yuv420p MP4 encoders always
    accept the frame (640x480 + 640x480 -> 1280x480).
    """
    left = to_rgb_uint8(front, copy=False)
    right = to_rgb_uint8(wrist, copy=False)
    if left.shape[0] != right.shape[0]:
        target_h = max(left.shape[0], right.shape[0])
        left = resize_rgb_nearest(
            left, target_h, max(1, int(round(left.shape[1] * target_h / left.shape[0])))
        )
        right = resize_rgb_nearest(
            right, target_h, max(1, int(round(right.shape[1] * target_h / right.shape[0])))
        )
    stacked = np.concatenate([left, right], axis=1)
    height, width = stacked.shape[:2]
    pad_h = height % 2
    pad_w = width % 2
    if pad_h or pad_w:
        stacked = np.pad(stacked, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return np.ascontiguousarray(stacked)


def frame_steps(num_steps: int, every: int) -> list[int]:
    """Video frame indices: step 0, every N steps, and always the last step."""
    num_steps = int(num_steps)
    every = max(1, int(every))
    if num_steps <= 0:
        return []
    steps = list(range(0, num_steps, every))
    last = num_steps - 1
    if steps[-1] != last:
        steps.append(last)
    return steps


def snapshot_steps(num_steps: int) -> dict[str, int]:
    """First/mid/last snapshot steps for an episode of ``num_steps`` control steps."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    num_steps = int(num_steps)
    return {
        "first": 0,
        "mid": (num_steps - 1) // 2,
        "last": num_steps - 1,
    }


# ---------------------------------------------------------------------------
# Naming / metadata helpers
# ---------------------------------------------------------------------------


def sanitize_task_slug(task_id: Any) -> str:
    text = str(task_id if task_id is not None else "task")
    text = re.sub(r"\.py$", "", text)
    text = text.replace("/", "_").replace("\\", "_").replace(":", "_")
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._-")
    return (text or "task")[:80]


def make_tag(task_id: Any, seed: Any, run_stamp: str | None = None) -> str:
    tag = f"{sanitize_task_slug(task_id)}_seed{seed}"
    if run_stamp:
        tag = f"{tag}_{sanitize_task_slug(run_stamp)}"
    return tag


def episode_output_paths(capture_dir: Any, tag: str, episode_index: int) -> dict[str, Path]:
    root = Path(capture_dir)
    idx = int(episode_index)
    base = f"{tag}_episode_{idx}"
    return {
        "video": root / f"{base}.mp4",
        "metadata": root / f"{base}.json",
        "snapshot_prefix": f"{base}_step",
    }


def snapshot_path(
    capture_dir: Any, tag: str, episode_index: int, step: int, role: str
) -> Path:
    root = Path(capture_dir)
    return root / f"{tag}_episode_{int(episode_index)}_step_{int(step):06d}_{role}.png"


def build_episode_metadata(
    *,
    task_id: Any,
    seed: Any,
    checkpoint: Any,
    policy_type: Any,
    tag: str,
    episode_index: int,
    status: str,
    num_steps: int,
    capture_every: int,
    capture_fps: float,
    capture_video: bool,
    capture_snapshots: bool,
    video_path: str | None,
    video_steps: list[int],
    snapshots: list[dict[str, Any]],
) -> dict[str, Any]:
    num_steps = int(num_steps)
    return {
        "helper": HELPER_LABEL,
        "official_rollout_source": OFFICIAL_ROLLOUT_RELPATH,
        "official_rollout_commit": OFFICIAL_ROLLOUT_COMMIT,
        "official_rollout_sha256": OFFICIAL_ROLLOUT_SHA256,
        "note": HELPER_NOTE,
        "task": task_id,
        "seed": seed,
        "checkpoint": checkpoint,
        "policy_type": policy_type,
        "tag": tag,
        "episode_index": int(episode_index),
        "status": status,
        "final_status": status,
        "num_control_steps": num_steps,
        "step_range": [0, num_steps - 1] if num_steps > 0 else [],
        "capture_every": int(capture_every),
        "capture_fps": float(capture_fps),
        "capture_video_enabled": bool(capture_video),
        "capture_snapshots_enabled": bool(capture_snapshots),
        "video": video_path,
        "video_frame_steps": list(video_steps),
        "video_num_frames": len(video_steps),
        "snapshots": snapshots,
    }


def write_json(path: Any, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# PNG writer + optional text overlay (stdlib + optional Pillow)
# ---------------------------------------------------------------------------


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_png(rgb: Any) -> bytes:
    """Encode an HxWx3 uint8 array as an 8-bit RGB PNG using only stdlib zlib."""
    arr = to_rgb_uint8(rgb, copy=False)
    height, width = arr.shape[:2]
    raw = b"".join(b"\x00" + arr[row].tobytes() for row in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raw, 6))
        + _png_chunk(b"IEND", b"")
    )


def write_png(path: Any, rgb: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = encode_png(rgb)
    tmp = target.with_name(target.name + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def annotate_frame(rgb: Any, text: str) -> np.ndarray:
    """Return a new frame with small label text; falls back to a plain copy without Pillow."""
    arr = to_rgb_uint8(rgb, copy=False)
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return np.array(arr, dtype=np.uint8, copy=True)
    try:
        image = Image.fromarray(np.ascontiguousarray(arr), mode="RGB")
        draw = ImageDraw.Draw(image)
        font = None
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
        except Exception:
            pass
        if font is None:
            try:
                font = ImageFont.load_default(size=16)
            except Exception:
                font = ImageFont.load_default()
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except Exception:
            try:
                text_w, text_h = draw.textsize(text, font=font)
            except Exception:
                text_w, text_h = 6 * len(text), 11
        draw.rectangle([4, 4, 4 + text_w + 8, 4 + text_h + 8], fill=(0, 0, 0))
        draw.text((8, 8), text, fill=(255, 255, 255), font=font)
        return (
            np.frombuffer(image.tobytes(), dtype=np.uint8)
            .reshape(image.height, image.width, 3)
            .copy()
        )
    except Exception:
        return np.array(arr, dtype=np.uint8, copy=True)


# ---------------------------------------------------------------------------
# MP4 writers (ffmpeg CLI preferred; OpenCV VideoWriter fallback)
# ---------------------------------------------------------------------------


class _FrameWriter:
    def write(self, rgb: Any) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> int:  # pragma: no cover - interface
        return 0


_FFMPEG_ENCODER_ARGS: dict[str, list[str] | None] = {}


def _ffmpeg_encoder_args(ffmpeg: str) -> list[str] | None:
    if ffmpeg in _FFMPEG_ENCODER_ARGS:
        return _FFMPEG_ENCODER_ARGS[ffmpeg]
    args: list[str] | None = None
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        names = set()
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VASX":
                names.add(parts[1])
        if "libx264" in names:
            args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "2"]
        elif "mpeg4" in names:
            args = ["-c:v", "mpeg4", "-q:v", "3", "-threads", "2"]
    except Exception:
        args = None
    _FFMPEG_ENCODER_ARGS[ffmpeg] = args
    return args


class _FfmpegWriter(_FrameWriter):
    def __init__(self, ffmpeg: str, path: Path, width: int, height: int, fps: float):
        encoder_args = _ffmpeg_encoder_args(ffmpeg)
        if not encoder_args:
            raise RuntimeError("ffmpeg has neither libx264 nor mpeg4 encoder")
        self.width = int(width)
        self.height = int(height)
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{float(fps):g}",
            "-i",
            "pipe:0",
            "-an",
            *encoder_args,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write(self, rgb: Any) -> None:
        frame = to_rgb_uint8(rgb, copy=False)
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            raise ValueError(
                f"frame is {frame.shape[1]}x{frame.shape[0]}, expected {self.width}x{self.height}"
            )
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("ffmpeg writer is closed")
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> int:
        proc = self._proc
        self._proc = None
        if proc is None:
            return 0
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            return int(proc.wait(timeout=20))
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            return -9


class _Cv2Writer(_FrameWriter):
    def __init__(self, path: Path, width: int, height: int, fps: float):
        import cv2

        self._cv2 = cv2
        self.width = int(width)
        self.height = int(height)
        self._writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (self.width, self.height),
        )
        if not self._writer.isOpened():
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
            raise RuntimeError(f"cv2.VideoWriter could not open {path}")

    def write(self, rgb: Any) -> None:
        frame = to_rgb_uint8(rgb, copy=False)
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            raise ValueError(
                f"frame is {frame.shape[1]}x{frame.shape[0]}, expected {self.width}x{self.height}"
            )
        if self._writer is None:
            raise RuntimeError("cv2 writer is closed")
        self._writer.write(np.ascontiguousarray(frame[:, :, ::-1]))

    def close(self) -> int:
        writer = self._writer
        self._writer = None
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass
        return 0


def _open_video_writer(path: Any, width: int, height: int, fps: float) -> _FrameWriter:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        try:
            return _FfmpegWriter(ffmpeg, target, width, height, fps)
        except Exception as exc:
            errors.append(f"ffmpeg: {type(exc).__name__}: {exc}")
    try:
        return _Cv2Writer(target, width, height, fps)
    except Exception as exc:
        errors.append(f"cv2: {type(exc).__name__}: {exc}")
    raise RuntimeError("no usable MP4 writer backend (" + "; ".join(errors) + ")")


# ---------------------------------------------------------------------------
# Episode/session capture state
# ---------------------------------------------------------------------------


def _to_python_bool_list(mask: Any, limit: int) -> list[bool]:
    if hasattr(mask, "detach"):
        mask = mask.detach()
    if hasattr(mask, "cpu"):
        mask = mask.cpu()
    if hasattr(mask, "tolist"):
        values = mask.tolist()
    else:
        values = list(mask)
    if not isinstance(values, list):
        values = [values]
    out = [bool(v) for v in values[:limit]]
    if len(out) < limit:
        out.extend([False] * (limit - len(out)))
    return out


def _select_env_frame(array: np.ndarray, env_index: int) -> np.ndarray:
    if array.ndim == 4:
        if env_index < 0 or env_index >= array.shape[0]:
            raise IndexError(f"env_index {env_index} out of range for batch {array.shape[0]}")
        frame = array[env_index]
    elif array.ndim == 3:
        if env_index != 0:
            raise IndexError(f"unbatched frame cannot be indexed with env_index {env_index}")
        frame = array
    else:
        raise ValueError(f"unexpected observation frame shape {array.shape}")
    return to_rgb_uint8(frame, copy=True)


class _EpisodeCapture:
    def __init__(self, episode_index: int, candidate_interval: int):
        self.episode_index = int(episode_index)
        self.steps_observed = 0
        self.candidate_interval = max(1, int(candidate_interval))
        self.first_front: np.ndarray | None = None
        self.first_wrist: np.ndarray | None = None
        self.last_front: np.ndarray | None = None
        self.last_wrist: np.ndarray | None = None
        self.candidates: list[tuple[int, np.ndarray]] = []
        self.video_writer: _FrameWriter | None = None
        self.video_path: Path | None = None
        self.video_steps: list[int] = []
        self.video_failed = False

    def close_video(self) -> int:
        writer = self.video_writer
        self.video_writer = None
        if writer is None:
            return 0
        return writer.close()


class CaptureSession:
    """Per-rollout capture state; every public method swallows capture errors.

    The session observes policy input frames only.  It never modifies the
    observation dict, policy state, action tensor, RNG or JSONL log.
    """

    def __init__(
        self,
        capture_dir: Any,
        task_id: Any,
        seed: Any = None,
        checkpoint: Any = None,
        policy_type: Any = None,
        capture_every: int = 2,
        capture_fps: float = 30.0,
        capture_video: bool = True,
        capture_snapshots: bool = True,
        tag: str | None = None,
        candidate_interval: int | None = None,
    ):
        self.disabled = False
        self.task_id = task_id
        self.seed = seed
        self.checkpoint = checkpoint
        self.policy_type = policy_type
        self.capture_every = max(1, int(capture_every))
        self.capture_fps = float(capture_fps)
        self.capture_video = bool(capture_video)
        self.capture_snapshots = bool(capture_snapshots)
        self.tag = tag or make_tag(task_id, seed)
        self.candidate_interval = int(
            candidate_interval
            if candidate_interval is not None
            else max(self.capture_every, 60)
        )
        self.capture_dir = Path(".")
        self._active: dict[int, _EpisodeCapture] = {}
        self._episodes_metadata: list[dict[str, Any]] = []
        self._closed = False
        self._summary_written = False
        try:
            self.capture_dir = Path(capture_dir)
            self.capture_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self._fail("init", exc)

    # -- error handling -----------------------------------------------------

    def _fail(self, where: str, exc: BaseException) -> None:
        if not self.disabled:
            self.disabled = True
            print(
                f"[rollout-capture] warning: capture disabled after error in {where}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
        for episode in list(self._active.values()):
            try:
                episode.close_video()
            except Exception:
                pass
        self._active.clear()

    def _video_warn(self, where: str, exc: BaseException) -> None:
        self.capture_video = False
        for episode in list(self._active.values()):
            episode.video_failed = True
            try:
                episode.close_video()
            except Exception:
                pass
        print(
            f"[rollout-capture] warning: MP4 capture disabled after {where}: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

    # -- round / episode lifecycle -----------------------------------------

    def episode_path(self, episode_index: int, kind: str) -> Path:
        paths = episode_output_paths(self.capture_dir, self.tag, episode_index)
        return paths["video"] if kind == "video" else paths["metadata"]

    def begin_round(self, episode_indices: list[int]) -> None:
        if self.disabled:
            return
        try:
            for env_index in list(self._active):
                self._finish_episode(env_index, "aborted")
            for env_index, episode_index in enumerate(episode_indices):
                self._active[int(env_index)] = _EpisodeCapture(
                    int(episode_index), self.candidate_interval
                )
        except Exception as exc:
            self._fail("begin_round", exc)

    def observe_step(self, obs_dict: dict[str, Any], batch: int | None = None) -> None:
        if self.disabled or not self._active:
            return
        try:
            front_np = _to_numpy(obs_dict["front"])
            wrist_np = _to_numpy(obs_dict["wrist"])
            env_indices = sorted(self._active)
            if batch is not None:
                env_indices = [index for index in env_indices if index < int(batch)]
            for env_index in env_indices:
                episode = self._active[env_index]
                front = _select_env_frame(front_np, env_index)
                wrist = _select_env_frame(wrist_np, env_index)
                self._observe_episode(episode, front, wrist)
        except Exception as exc:
            self._fail("observe_step", exc)

    def _observe_episode(
        self, episode: _EpisodeCapture, front: np.ndarray, wrist: np.ndarray
    ) -> None:
        step = episode.steps_observed
        episode.steps_observed += 1
        if step == 0:
            episode.first_front = front
            episode.first_wrist = wrist
        episode.last_front = front
        episode.last_wrist = wrist

        if self.capture_video and (step == 0 or step % self.capture_every == 0):
            try:
                stacked = stack_front_wrist(front, wrist)
                if episode.video_writer is None:
                    path = self.episode_path(episode.episode_index, "video")
                    episode.video_writer = _open_video_writer(
                        path, stacked.shape[1], stacked.shape[0], self.capture_fps
                    )
                    episode.video_path = path
                episode.video_writer.write(stacked)
                episode.video_steps.append(step)
            except Exception as exc:
                episode.video_failed = True
                self._video_warn(f"episode {episode.episode_index} step {step}", exc)

        if self.capture_snapshots and (step == 0 or step % episode.candidate_interval == 0):
            stacked = stack_front_wrist(front, wrist)
            if not episode.candidates or episode.candidates[-1][0] != step:
                episode.candidates.append((step, stacked))
            if len(episode.candidates) > 48:
                episode.candidates = episode.candidates[::2]
                episode.candidate_interval *= 2

    def mark_finished(self, done_mask: Any, success_mask: Any, batch: int) -> None:
        if self.disabled or not self._active:
            return
        try:
            limit = int(batch)
            done = _to_python_bool_list(done_mask, limit)
            succeeded = _to_python_bool_list(success_mask, limit)
            for env_index in list(self._active):
                if env_index < limit and done[env_index]:
                    status = "succeeded" if succeeded[env_index] else "failed"
                    self._finish_episode(env_index, status)
        except Exception as exc:
            self._fail("mark_finished", exc)

    def finish_round(self) -> None:
        if self.disabled:
            return
        try:
            for env_index in list(self._active):
                self._finish_episode(env_index, "aborted")
        except Exception as exc:
            self._fail("finish_round", exc)

    # -- episode finalization ----------------------------------------------

    def _finish_episode(self, env_index: int, status: str) -> None:
        episode = self._active.pop(env_index, None)
        if episode is None:
            return
        num_steps = episode.steps_observed
        video_path: str | None = None
        video_steps: list[int] = []

        try:
            if episode.video_writer is not None and num_steps > 0:
                try:
                    last_step = num_steps - 1
                    if not episode.video_steps or episode.video_steps[-1] != last_step:
                        stacked_last = stack_front_wrist(episode.last_front, episode.last_wrist)
                        episode.video_writer.write(stacked_last)
                        episode.video_steps.append(last_step)
                    rc = episode.close_video()
                    if rc not in (0, None):
                        raise RuntimeError(f"video encoder exited with status {rc}")
                    if episode.video_path is not None and not episode.video_failed:
                        video_path = str(episode.video_path)
                        video_steps = list(episode.video_steps)
                    else:
                        raise RuntimeError("video capture failed earlier in this episode")
                except Exception as exc:
                    episode.video_failed = True
                    for other in self._active.values():
                        other.video_failed = True
                    self._video_warn(f"episode {episode.episode_index} finalize", exc)
            elif episode.video_writer is not None:
                try:
                    episode.close_video()
                except Exception:
                    pass

            if episode.video_failed and episode.video_path is not None:
                try:
                    if episode.video_path.exists() and episode.video_path.stat().st_size == 0:
                        episode.video_path.unlink()
                except OSError:
                    pass

            snapshots: list[dict[str, Any]] = []
            if self.capture_snapshots and num_steps > 0:
                steps = snapshot_steps(num_steps)
                first_frame = stack_front_wrist(episode.first_front, episode.first_wrist)
                last_frame = stack_front_wrist(episode.last_front, episode.last_wrist)
                mid_step = steps["mid"]
                mid_frame = first_frame
                if episode.candidates:
                    candidate_step, candidate_frame = min(
                        episode.candidates,
                        key=lambda item: (abs(item[0] - mid_step), item[0]),
                    )
                    mid_step = candidate_step
                    mid_frame = candidate_frame
                role_frames = [
                    ("first", steps["first"], first_frame),
                    ("mid", mid_step, mid_frame),
                    ("last", steps["last"], last_frame),
                ]
                for role, step, frame in role_frames:
                    label = (
                        f"ep {episode.episode_index} | step {step} | {role} | {status}"
                    )
                    annotated = annotate_frame(frame, label)
                    path = snapshot_path(
                        self.capture_dir,
                        self.tag,
                        episode.episode_index,
                        step,
                        role,
                    )
                    write_png(path, annotated)
                    snapshots.append({"role": role, "step": int(step), "path": str(path)})

            metadata = build_episode_metadata(
                task_id=self.task_id,
                seed=self.seed,
                checkpoint=self.checkpoint,
                policy_type=self.policy_type,
                tag=self.tag,
                episode_index=episode.episode_index,
                status=status,
                num_steps=num_steps,
                capture_every=self.capture_every,
                capture_fps=self.capture_fps,
                capture_video=self.capture_video,
                capture_snapshots=self.capture_snapshots,
                video_path=video_path,
                video_steps=video_steps,
                snapshots=snapshots,
            )
            write_json(
                episode_output_paths(self.capture_dir, self.tag, episode.episode_index)["metadata"],
                metadata,
            )
            self._episodes_metadata.append(metadata)
        finally:
            try:
                episode.close_video()
            except Exception:
                pass

    def close(self) -> None:
        if self._closed:
            return
        try:
            if not self.disabled:
                for env_index in list(self._active):
                    self._finish_episode(env_index, "aborted")
                if not self._summary_written:
                    self._summary_written = True
                    summary = {
                        "helper": HELPER_LABEL,
                        "official_rollout_source": OFFICIAL_ROLLOUT_RELPATH,
                        "official_rollout_commit": OFFICIAL_ROLLOUT_COMMIT,
                        "official_rollout_sha256": OFFICIAL_ROLLOUT_SHA256,
                        "note": HELPER_NOTE,
                        "task": self.task_id,
                        "seed": self.seed,
                        "checkpoint": self.checkpoint,
                        "policy_type": self.policy_type,
                        "tag": self.tag,
                        "capture_dir": str(self.capture_dir),
                        "capture_every": self.capture_every,
                        "capture_fps": self.capture_fps,
                        "capture_video_enabled": bool(self.capture_video),
                        "capture_snapshots_enabled": bool(self.capture_snapshots),
                        "episodes": self._episodes_metadata,
                    }
                    write_json(
                        self.capture_dir / f"{self.tag}_capture_summary.json", summary
                    )
        except Exception as exc:
            self._fail("close", exc)
        finally:
            self._closed = True


def create_capture_session(args: Any, task_id: Any) -> CaptureSession | None:
    """Build a session only when --capture_dir is set; never raises into rollout."""
    capture_dir = getattr(args, "capture_dir", None)
    if not capture_dir:
        return None
    try:
        capture_every = int(getattr(args, "capture_every", 2))
        capture_fps = float(getattr(args, "capture_fps", 30.0))
        if capture_every < 1:
            raise ValueError(f"--capture_every must be >= 1, got {capture_every}")
        if not (capture_fps > 0.0):
            raise ValueError(f"--capture_fps must be > 0, got {capture_fps}")
        session = CaptureSession(
            capture_dir=capture_dir,
            task_id=task_id,
            seed=getattr(args, "seed", None),
            checkpoint=getattr(args, "policy_checkpoint_path", None),
            policy_type=getattr(args, "policy_type", None),
            capture_every=capture_every,
            capture_fps=capture_fps,
            capture_video=bool(getattr(args, "capture_video", True)),
            capture_snapshots=bool(getattr(args, "capture_snapshots", True)),
        )
        if session.disabled:
            return None
        return session
    except Exception as exc:
        print(
            f"[rollout-capture] warning: capture disabled: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return None
