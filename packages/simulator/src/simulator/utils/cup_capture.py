"""Optional, read-only cup telemetry for generation and rollout. See docs/cup_capture.md."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

_FPS = 12
_CAMERAS = ("front", "wrist")
_MISSING = dict(blue_xyz=None, pink_xyz=None, delta_xyz=None, strict_success=None)


def _warn(channel: str, error) -> None:
    print(f"[cup capture] {channel}: {error}", file=sys.stderr, flush=True)


def _positions(scene, count: int, hand=()) -> list[dict]:
    """Match eval/cup_stacking_eval.py in the original tensor dtype, before rounding or changing origin."""
    import torch

    blue = scene["blue_cup"].data.root_pos_w[:count]
    pink = scene["pink_cup"].data.root_pos_w[:count]
    origin = scene.env_origins[:count]
    delta = blue - pink
    strict = torch.all(torch.abs(delta[:, :2]) <= 0.02, dim=1)
    strict &= (delta[:, 2] >= 0.08) & (delta[:, 2] <= 0.10)
    # Transfer the whole batch in one synchronization. Positions match the rollout log's local frame.
    parts = [blue - origin, pink - origin, delta, strict[:, None], *hand]
    positions = []
    for row in torch.cat(parts, dim=1).tolist():
        pose = dict(blue_xyz=row[:3], pink_xyz=row[3:6], delta_xyz=row[6:9], strict_success=bool(row[9]))
        if not all(map(math.isfinite, row[:9])):
            pose = _MISSING.copy()
        if row[10:] and all(map(math.isfinite, row[10:])):
            pose.update(ee_xyz=row[10:13], finger_pos=row[13:15])
        positions.append(pose)
    return positions


def _rgb_pair(observation, env_id: int):
    import numpy as np

    images = [observation[name][env_id].detach().cpu().numpy() for name in _CAMERAS]
    return np.concatenate(images, axis=1)


def _publish(path: Path, rgb) -> None:
    """Readers opening the live path see only complete JPEGs, even during encoding."""
    from PIL import Image

    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    try:
        with tmp:
            Image.fromarray(rgb).save(tmp, format="JPEG", quality=85)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class _Clip:
    """One CPU-encoded MP4 per attempted episode. Publish only after flushing the encoder."""

    def __init__(self, path: Path, fps: Fraction, rgb):
        import av

        self.path = path
        self.tmp = path.with_suffix(".part.mp4")
        self.container = av.open(str(self.tmp), mode="w")
        self.stream = self.container.add_stream("libx264", rate=fps)
        self.stream.height, self.stream.width = rgb.shape[:2]
        self.stream.pix_fmt = "yuv420p"
        self.stream.thread_count = 1
        self.stream.options = {"preset": "ultrafast", "crf": "19"}
        self.frames = 0

    def write(self, rgb) -> None:
        import av

        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        self.container.mux(self.stream.encode(frame))
        self.frames += 1

    def finish(self) -> dict:
        try:
            self.container.mux(self.stream.encode())
        finally:
            self.container.close()
        self.tmp.replace(self.path)
        return {"video": self.path.name, "frames": self.frames}


class CupCapture:
    """Observe existing policy camera tensors, cup poses and decisions without changing them."""

    def __init__(self, env, args, rollout_log: Path | str | None = None):
        self.env = env
        self.active: set[int] = set()
        self.clips: dict[int, _Clip] = {}
        self.live = self.record = None
        self.logs = {}
        self.next_live = 0.0
        self.pre_reset = None
        self.position_warning = False
        live = os.getenv("CUP_LIVE_PATH")
        record = os.getenv("CUP_RECORD_DIR")
        audit = os.getenv("CUP_AUDIT")
        if not (live or record or audit):
            return
        if not {"blue_cup", "pink_cup"}.issubset(getattr(env.cfg, "tracked_object_names", ())):
            return

        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"-{os.getpid()}"
        self.dt = env.step_dt
        self.stride = max(1, round(1 / (self.dt * _FPS)))
        self.fps = Fraction(1 / (self.dt * self.stride)).limit_denominator(1000)
        official_path = Path(rollout_log).resolve() if rollout_log is not None else None
        if live:
            try:
                path = Path(live)
                if path.resolve() == official_path or (audit and path.resolve() == Path(audit).resolve()):
                    raise ValueError("choose a live JPEG path distinct from all logs")
                path.parent.mkdir(parents=True, exist_ok=True)
                self.live = path
            except (OSError, ValueError) as exc:
                _warn("live disabled", exc)
        if record:
            try:
                folder = Path(record) / self.run_id
                folder.mkdir(parents=True)
                self.logs["metadata"] = (folder / "metadata.jsonl").open("x", buffering=1)
                self.record = folder
            except OSError as exc:
                _warn("recording disabled", exc)
        if audit:
            try:
                path = Path(audit)
                if path.resolve() == official_path:
                    raise ValueError("choose an audit path distinct from the official rollout log")
                path.parent.mkdir(parents=True, exist_ok=True)
                self.logs["audit"] = path.open("a", buffering=1)
            except (OSError, ValueError) as exc:
                _warn("audit disabled", exc)
        self.track_hand = "audit" in self.logs and "ee_frame" in getattr(env.scene, "sensors", {})
        self._log(
            "header",
            version=1,
            experiment_id=os.getenv("CUP_EXPERIMENT_ID") or self.run_id,
            mode="rollout" if rollout_log is not None else "generate",
            task=args.task,
            seed=env.cfg.seed,
            controller=getattr(args, "policy_type", "state_machine"),
            checkpoint=getattr(args, "policy_checkpoint_path", None),
            rollout_log=str(rollout_log) if rollout_log is not None else None,
            num_envs=env.num_envs,
            step_dt=self.dt,
            cameras=_CAMERAS,
            video_fps=float(self.fps),
            video_stride=self.stride,
            recording_dir=str(self.record) if self.record else None,
        )
        print(f"[cup capture] live={self.live} record={self.record} audit={audit}", flush=True)

    def _log(self, event: str, **fields) -> None:
        if not self.logs or (event == "step" and "audit" not in self.logs):
            return
        line = (
            json.dumps({"type": event, "run_id": self.run_id, **fields}, allow_nan=False, separators=(",", ":"))
            + "\n"
        )
        for name, log in list(self.logs.items()):
            if event == "step" and name == "metadata":
                continue
            try:
                log.write(line)
            except OSError as exc:
                _warn(f"{name} disabled", exc)
                del self.logs[name]
                with suppress(OSError):
                    log.close()

    def start_round(self, first_episode: int, count: int) -> None:
        """Call after each explicit reset that starts real attempts, excluding final flush resets."""
        if not (self.logs or self.live or self.record):
            return
        self.first_episode = first_episode
        self.count = count
        self.active = set(range(count))
        self.step_index = 0
        self.first_strict = [None] * count
        self.pre_reset = None
        self._sample("reset")
        self._frames()

    @contextmanager
    def observe_resets(self):
        """Save terminal positions before Isaac Lab's automatic in-step reset overwrites them."""
        manager = self.env.recorder_manager if self.logs else None
        if manager is not None:
            original = manager.record_pre_reset
            instance_override = "record_pre_reset" in vars(manager)

            def before_reset(env_ids, *args, **kwargs):
                # All slots are at the same physics step here. Keep the original call and return value.
                self.pre_reset = self._read_positions()
                return original(env_ids, *args, **kwargs)

            manager.record_pre_reset = before_reset
        try:
            yield
        finally:
            if manager is not None:
                if instance_override:
                    manager.record_pre_reset = original
                else:
                    del manager.record_pre_reset
            self.abort()

    def _read_positions(self) -> list[dict]:
        # The existing Franka frame and fingers help distinguish a missed approach from a failed grasp.
        hand = ()
        if self.track_hand:
            try:
                scene = self.env.scene
                ee = scene["ee_frame"].data
                tip = ee.target_frame_names.index("end_effector")
                hand = (
                    ee.target_pos_w[: self.count, tip] - scene.env_origins[: self.count],
                    scene["robot"].data.joint_pos[: self.count, -2:],
                )
            except Exception as exc:
                _warn("hand tracking disabled", exc)
                self.track_hand = False
        try:
            return _positions(self.env.scene, self.count, hand)
        except Exception as exc:
            # A missing measurement must never prevent the real recorder's pre-reset hook.
            if not self.position_warning:
                _warn("positions unavailable", exc)
                self.position_warning = True
            return [_MISSING] * self.count

    def _sample(self, event: str, phase: int | None = None, finished=()) -> None:
        if not self.logs:
            return
        self.positions = self.pre_reset or self._read_positions()
        if finished and self.pre_reset is None:
            _warn("terminal positions unavailable", "no pre-reset callback")
            for e in finished:
                self.positions[e] = _MISSING
        self.pre_reset = None
        for e in sorted(self.active):
            if self.positions[e]["strict_success"] and self.first_strict[e] is None:
                self.first_strict[e] = self.step_index
            self._log(event, **self._fields(e), phase=phase)

    def _fields(self, e: int) -> dict:
        return dict(
            episode=self.first_episode + e,
            attempt=self.first_episode + e + 1,
            env_id=e,
            step=self.step_index,
            sim_time_s=self.step_index * self.dt,
            **self.positions[e],
        )

    def _frames(self) -> None:
        if not self.active or not (self.live or self.record):
            return
        now = time.monotonic()
        live = self.live and now >= self.next_live
        record = self.record and self.step_index % self.stride == 0
        if not (live or record):
            return
        # Continue following a counted attempt if a lower numbered slot finished early.
        preview = min(self.active)
        for e in sorted(self.active) if record else [preview]:
            try:
                rgb = _rgb_pair(self.env.obs_buf["policy"], e)
            except Exception as exc:
                _warn("camera capture disabled", exc)
                self.live = self.record = None
                return
            if e == preview and live:
                try:
                    _publish(self.live, rgb)
                    self.next_live += 1 / _FPS
                    if self.next_live <= now:
                        self.next_live = now + 1 / _FPS
                except Exception as exc:
                    _warn("live disabled", exc)
                    self.live = None
            if record:
                try:
                    if e not in self.clips:
                        path = self.record / f"episode-{self.first_episode + e:06d}-env-{e:02d}.mp4"
                        self.clips[e] = _Clip(path, self.fps, rgb)
                    self.clips[e].write(rgb)
                except Exception as exc:
                    _warn("recording disabled", exc)
                    self.record = None
                    return

    def step(self, *, phase: int | None = None, newly_done=None, terminated=None) -> None:
        if not self.active:
            return
        self.step_index += 1
        finished = []
        if newly_done is not None:
            finished = [e for e, done in enumerate(newly_done[: self.count].tolist()) if done and e in self.active]
        self._sample("step", phase, finished)
        for e in finished:
            success = bool(terminated[e])
            self.finish(e, "succeeded" if success else "failed", "terminated" if success else "time_out")
        # Auto-reset slots now contain a different episode's images. Never append them to a clip.
        self._frames()

    def finish(self, e: int, status: str, reason: str) -> None:
        if e not in self.active:
            return
        self.active.remove(e)
        video = {}
        if e in self.clips:
            try:
                video = self.clips.pop(e).finish()
            except Exception as exc:
                _warn("video finalization failed", exc)
        if self.logs:
            self._log(
                "result",
                **self._fields(e),
                status=status,
                reason=reason,
                first_strict_step=self.first_strict[e],
                **video,
            )

    def abort(self) -> None:
        for e in sorted(self.active):
            self.finish(e, "aborted", "interrupted")

    def close(self) -> None:
        self.abort()
        for log in self.logs.values():
            try:
                log.close()
            except OSError as exc:
                _warn("log close failed", exc)
        self.logs.clear()
