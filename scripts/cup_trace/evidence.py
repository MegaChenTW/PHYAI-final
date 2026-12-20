"""Decode measured video frames on the CPU. Captions sit outside the camera pixels."""

from __future__ import annotations

import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _clip(args, header, report):
    """Check the recording manifest and the clip's identity before assigning any labels."""
    directory = args.clips_dir or header.get("recording_dir")
    if not directory or not report["video"]:
        raise ValueError("No recorded clip in this audit")
    directory = Path(directory)
    name = Path(report["video"])
    if name.name != report["video"] or name.suffix.lower() != ".mp4":
        raise ValueError("Expected an MP4 filename inside the recording directory")
    path = directory / name
    if path.resolve().parent != directory.resolve():
        raise ValueError("Clip path is outside its recording directory")
    manifest = directory / "metadata.jsonl"
    with manifest.open(encoding="utf-8") as src:
        metadata = json.loads(next(src, "{}"))
        if metadata.get("type") != "header" or metadata.get("cameras") != ["front", "wrist"]:
            raise ValueError("Expected the CupCapture front and wrist recording manifest")
        for field in ("run_id", "video_stride", "video_fps", "step_dt", "cameras"):
            if metadata.get(field) != header.get(field):
                raise ValueError(f"Recording manifest and audit disagree on {field}")
        records = [json.loads(line) for line in src if line.strip()]
    paired = [r for r in records if r.get("type") == "result" and r.get("episode") == report["episode"]]
    if len(paired) != 1:
        raise ValueError("Missing or ambiguous recording result")
    for key, column in (
        ("run_id", "run_id"),
        ("env_id", "env_id"),
        ("video", "video"),
        ("frames", "video_frames"),
        ("step", "end_step"),
        ("status", "audit_status"),
    ):
        if paired[0].get(key) != report[column]:
            raise ValueError(f"Recording result and audit disagree on {key}")
    return path


def _font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _caption(image, report, trace, index, sample, label):
    """Use the actual frame's audit sample. A terminal event may fall after this image."""
    width = max(image.width, 1280)
    top = 104
    out = Image.new("RGB", (width, top + image.height + 116), "#102132")
    out.paste(image, ((width - image.width) // 2, top))
    draw = ImageDraw.Draw(out)
    white, muted = "#F5FAFF", "#B2C9DE"

    def text(x, y, value, size=19, fill=white, bold=False, right=False, limit=0):
        font = _font(size, bold)
        if limit and font.getlength(value) > limit:
            while value and font.getlength(value + "...") > limit:
                value = value[:-1]
            value += "..."
        draw.text((x, y), value, font=font, fill=fill, anchor="rt" if right else "lt")

    checkpoint = Path(report["checkpoint"] or "")
    tag = checkpoint.parent.name if checkpoint.name == "pretrained_model" else checkpoint.name
    details = [report["experiment_id"] or report["run_id"], report["controller"], f"Seed {report['seed']}"]
    if tag:
        details.append(f"Checkpoint {tag}")
    text(22, 16, "    /    ".join(str(x) for x in details if x), 19, muted, limit=width - 380)
    text(width - 22, 15, f"Episode {report['episode']}    /    Env {report['env_id']}", 21, bold=True, right=True)
    text(22, 47, label, 23, bold=True, limit=width - 520)
    text(
        width - 22, 50, f"Frame {index}     Step {trace.steps[sample]}     {trace.t[sample]:.3f} s", 20, right=True
    )
    for start, color, name in ((0, "#76CAFF", "FRONT"), (width // 2, "#FFA6CD", "WRIST")):
        draw.rectangle((start, top - 4, start + width // 2 - 1, top - 1), fill=color)
        text(start + 22, 81, name, 14, color, bold=True)

    def mm(value, signed=False):
        if not np.isfinite(value):
            return "N/A"
        if abs(value) < 0.00005:
            return "0.0"
        return f"{value * 1000:+.1f}" if signed else f"{value * 1000:.1f}"

    y = top + image.height
    offsets = "     ".join(f"{k} {mm(v, True)}" for k, v in zip("XYZ", trace.delta[sample]))
    text(22, y + 17, f"Blue minus pink (mm)     {offsets}", 19, bold=True)
    rise = mm(trace.rise[sample], True) if trace.motion[sample] else "N/A"
    text(width - 22, y + 17, f"Rise (mm)  {rise}      Finger gap (mm)  {mm(trace.gap[sample])}", 19, right=True)
    source = {"official": "Official", "audit": "Audit", "final_geometry": "Final geometry"}[
        report["outcome_source"]
    ]
    outcome = (report["outcome"] or "unavailable").upper()
    verdict = f"{source} outcome    {outcome}"
    if report["failure_stage"]:
        verdict += f"       /       Failure stage    {report['failure_stage']}"
    color = {"SUCCEEDED": "#78DFC3", "FAILED": "#FFC882"}.get(outcome, muted)
    text(22, y + 53, verdict, 19, color, bold=True)
    text(width - 22, y + 53, f"Episode end    Step {report['end_step']}", 18, muted, right=True)
    detail = (
        report["issues"]
        or report["finding"]
        or "The image shows the recorded step. The outcome applies to the episode."
    )
    text(22, y + 86, detail, 17, muted, limit=width - 44)
    return out


def extract(args, header: dict, report: dict, trace) -> list[dict]:
    """Save reset, evidence (or midpoint), and last recorded frames with a step index CSV."""
    video = _clip(args, header, report)
    stride, fps, count = header.get("video_stride"), header.get("video_fps"), report["video_frames"]
    if type(stride) is not int or stride < 1 or type(count) is not int or count < 1:
        raise ValueError("Missing or invalid video stride or frame count")
    if not isinstance(fps, (int, float)) or not math.isclose(fps * stride * trace.dt, 1.0, abs_tol=1e-5):
        raise ValueError("Recorded video cadence disagrees with simulation timing")
    end = report["end_step"]
    if header["mode"] == "rollout" and report["audit_status"] != "aborted":
        end -= 1  # The terminating step returns reset imagery and is excluded from the MP4.
    if count != end // stride + 1:
        raise ValueError("Recording length does not match the sampled episode steps")
    middle = report["evidence_step"]
    kind = "strict_hit" if report["outcome"] == "succeeded" else "evidence"
    if middle is None:
        kind, middle = "midpoint", report["end_step"] // 2
    anchors = [("reset", 0), (kind, middle), ("last", (count - 1) * stride)]
    selected = {}
    for role, step in anchors:
        index = min(step // stride, count - 1)
        selected.setdefault(index, []).append((role, step))
    images = {}
    with av.open(str(video), mode="r") as src:
        decoded = 0
        for index, frame in enumerate(src.decode(video=0)):
            if frame.time is None or not math.isclose(frame.time, index / fps, abs_tol=0.001):
                raise ValueError("Video timestamps do not match the recorded cadence")
            if index in selected:
                images[index] = frame.to_image()
            decoded += 1
        if decoded != count:
            raise ValueError(f"Expected {count} video frames, decoded {decoded}")

    samples = {s: i for i, s in enumerate(trace.steps)}
    if any(i * stride not in samples for i in selected):
        raise ValueError("Missing audit sample for a selected frame")
    destination = args.out_dir / "frames"
    destination.mkdir(exist_ok=True)
    entries = []
    for index, roles in selected.items():
        step = index * stride
        file = destination / f"episode-{report['episode']:06d}-env-{report['env_id']:02d}-frame-{index:06d}.png"
        titles = {
            "reset": "Reset",
            "midpoint": "Midpoint",
            "last": "Last recorded frame",
            "evidence": "Stage evidence",
            "strict_hit": "Strict hit",
        }
        labels = []
        for role, target in roles:
            title = titles[role]
            if role in ("evidence", "strict_hit"):
                title = (
                    f"Before {title.lower()} at step {target}" if target != step else f"{title} at step {target}"
                )
            labels.append(title)
        image = _caption(images[index], report, trace, index, samples[step], "    /    ".join(labels))
        image.save(file)
        for role, target in roles:
            entries.append(
                {
                    "run_id": report["run_id"],
                    "episode": report["episode"],
                    "env_id": report["env_id"],
                    "role": role,
                    "requested_step": target,
                    "frame_index": index,
                    "frame_step": step,
                    "frame_time_s": step * trace.dt,
                    "video": str(video),
                    "image": str(file.relative_to(args.out_dir)),
                }
            )
    return entries
