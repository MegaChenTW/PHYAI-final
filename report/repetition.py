"""Compare a repeated first simulator batch without replacing any official trial."""

import argparse
import json
import math
import shlex
from itertools import zip_longest
from pathlib import Path

import av
import numpy as np


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def batch(folder):
    args = shlex.split((folder / "command.sh").read_text())
    ensure(args[2] == "record" and args[7] == "act", "Expected a recorded ACT run")
    count = int(args[6])
    with (folder / "rollout.jsonl").open() as source:
        header = json.loads(next(source))
        records = list(map(json.loads, source))
    ensure(
        count == header["num_envs"] and len(records) == int(args[5]) >= count,
        "Incomplete rollout",
    )
    header.pop("checkpoint")
    with (folder / "audit.jsonl").open() as source:
        capture = json.loads(next(source))
        ensure(
            capture["video_stride"] == 5 and capture["video_fps"] == 12,
            "Wrong capture rate",
        )
        histories = [[] for _ in range(count)]
        for row in map(json.loads, source):
            i = row["episode"]
            if i >= count:
                break
            ensure(i >= 0, "Invalid episode ID")
            histories[i].append(row)
    items = []
    fields = ("blue_xyz", "pink_xyz", "ee_xyz", "finger_pos")
    for i, rows in enumerate(histories):
        start, *movement, end = rows
        ensure(start["type"] == "reset" and end["type"] == "result", "Incomplete trial")
        ensure(
            len(movement) == end["step"]
            and all(
                r["type"] == "step" and r["step"] == j
                for j, r in enumerate(movement, 1)
            ),
            "Missing position sample",
        )
        official = records[i]
        ensure(
            official["episode"] == i
            and official["status"] == end["status"]
            and official["status"] in ("succeeded", "failed"),
            "Official outcome mismatch",
        )
        expected = math.ceil(end["step"] / 5)
        ensure(end["frames"] == expected, "Missing clip samples")
        values = np.array(
            [[x for k in fields for x in r[k]] for r in [start, *movement]], dtype=float
        )
        ensure(
            values.shape == (len(movement) + 1, 11) and np.isfinite(values).all(),
            "Invalid trajectory",
        )
        clip = folder / "clips" / capture["run_id"] / end["video"]
        items.append((official, end, values, clip))
    return (header, args[4], args[6:]), items


def decode(path, expected):
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        ensure(
            stream.average_rate == 12 and (stream.width, stream.height) == (1280, 480),
            "Wrong clip format",
        )
        count = 0
        for frame in clip.decode(video=0):
            ensure(abs(frame.time - count / 12) < 1e-4, "Unexpected frame timestamp")
            count += 1
            yield frame.to_ndarray(format="rgb24")
        ensure(count == expected, "Decoded frame count changed")


def camera_deltas(a, b):
    count = changed = pixels = 0
    first = None
    frames = [decode(item[3], item[1]["frames"]) for item in (a, b)]
    for left, right in zip_longest(*frames):
        if left is None or right is None:
            continue
        if not np.array_equal(left, right):
            if first is None:
                first = count
            changed += 1
            pixels += int(np.abs(left.astype(np.int16) - right).sum())
        count += 1
    ensure(count > 0, "No comparable video")
    return dict(
        common_frames=count,
        different_frames=changed,
        first_different_frame=first,
        mean_abs_rgb_error=pixels / (count * 1280 * 480 * 3),
    )


def comparison(original, repeat):
    for name in ("sources.sha256", "checkpoint.sha256"):
        ensure(
            (original / name).read_bytes() == (repeat / name).read_bytes(),
            f"Different {name}",
        )
    before, left = batch(original)
    after, right = batch(repeat)
    ensure(before == after, "Different evaluator, seed, control interval or checkpoint")
    results = []
    for a, b in zip(left, right, strict=True):
        ensure(
            all(a[0][k] == b[0][k] for k in ("episode", "factors", "instruction")),
            "Different scene",
        )
        size = min(len(a[2]), len(b[2]))
        diff = np.abs(a[2][:size] - b[2][:size])
        rows = np.flatnonzero(np.any(diff, axis=1))
        results.append(
            dict(
                episode=a[0]["episode"],
                status=[a[0]["status"], b[0]["status"]],
                steps=[a[1]["step"], b[1]["step"]],
                first_different_step=int(rows[0]) if rows.size else None,
                max_pose_difference_mm=float(diff.max()) * 1000,
                **camera_deltas(a, b),
            )
        )
    return {
        "source": original.name,
        "repeat": repeat.name,
        "syntheticdata_discards": [
            (f / "console.log").read_text().count("OgnSdOnNewFrame : frames")
            for f in (original, repeat)
        ],
        "episodes": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("repeat", type=Path)
    opts = cli.parse_args()
    print(json.dumps(comparison(opts.source, opts.repeat), indent=2, allow_nan=False))
