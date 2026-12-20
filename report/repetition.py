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


def rollout_sources(folder):
    # E1/E2 predate a collection-only wrapper change. Require the actual rollout
    # command and its inputs to agree, including the policy and evaluator.
    inputs = {}
    for row in (folder / "sources.sha256").read_text().splitlines():
        digest, name = row.split(maxsplit=1)
        if name != "scripts/cup_pipeline/sim.sh" and not name.endswith(
            "/cup_sampling.py"
        ):
            inputs[name] = digest
    factors = "packages/simulator/src/simulator/utils/scene_factors.py"
    if factors not in inputs:
        # Checked against git show at both source revisions. Newer launchers
        # include this file in the manifest directly.
        rev = (folder / "console.log").read_text().splitlines()[1]
        ensure(
            rev
            in (
                "c3c52ef66a868413b644863eb65ab089acad009d",
                "4516f781766be3735c377f1ed769df1fafd3e6f9",
            ),
            "Unknown legacy sources",
        )
        inputs[factors] = (
            "cf7d54f58ed9b56a21ff24150cb4970b65200f363edf9e92509f53c0655bdc57"
        )
    ensure(
        {"scripts/rollout.py", "eval/cup_stacking_eval.py"} <= inputs.keys(),
        "Incomplete sources",
    )
    return inputs


def invocation(folder, count):
    commands = [
        shlex.split(line)
        for line in (folder / "console.log").read_text().splitlines()
        if line.startswith("python scripts/rollout.py ")
    ]
    ensure(len(commands) == 1, "Missing simulator invocation")
    args = commands[0]
    for flag, value in (
        ("--eval_rounds", str(count)),
        ("--policy_checkpoint_path", f"outputs/runs/{folder.name}/pretrained_model"),
    ):
        index = args.index(flag)
        ensure(
            args.count(flag) == 1 and args[index + 1] == value,
            "Unexpected rollout argument",
        )
        del args[index : index + 2]
    return args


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
    return (header, args[4], args[6:], invocation(folder, len(records))), items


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
    ensure(
        rollout_sources(original) == rollout_sources(repeat), "Rollout source mismatch"
    )
    ensure(
        (original / "checkpoint.sha256").read_bytes()
        == (repeat / "checkpoint.sha256").read_bytes(),
        "Different checkpoint",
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


def flips(rows):
    counts = {"shared_hits": 0, "shared_misses": 0, "gains": 0, "losses": 0}
    labels = {
        ("succeeded", "succeeded"): "shared_hits",
        ("failed", "failed"): "shared_misses",
        ("failed", "succeeded"): "gains",
        ("succeeded", "failed"): "losses",
    }
    ensure(
        [r["episode"] for r in rows] == list(range(8)), "Expected episodes 0 through 7"
    )
    for row in rows:
        pair = tuple(row["status"])
        ensure(pair in labels, "Invalid result")
        counts[labels[pair]] += 1
    return counts


def audit(runs, keys, remember):
    checks = {}
    for key in keys:
        paths = [runs / f"{key}_{name}" for name in ("dev", "framecheck")]
        for folder, count in zip(paths, (32, 8), strict=True):
            for name in (
                "sources.sha256",
                "command.sh",
                "checkpoint.sha256",
                "console.log",
                "rollout.jsonl",
                "audit.jsonl",
            ):
                remember(folder / name)
            args = shlex.split((folder / "command.sh").read_text())
            ensure(
                args[4:7] == ["4107", str(count), "8"], "Unexpected diagnostic design"
            )
            with (folder / "audit.jsonl").open() as log:
                run = json.loads(next(log))["run_id"]
            for i in range(8):
                remember(folder / "clips" / run / f"episode-{i:06d}-env-{i:02d}.mp4")
        record = comparison(*paths)
        checks[key] = {**record, **flips(record["episodes"])}
    return checks


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("repeat", type=Path)
    opts = cli.parse_args()
    print(json.dumps(comparison(opts.source, opts.repeat), indent=2, allow_nan=False))
