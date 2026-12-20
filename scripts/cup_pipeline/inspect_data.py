"""Audit complete local LeRobot v3 episodes and export the official visualizer recording."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CAMERAS = ["observation.images.front", "observation.images.wrist"]
CUPS = ["object_position.blue_cup", "object_position.pink_cup"]


def check(ok, what):
    if not ok:
        raise ValueError(what)


def audit(root, out):
    info = json.loads((root / "meta/info.json").read_text())
    check(info["fps"] == 60 and info["robot_type"] == "franka_panda", "metadata")
    for k, shape in zip(
        CAMERAS + ["action", "observation.state"],
        [[480, 640, 3]] * 2 + [[8], [9]],
        strict=True,
    ):
        check(info["features"][k]["shape"] == shape, k)
    frames = pd.read_parquet(root / "data").sort_values("index")
    episodes = pd.read_parquet(root / "meta/episodes").sort_values("episode_index")
    check(len(episodes) == info["total_episodes"], "episode count")
    check(
        np.array_equal(frames["index"], np.arange(info["total_frames"])),
        "frame count or order",
    )
    rows = []
    for _, ep in episodes.iterrows():
        i = int(ep.episode_index)
        f = frames[frames.episode_index == i]
        n = len(f)
        check(
            n == ep.length and np.array_equal(f.frame_index, np.arange(n)),
            f"episode {i}",
        )
        check(np.max(abs(f.timestamp - np.arange(n) / 60)) < 1e-5, "timestamp")
        for camera in CAMERAS:
            key = "videos/" + camera
            check(
                abs((ep[key + "/to_timestamp"] - ep[key + "/from_timestamp"]) * 60 - n)
                < 0.1,
                key,
            )
        a, s, b, p = (
            np.stack(f[key]) for key in ["action", "observation.state", *CUPS]
        )
        check(
            np.isfinite(np.concatenate((a, s, b, p), axis=1)).all(),
            "non-finite state, action or position",
        )
        check(np.isin(a[:, 7], [-1, 1]).all(), "expected binary gripper")
        d = b - p
        ok = (np.abs(d[:, :2]) <= 0.02).all(1) & (d[:, 2] >= 0.08) & (d[:, 2] <= 0.10)
        rows.append(
            dict(
                episode=i,
                frames=n,
                blue_x=b[0, 0],
                blue_y=b[0, 1],
                pink_x=p[0, 0],
                pink_y=p[0, 1],
                dx=d[-1, 0],
                dy=d[-1, 1],
                dz=d[-1, 2],
                hit=ok.any(),
                final=ok[-1],
                max_lift=(b[:, 2] - b[0, 2]).max(),
                grip_transitions=np.count_nonzero(np.diff(a[:, 7])),
                max_joint_step=np.abs(np.diff(s[:, :7], axis=0)).max(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "quality.csv", index=False)
    with (out / "dataset.sha256").open("w") as hashes:
        for f in sorted(root.rglob("*")):
            if (
                f.is_file()
                and f.suffix in {".mp4", ".json", ".parquet"}
                and ".cache" not in f.parts
            ):
                with f.open("rb") as fp:
                    print(
                        hashlib.file_digest(fp, "sha256").hexdigest(),
                        f.relative_to(root),
                        file=hashes,
                    )
    print(
        root,
        len(df),
        "episodes",
        len(frames),
        "frames",
        int(df.hit.sum()),
        "ever satisfied",
        int(df.final.sum()),
        "final",
    )
    print(df[~df.final].to_string(index=False))
    return frames


def visualize(root, out, frames, i):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts.lerobot_dataset_viz import (
        visualize_dataset,
        to_hwc_uint8_numpy,
    )

    ds = LeRobotDataset(
        "/".join(root.parts[-2:]), root=root, episodes=[i], video_backend="pyav"
    )
    samples = [ds[j] for j in (0, len(ds) // 2, len(ds) - 1)]
    fig = plt.figure(figsize=(11, 7), layout="constrained")
    gs = fig.add_gridspec(3, 3, height_ratios=[3, 3, 1.7])
    for col, sample in enumerate(samples):
        for row, k in enumerate(CAMERAS):
            ax = fig.add_subplot(gs[row, col])
            image = to_hwc_uint8_numpy(sample[k])
            check(image.std() > 2, "flat camera image")
            ax.imshow(image)
            ax.axis("off")
            ax.set_title(
                f"{k.split('.')[-1].title()}   /   {sample['timestamp'].item():.2f} s",
                fontsize=10,
            )
    f = frames[frames.episode_index == i]
    ax = fig.add_subplot(gs[2, :])
    ax.plot(f.timestamp, np.stack(f["observation.state"])[:, :7], lw=1.35)
    ax.set(xlabel="Time (s)", ylabel="Arm joints (rad)", xlim=(0, f.timestamp.max()))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / f"episode_{i}.png", dpi=150)
    print(
        visualize_dataset(
            ds,
            episode_index=i,
            batch_size=8,
            num_workers=2,
            mode="local",
            save=True,
            output_dir=out,
            display_compressed_images=True,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--visualize", type=int)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    os.environ.update(HF_HUB_OFFLINE="1", RERUN_ANALYTICS_ENABLED="false")
    frames = audit(args.root, args.out)
    if args.visualize is not None:
        visualize(args.root, args.out, frames, args.visualize)
