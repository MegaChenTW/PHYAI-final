"""Extract the original camera JPEGs and joint streams from a LeRobot Rerun recording."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import rerun as rr
from PIL import Image

from style import BLUE, GRAY, ORANGE, plt, save


def read_recording(rrd, root, episode):
    record = rr.dataframe.load_recording(str(rrd))
    table = record.view(index="frame_index", contents="/**").select().read_all()
    frames = pd.read_parquet(
        root / "data",
        columns=[
            "episode_index",
            "frame_index",
            "timestamp",
            "action",
            "observation.state",
            "object_position.blue_cup",
        ],
    )
    f = frames[frames.episode_index == episode].sort_values("frame_index")
    if len(f) != 595 or table.num_rows != len(f):
        raise ValueError("Incomplete episode")
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(len(f)))
    time = table["timestamp"].to_numpy().astype(np.int64) / 1e9
    np.testing.assert_allclose(time, f.timestamp.to_numpy(), atol=1e-6, rtol=0)
    state = {}
    for name, key, count in [
        ("action", "action", 8),
        ("state", "observation.state", 9),
    ]:
        values = np.stack(
            [
                np.array(table[f"/{name}/{j}:Scalars:scalars"].to_pylist()).ravel()
                for j in range(count)
            ],
            axis=1,
        )
        np.testing.assert_array_equal(values, np.stack(f[key]))
        state[name] = values
    for camera in ("front", "wrist"):
        field = table[f"/observation.images.{camera}:EncodedImage:blob"]
        if field.null_count or len(field) != len(f):
            raise ValueError("Missing camera frames")
    return table, time, state, np.stack(f["object_position.blue_cup"])[:, 2]


def build(rrd, root, episode, out):
    table, time, state, z = read_recording(rrd, root, episode)
    grip_cmd = state["action"][:, -1]
    close, release = (np.flatnonzero(np.diff(grip_cmd)) + 1).tolist()
    selected = [0, close, int(np.argmax(z)), len(time) - 1]
    if not (0 < close < selected[2] < release < len(time) - 1 and grip_cmd[close] < 0):
        raise ValueError("Unexpected demonstration phases")
    fig = plt.figure(figsize=(7.1, 4.6))
    gs = fig.add_gridspec(
        4,
        4,
        left=0.087,
        right=0.98,
        top=0.945,
        bottom=0.105,
        height_ratios=[0.95, 0.95, 0.20, 0.94],
        wspace=0.025,
        hspace=0.075,
    )
    for j, i in enumerate(selected):
        for k, cam in enumerate(("front", "wrist")):
            ax = fig.add_subplot(gs[k, j])
            data = (
                table[f"/observation.images.{cam}:EncodedImage:blob"][i]
                .values[0]
                .values.to_numpy()
                .tobytes()
            )
            image = Image.open(BytesIO(data))
            if image.size != (640, 480) or image.mode != "RGB":
                raise ValueError("Unexpected RGB camera format")
            ax.imshow(image)
            ax.set_axis_off()
            if j == 0:
                ax.text(
                    -0.095,
                    0.5,
                    cam.title(),
                    rotation=90,
                    va="center",
                    ha="center",
                    transform=ax.transAxes,
                    color=GRAY,
                    weight="bold",
                )
            if k == 0:
                ax.set_title(f"{time[i]:.2f} s", pad=3, fontsize=9)
    ax = fig.add_subplot(gs[3, :2])
    ax.plot(time, state["state"][:, 1], color=BLUE, label="Measured", lw=1.9)
    ax.plot(time, state["action"][:, 1], color=ORANGE, label="Target", lw=1.0, ls="--")
    ax.set_ylabel("Joint 2 (rad)")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.50, 1.27), handlelength=1.8)
    grip = fig.add_subplot(gs[3, 2:])
    box = grip.get_position()
    grip.set_position([box.x0 + 0.08, box.y0, box.width - 0.08, box.height])
    grip.plot(time, 1000 * state["state"][:, -2:].sum(1), color=BLUE)
    grip.axvspan(time[close], time[release], color=ORANGE, alpha=0.13)
    grip.set_ylabel("Finger gap (mm)")
    grip.set_ylim(0, 92)
    grip.set_title(
        "Shading marks the close command", fontsize=8.5, weight="normal", pad=7
    )
    for a in (ax, grip):
        a.set_xlabel("Recorded time (s)", labelpad=1)
        a.set_xlim(0, time[-1])
        a.set_xticks(range(0, 10, 2))
        a.grid(axis="y")
    save(fig, out)
    meta = dict(
        dataset=root.name,
        episode=episode,
        rrd=rrd.name,
        frames=len(time),
        front_frames=table.num_rows,
        wrist_frames=table.num_rows,
        state_dims=9,
        action_dims=8,
        frame_indices=selected,
        close_index=close,
        release_index=release,
        peak_height_m=float(z.max()),
    )
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument("episode", type=int)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    build(args.recording, args.dataset, args.episode, args.out)
