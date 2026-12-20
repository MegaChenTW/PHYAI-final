"""Render synchronized camera samples directly from the scripted demonstration video."""

import argparse
import hashlib
import json
from pathlib import Path

import av

from style import plt, save


def build(path, out):
    steps = [0, 191, 298]
    with av.open(str(path)) as movie:
        frames = [f for i, f in enumerate(movie.decode(video=0)) if i in steps]
    if len(frames) != 3 or any(
        abs(float(frame.time) - i / 30) > 1e-5
        for frame, i in zip(frames, steps, strict=True)
    ):
        raise ValueError("Expected the 30 Hz seed 73 demonstration")
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.08))
    fig.subplots_adjust(left=0.002, right=0.998, top=0.86, bottom=0.024, wspace=0.026)
    for panel, frame, label in zip(
        axes, frames, ["Initial pose", "Transfer", "Final pose"], strict=True
    ):
        both = frame.to_ndarray(format="rgb24")
        if both.shape != (480, 1280, 3):
            raise ValueError("Expected the two original 640 by 480 camera views")
        panel.imshow(both[:, :640])
        panel.set_axis_off()
        panel.set_title(f"{label}   /   {frame.time:.2f} s", fontsize=9, pad=4)
    save(fig, out)
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "source": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "controller": "official state machine",
                "seed": 73,
                "trial": 1,
                "fps": 30,
                "front_frames": steps,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.movie, args.out)
