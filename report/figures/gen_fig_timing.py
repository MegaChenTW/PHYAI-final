"""Show the first new successful placement in the fresh scripted timing comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import av

from style import INK, plt, save


def frames(root, case, indices):
    source = root / case["clip"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != case["clip_sha256"]:
        raise ValueError("Demo clip changed")
    shots = {}
    with av.open(str(source)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if abs(frame.time - i / 12) > 0.0001 or (frame.width, frame.height) != (
                1280,
                480,
            ):
                raise ValueError("Wrong frame time or dimensions")
            if i in indices:
                shots[i] = frame.to_ndarray(format="rgb24")
    if i != 120 or len(shots) != len(indices):
        raise ValueError("Missing frames")
    return [
        shots[j][:, 640:] if k == 0 else shots[j][:, :640]
        for k, j in enumerate(indices)
    ]


def render(data, prefix):
    root = Path(__file__).resolve().parents[2]
    fig, axes = plt.subplots(2, 3, figsize=(7, 3.75))
    fig.subplots_adjust(
        left=0.08, right=0.999, top=0.93, bottom=0.01, hspace=0.20, wspace=0.025
    )
    for i, (case, indices) in enumerate(
        zip(data["example"], ([48, 73, 120], [51, 73, 120]), strict=True)
    ):
        views = frames(root, case, indices)
        axes[i, 0].text(
            -0.125,
            0.5,
            ("Original timing" if i == 0 else "Later closure"),
            transform=axes[i, 0].transAxes,
            fontsize=9,
            weight="bold",
            rotation=90,
            va="center",
            ha="center",
            color=INK,
        )
        for j, ax in enumerate(axes[i]):
            ax.imshow(views[j])
            ax.set_axis_off()
            scene = ("Before close", "Lift attempt", "Final position")[j]
            ax.set_title(f"{scene}   ·   {indices[j] / 12:.2f} s", fontsize=8.5, pad=3)
    save(fig, prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("facts", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    render(json.loads(a.facts.read_text())["expert_timing"], a.out / "timing")
