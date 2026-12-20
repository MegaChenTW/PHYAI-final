"""Use the original recorded views and pre-reset telemetry for one matched comparison."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import av
import numpy as np

from style import BLUE, GREEN, INK, ORANGE, plt, save


def rows(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def trial_map(root):
    entries = rows(root / "episodes.csv")
    if not entries or not all(
        item["status_match"] == item["strict_match"] == "True"
        and item["official_status"] in ("succeeded", "failed")
        and not item["issues"]
        for item in entries
    ):
        raise ValueError("Official statuses and completeness must match the traces")
    lookup = {int(r["episode"]): r for r in entries}
    if len(lookup) != len(entries):
        raise ValueError("Repeated episode ID")
    return lookup


def select(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("The two runs must include exactly the same trials")

    def rank(i):
        a, b = left[i], right[i]
        won = [r["official_status"] == "succeeded" for r in (a, b)]
        lift = [bool(r["first_clearance_step"]) for r in (a, b)]
        # Index order breaks ties. No ranking based on the visible appearance of a shot.
        return (
            (
                0
                if won == [False, True]
                else 1
                if won == [True, False]
                else 2
                if all(won)
                else 3
                if lift[0] != lift[1]
                else 4
                if any(lift)
                else 5
            ),
            i,
        )

    rank_value, episode = min(rank(i) for i in left)
    return episode, [
        "first gain",
        "first loss",
        "first shared success",
        "first different clearance outcomes",
        "first failure with clearance",
        "first shared failure",
    ][rank_value]


def load_case(root, row):
    idx = int(row["episode"])
    paths = {
        Path(r["video"])
        for r in rows(root / "evidence.csv")
        if int(r["episode"]) == idx
    }
    if len(paths) != 1:
        raise ValueError("Expected one original video for this trial")
    (movie,) = paths
    if movie.name != row["video"]:
        raise ValueError("Clip reference mismatch")
    last = int(row["video_frames"]) - 1
    indices = [min(50, last), min(78, last), last]
    shots = {}
    with av.open(str(movie)) as video:
        stream = video.streams.video[0]
        if float(stream.average_rate) != 12:
            raise ValueError("Expected a 12 Hz recording")
        for j, frame in enumerate(video.decode(video=0)):
            if j in indices:
                if abs(j / 12 - frame.time) > 0.0001 or (frame.width, frame.height) != (
                    1280,
                    480,
                ):
                    raise ValueError("Unexpected frame time or resolution")
                shots[j] = frame.to_ndarray(format="rgb24")
    if j != last:
        raise ValueError("Wrong last frame index")
    views = [
        shots[indices[0]][:, 640:],
        shots[indices[1]][:, :640],
        shots[indices[2]][:, :640],
    ]
    with (root / "trajectory.csv").open() as file:
        records = [r for r in csv.DictReader(file) if int(r["episode"]) == idx]
    if len(records) != int(row["end_step"]) + 1:
        raise ValueError("Trajectory length mismatch")

    def column(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in records])

    trace = {
        "time": column("sim_time_s"),
        "gap": column("finger_gap_m") * 1000,
        "z": column("delta_z_m") * 1000,
        "xy": np.maximum(np.abs(column("delta_x_m")), np.abs(column("delta_y_m")))
        * 1000,
    }
    meta = {
        "experiment": row["experiment_id"],
        "seed": int(row["seed"]),
        "episode": idx,
        "outcome": row["official_status"],
        "end_step": int(row["end_step"]),
        "stage": row["failure_stage"] or None,
        "video": movie.name,
        "source_sha256": hashlib.sha256(movie.read_bytes()).hexdigest(),
        "frames": indices,
        "seconds": [round(i / 12, 4) for i in indices],
        "last_xy_mm": float(trace["xy"][-1]),
        "last_z_mm": float(trace["z"][-1]),
        "peak_rise_mm": float(row["peak_rise_m"]) * 1000
        if row["peak_rise_m"]
        else None,
    }
    return views, trace, meta


def render(cases, folder):
    fig, axes = plt.subplots(len(cases), 3, figsize=(7, 1.91 * len(cases)))
    fig.subplots_adjust(
        left=0.075,
        right=0.998,
        bottom=0.01,
        top=1 - 0.14 / len(cases),
        hspace=0.20,
        wspace=0.024,
    )
    for i, (name, (views, _, meta)) in enumerate(cases.items()):
        for j, ax in enumerate(axes[i]):
            ax.imshow(views[j])
            ax.set_axis_off()
            if j == 0:
                ax.text(
                    -0.117,
                    0.5,
                    name + "  /  " + meta["outcome"].title(),
                    rotation=90,
                    va="center",
                    ha="center",
                    transform=ax.transAxes,
                    fontsize=9.5,
                    weight="bold",
                    color=INK,
                )
            camera = "Wrist" if j == 0 else "Front"
            ax.set_title(
                f"{camera}   ·   {meta['seconds'][j]:.2f} s", fontsize=9.5, pad=3.5
            )
    save(fig, folder / "matched_frames")

    fig, axes = plt.subplots(3, 1, figsize=(7, 2.97), sharex=True)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.89, bottom=0.18, hspace=0.24)
    for i, (name, (_, series, meta)) in enumerate(cases.items()):
        color = (BLUE, ORANGE, "#643A80")[i]
        for k, key in enumerate(("gap", "z", "xy")):
            ax = axes[k]
            ax.plot(
                series["time"],
                series[key],
                lw=1.5,
                label=name,
                ls=("-", "--", ":")[i],
                color=color,
            )
            ax.scatter(
                [series["time"][-1]],
                [series[key][-1]],
                s=16,
                marker=("o", "s", "^")[i],
                color=color,
                edgecolor="white",
                lw=0.4,
                clip_on=False,
                zorder=4,
            )
    axes[1].axhspan(80, 100, color=GREEN, alpha=0.22, lw=0)
    axes[2].axhspan(0, 20, color=GREEN, alpha=0.22, lw=0)
    axes[0].set_ylim(-4, 90)
    axes[0].set_yticks([0, 40, 80])
    for ax, ylabel in zip(
        axes,
        ["Finger gap\n(mm)", "Blue − pink\nz (mm)", "Max XY\nerror (mm)"],
        strict=True,
    ):
        ax.grid(axis="y")
        ax.set_ylabel(
            ylabel, rotation=0, ha="right", va="center", labelpad=7, fontsize=8.5
        )
        ax.margins(x=0.015)
    axes[0].legend(
        loc="lower center", ncol=len(cases), bbox_to_anchor=(0.5, 1.04), borderaxespad=0
    )
    axes[2].set_xlabel("Simulated time from reset (s)")
    save(fig, folder / "matched_traces")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("candidate")
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--also",
        choices=["e8"],
        help="Show the final feedback policy on the same episode",
    )
    args = parser.parse_args()
    if args.candidate == "e1":
        raise ValueError("Compare E1 with a different configuration")
    keys = ["e1", args.candidate]
    if args.also and args.also not in keys:
        keys.append(args.also)
    for key in keys[1:]:
        pair = json.loads(
            (args.study / "pairs/final" / ("e1-vs-" + key) / "pair.json").read_text()
        )
        if (
            not pair["matched"]
            or pair["groups"]["overall"]["baseline"]["trials"] != 100
        ):
            raise ValueError("Use only matched, complete held-out comparisons")
    roots = [args.study / k / "final_trace" for k in keys]
    records = list(map(trial_map, roots))
    # The extra policy must have no influence on which episode illustrates the comparison.
    episode, reason = select(*records[:2])
    fields = (
        "seed",
        "reset_blue_x_m",
        "reset_blue_y_m",
        "reset_pink_x_m",
        "reset_pink_y_m",
    )
    if len({tuple(r[episode][f] for f in fields) for r in records}) != 1:
        raise ValueError("The displayed episodes have different starts")
    cases = {
        k.upper(): load_case(root, record[episode])
        for k, root, record in zip(keys, roots, records, strict=True)
    }
    render(cases, args.out)
    meta = {
        "reason": reason,
        "episode": episode,
        "cases": {k: v[2] for k, v in cases.items()},
    }
    (args.out / "matched.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    print(meta)


if __name__ == "__main__":
    main()
