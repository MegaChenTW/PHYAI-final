"""Secondary diagnostics of joint starts and settling. The course comparison stays primary."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from data_verification.grid import dec, lattice_index

from scripts.cup_eval.__main__ import archive, experiment
from scripts.cup_eval.report import CUPS, display, rate, save_json

BANDS = ("0–<25 mm", "25–<50 mm", "50–<100 mm", "100+ mm")
LIMITS = ((8.8, 9.0), (9.0, 9.2))


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def cells(pose):
    result = []
    for (x, y), (lo, hi) in zip(pose, LIMITS, strict=True):
        i = lattice_index(dec(x), dec(lo), dec(hi), 4)
        j = lattice_index(dec(y), dec(6.38), dec(6.58), 4)
        result.append((i, j) if 0 <= i < 4 and 0 <= j < 4 else None)
    return tuple(result)


def grids(pairs):
    return tuple(
        Counter(c for c in group if c is not None) for group in zip(*pairs, strict=True)
    )


def included(pair, counts):
    return all(c is not None and g[c] >= 2 for c, g in zip(pair, counts, strict=True))


def nearest_mm(demos, query):
    # Both distances must come from the same demonstration.
    radii = np.linalg.norm(np.asarray(demos) - query, axis=2).max(axis=1)
    idx = int(np.argmin(radii))
    return idx, float(1000 * radii[idx])


def training(study, inputs):
    archive(study / "verify", "verify")
    demos = []
    for file in inputs:
        part = rows(file)
        if [int(r["episode"]) for r in part] != list(range(len(part))):
            raise ValueError(f"Wrong episode order in {file}")
        demos.extend(part)

    def positions(moment):
        return np.array(
            [
                [
                    [float(r[f"{name}_{moment}_{axis}"]) for axis in "xy"]
                    for name in CUPS
                ]
                for r in demos
            ]
        )

    first, reset = positions("first"), positions("reset")
    reference = np.array(
        [
            [
                [float(r[f"{color}_{axis}"]) for axis in "xy"]
                for color in ("blue", "pink")
            ]
            for r in rows(study / "quality.csv")
        ]
    )
    np.testing.assert_allclose(first, reference, rtol=0, atol=2e-6)
    old = list(map(cells, reset))
    new = list(map(cells, first))
    old_grid, new_grid = grids(old), grids(new)
    for r in rows(study / "verify/regions.csv"):
        if r["in_area"] == "True":
            count = new_grid[CUPS.index(r["object"])][int(r["i"]), int(r["j"])]
            if count != int(r["episodes"]) or int(r["minimum"]) != 2:
                raise ValueError("Unexpected official grid count or minimum")
    joint = Counter(pair for pair in new if None not in pair)
    summary = dict(
        episodes=len(demos),
        observed_pairs=len(joint),
        repeated_pairs=sum(v >= 2 for v in joint.values()),
        changed_episodes=sum(a != b for a, b in zip(old, new, strict=True)),
        reset_covered=[sum(n >= 2 for n in g.values()) for g in old_grid],
        recorded_covered=[sum(n >= 2 for n in g.values()) for g in new_grid],
    )
    return summary, first, old_grid, new_grid, joint


def describe(study, inputs, analysis):
    meta, first, reset_grid, official_grid, joint = training(study, inputs)
    compared = archive(analysis, "compare")
    if (
        compared["dataset_fingerprint"]
        != archive(study / "verify", "verify")["dataset_fingerprint"]
    ):
        raise ValueError("Cannot analyze trials against a different training set")
    trials = []
    for seed, (log, inside) in experiment(analysis).items():
        for r in sorted(log.runs, key=lambda x: x.index):
            if not r.finished:
                raise ValueError("Aborted episode in formal study")
            xy = np.array([r.object_positions[name][:2] for name in CUPS])
            pair = cells(xy)
            if included(pair, official_grid) != (r.index in inside):
                raise ValueError(
                    f"Pose classification disagrees with the official store in episode {r.index}"
                )
            index, dist = nearest_mm(first, xy)
            band = BANDS[int(np.searchsorted([25.0, 50.0, 100.0], dist, side="right"))]
            trials.append(
                dict(
                    seed=seed,
                    episode=r.index,
                    success=r.succeeded,
                    official_in=r.index in inside,
                    reset_in=included(pair, reset_grid),
                    pair_observed=bool(joint[pair]),
                    pair_demos=joint[pair],
                    nearest_episode=index,
                    distance_mm=dist,
                    band=band,
                )
            )

    def result(test):
        values = [r["success"] for r in trials if test(r)]
        return rate(sum(values), len(values))

    groups = {
        "official_in": result(lambda r: r["official_in"]),
        "official_out": result(lambda r: not r["official_in"]),
        "reset_in": result(lambda r: r["reset_in"]),
        "reset_out": result(lambda r: not r["reset_in"]),
        "observed_pair": result(lambda r: r["pair_observed"]),
        "unseen_pair": result(lambda r: not r["pair_observed"]),
        "inside_but_unseen_pair": result(
            lambda r: r["official_in"] and not r["pair_observed"]
        ),
        **{b: result(lambda r: r["band"] == b) for b in BANDS},
    }
    return dict(
        training=meta,
        changed_trials=sum(r["official_in"] != r["reset_in"] for r in trials),
        median_distance_mm=float(np.median([r["distance_mm"] for r in trials])),
        groups=groups,
    ), trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--starts", type=Path, nargs="+", required=True)
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report, trials = describe(args.study, args.starts, args.analysis)
    args.out.mkdir(exist_ok=False, parents=True)
    save_json(args.out / "summary.json", report)
    with (args.out / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    lines = [
        "# Joint cup position diagnostics",
        "",
        "The official coverage groups use the first recorded positions. Reset groups are a sensitivity check. "
        "A pair is observed if at least one demonstration places both cups in the same pair of grid cells. "
        "The distance to a demonstration is the larger of the two horizontal errors. Take the smallest such distance across demonstrations.",
        "",
        f"Of {len(trials)} trials, {report['changed_trials']} changed membership when using the training reset positions. "
        f"Median nearest distance was {report['median_distance_mm']:.1f} mm.",
        "",
        "| Group | Successes / trials, rate and Wilson 95% interval |",
        "| --- | --- |",
        *[f"| {k} | {display(v)} |" for k, v in report["groups"].items()],
    ]
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
