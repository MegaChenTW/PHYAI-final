"""Inspect scripted grasp timing on the far two blue cells in the random addition."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .collection_evidence import ORIGINS, attempt_poses, xyz


def select(audit):
    _, reset, _, _ = attempt_poses(audit)
    examples = {}
    for i in sorted(reset):
        pos = {k: xyz(reset[i], k)[:2].tolist() for k in ORIGINS}
        x, y = pos["blue_cup"]
        if x < 8.90 and y >= 6.53:
            examples[i + 1] = pos
    return examples


def fresh(seed):
    """Generate new diagnostic starts without reading any evaluation cohort."""
    rng = np.random.default_rng(seed)
    examples = {}
    while len(examples) < 10:
        blue = rng.uniform([8.80, 6.53], [8.90, 6.58])
        pink = rng.uniform([9.00, 6.38], [9.20, 6.58])
        if np.linalg.norm(blue - pink) >= 0.11:
            examples[len(examples) + 1] = {
                "blue_cup": blue.tolist(),
                "pink_cup": pink.tolist(),
            }
    return examples


def compare(proposals, runs, outfile):
    rows = []
    baseline = None
    for folder in runs:
        head, reset, _, result = attempt_poses(folder / "audit.jsonl")
        if len(reset) != len(proposals):
            raise ValueError("Different number of trials")
        starts = (
            head["seed"],
            [[reset[i][k] for k in ("blue_xyz", "pink_xyz")] for i in sorted(reset)],
        )
        if baseline is None:
            baseline = starts
        if baseline != starts:
            raise ValueError("Unmatched seed or simulator reset positions")
        with (folder / "audit.jsonl").open() as f:
            at_close = {}
            for r in map(json.loads, f):
                if r["type"] == "step" and r["phase"] == 1:
                    at_close[r["episode"]] = r
        for i, (attempt, xy) in enumerate(proposals.items()):
            for k in ORIGINS:
                np.testing.assert_allclose(
                    xy[k], xyz(reset[i], k)[:2], rtol=0, atol=1e-5
                )
            if result[i]["step"] != 600:
                raise ValueError("Incomplete scripted attempt")
            r = at_close[i]
            delta = 1000 * (np.asarray(r["ee_xyz"]) - xyz(r, "blue_cup"))
            rows.append(
                {
                    "experiment": folder.name,
                    "seed": head["seed"],
                    "source_attempt": attempt,
                    "last_open_step": r["step"],
                    "ee_xy_before_close_mm": float(np.linalg.norm(delta[:2])),
                    "ee_z_before_close_mm": float(delta[2]),
                    "first_hit": result[i]["first_strict_step"],
                    "terminal_hit": result[i]["strict_success"],
                }
            )
        group = rows[-len(proposals) :]
        print(
            folder.name,
            head["seed"],
            sum(r["terminal_hit"] for r in group),
            "/",
            len(group),
            "final hits, median pre-close XY and Z (mm)",
            [
                round(float(np.median([r[name] for r in group])), 2)
                for name in ("ee_xy_before_close_mm", "ee_z_before_close_mm")
            ],
        )
    with outfile.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path, nargs="+")
    parser.add_argument(
        "--fresh", type=int, help="Use ten new far starts generated with this seed"
    )
    parser.add_argument(
        "--audit", type=Path, default=Path("outputs/runs/add_random/audit.jsonl")
    )
    args = parser.parse_args()
    proposals = select(args.audit) if args.fresh is None else fresh(args.fresh)
    if not proposals:
        raise ValueError("No far cell proposals")
    if args.runs:
        compare(proposals, args.runs, args.output)
    else:
        with args.output.open("x") as f:
            json.dump(list(proposals.values()), f, indent=2)
            f.write("\n")
        print(len(proposals), "starts from attempts", list(proposals))
