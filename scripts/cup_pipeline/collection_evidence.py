"""Cross-check training episode identities against camera-time simulator poses.

The official store uses the first saved frame. This diagnostic measures how
often the 5-step warm-up and settling move a cup to a different marginal cell.
It never edits the demonstration data or the store.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "packages/simulator/src/simulator/utils"),
)
from cup_sampling import cell, CupSampler, ORIGINS  # noqa: E402


def attempt_poses(audit):
    reset, first, results = {}, {}, {}
    with audit.open() as file:
        header = json.loads(next(file))
        if header["mode"] != "generate" or header["controller"] != "state_machine":
            raise ValueError("Expected state-machine demonstration audit")
        for line in file:
            r = json.loads(line)
            if r["run_id"] != header["run_id"]:
                raise ValueError("Several capture sessions in a single audit")
            k = r["episode"]
            if r["type"] == "reset":
                target = reset
            elif r["type"] == "result":
                target = results
            elif r["type"] == "step" and r["step"] == 6:
                target = first
            else:
                continue
            if k in target:
                raise ValueError("Duplicate event")
            target[k] = r
    if reset.keys() != results.keys() or sorted(reset) != list(range(len(reset))):
        raise ValueError("Incomplete attempt sequence")
    return header, reset, first, results


def xyz(row, name):
    return np.asarray(row[name.split("_")[0] + "_xyz"])


def replay_positions(
    header, reset, first, results, feedback=None, *, balanced=False, recovery=False
):
    sampler = CupSampler(header["seed"], feedback, balanced=balanced, recovery=recovery)
    envs = header["num_envs"]
    if len(reset) % envs or not reset:
        raise ValueError("Incomplete reset batch")
    errors = []
    for start in range(0, len(reset), envs):
        batch = sampler.batch(envs)
        for i, proposed in enumerate(batch, start=start):
            for name, location in proposed.items():
                observed = xyz(reset[i], name)[:2]
                errors.append(float(np.max(np.abs(observed - location))))
            if (
                sampler.targeted
                and not recovery
                and results[i]["status"] == "succeeded"
            ):
                sampler.accept({name: xyz(first[i], name)[:2] for name in ORIGINS})
    if not np.isfinite(errors).all() or max(errors) > 2e-5:
        raise ValueError("Reset sampler disagrees with the logged initial positions")
    return {
        "profile": "recovery"
        if recovery
        else "balanced"
        if balanced
        else "targeted"
        if feedback
        else "random",
        "replayed": len(reset),
        "max_axis_error_m": max(errors),
    }


def measure(
    run, dataset, *, replay=False, feedback=None, balanced=False, recovery=False
):
    header, reset, first, results = attempt_poses(run / "audit.jsonl")
    attempts = list(csv.DictReader((run / "attempts.csv").read_text().splitlines()))
    if len(attempts) != len(results):
        raise ValueError("Attempt count mismatch")
    frames = pd.read_parquet(
        dataset / "data",
        columns=[
            "episode_index",
            "frame_index",
            *["object_position." + name for name in ORIGINS],
        ],
    ).sort_values(["episode_index", "frame_index"])
    grouped = dict(tuple(frames.groupby("episode_index")))
    seen = set()
    drift = {name: [] for name in ORIGINS}
    tags = Counter()
    outside = Counter()
    changes = Counter()
    transient, crossed, starts, gaps, hits = 0, 0, [], [], []
    for k, a in enumerate(attempts):
        r = results[k]
        if k != int(a["attempt"]) - 1 or r["env_id"] != int(a["env"]):
            raise ValueError("Attempt order mismatch")
        tags[a["outcome"]] += 1
        gap = math.dist(*[xyz(reset[k], name)[:2] for name in ORIGINS])
        gaps.append(gap)
        if gap < 0.11 - 1e-5:
            raise ValueError(f"Initial cup separation {gap} in attempt {k + 1}")
        if r["first_strict_step"] is not None:
            hits.append(int(r["first_strict_step"]))
            if r["strict_success"] is False:
                transient += 1
        if a["outcome"] != "accepted":
            if r["status"] == "succeeded" or a["episode"]:
                raise ValueError("Unexpected mapping of rejected attempt")
            continue
        if r["status"] != "succeeded" or not r["strict_success"]:
            raise ValueError("Accepted attempt with missing or failed geometry")
        i = int(a["episode"])
        if i in seen or i != len(seen):
            raise ValueError("Unexpected dataset mapping")
        seen.add(i)
        chunk = grouped[i]
        if len(chunk) != r["step"] - 5:
            raise ValueError(f"Frame count differs for attempt {k + 1}")
        moved = False
        start = {"episode": i, "attempt": k + 1}
        for name in ORIGINS:
            before = xyz(reset[k], name)
            saved = chunk["object_position." + name]
            after = np.asarray(saved.iloc[0])
            for expected, actual in [
                (xyz(first[k], name), after),
                (xyz(r, name), saved.iloc[-1]),
            ]:
                np.testing.assert_allclose(
                    expected,
                    actual,
                    rtol=0,
                    atol=2e-5,
                    err_msg=f"{name} in episode {i}",
                )
            drift[name].append(math.dist(before[:2], after[:2]) * 1000)
            initial_cell, recorded_cell = cell(name, before), cell(name, after)
            if initial_cell != recorded_cell:
                changes[name] += 1
                moved = True
            if recorded_cell is None:
                outside[name] += 1
            for j, axis in enumerate("xy"):
                start[f"{name}_reset_{axis}"] = float(before[j])
                start[f"{name}_first_{axis}"] = float(after[j])
        crossed += int(moved)
        starts.append(start)
    if seen != set(grouped) or not seen:
        raise ValueError("Accepted episodes do not match the dataset")
    stats = {
        "id": header["experiment_id"],
        "seed": header["seed"],
        "envs": header["num_envs"],
        "attempts": len(results),
        "outcomes": dict(tags),
        "ever_hit": len(hits),
        "transient_hits": transient,
        "median_first_hit_step": float(np.median(hits)),
        "min_reset_gap_mm": min(gaps) * 1000,
        "changed_either_cell": crossed,
        "drift": {
            name: {
                "median_mm": float(np.median(d)),
                "max_mm": max(d),
                "cell_changes": changes[name],
                "outside": outside[name],
            }
            for name, d in drift.items()
        },
    }
    if replay or feedback or balanced or recovery:
        stats["sampling"] = replay_positions(
            header,
            reset,
            first,
            results,
            feedback,
            balanced=balanced,
            recovery=recovery,
        )
    return stats, starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset", type=Path)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--recovery",
        action="store_true",
        help="Check matched blue-gap proposals against reference.csv",
    )
    profile.add_argument(
        "--replay", action="store_true", help="Check wider random resets from seed"
    )
    profile.add_argument(
        "--balanced",
        action="store_true",
        help="Replay the independent balanced sampling sequence",
    )
    profile.add_argument(
        "--feedback",
        type=Path,
        help="Replay targeted resets with the archived E1 development grid",
    )
    args = parser.parse_args()
    summary, starts = measure(
        args.run,
        args.dataset,
        replay=args.replay,
        feedback=args.run / "reference.csv" if args.recovery else args.feedback,
        balanced=args.balanced,
        recovery=args.recovery,
    )
    body = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    print(body, end="")
    with (args.run / "starts.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(starts[0]))
        writer.writeheader()
        writer.writerows(starts)
    with (args.run / "collection.json").open("x") as f:
        f.write(body)


if __name__ == "__main__":
    main()
